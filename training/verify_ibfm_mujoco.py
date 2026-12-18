"""Standalone MuJoCo Sim2Sim verification for Kuavo I-BFM locomotion & carry policy."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import mujoco
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from control.ibfm.model import (  # noqa: E402
    ACTION_DIM,
    ACTION_SCALE,
    ARM_JOINTS,
    ARM_Q_CARRY,
    ARM_Q_SAFE,
    GAIT_FREQ_HZ,
    HISTORY_LEN,
    KD_LEG,
    KP_LEG,
    LEG_JOINTS,
    LEG_Q_DEFAULT,
    POLICY_DT,
    PROP_DIM,
    STAND_BASE_Z,
    TORQUE_LIMITS_LEG,
    Z_DIM,
    KuavoIBFMModel,
)
from control.ibfm.spherical import blend_sphere_latents, project_to_sphere  # noqa: E402


def quat_rotate_inverse_wxyz(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3D vector v from world frame into body frame given MuJoCo wxyz quat."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    q_vec = np.array([x, y, z], dtype=np.float64)
    a = v * (2.0 * w * w - 1.0)
    b = np.cross(q_vec, v) * w * 2.0
    c = q_vec * float(np.dot(q_vec, v)) * 2.0
    return a - b + c


def quat_to_yaw_wxyz(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def wrap_angle(a: float) -> float:
    return float(np.arctan2(np.sin(a), np.cos(a)))


class StandaloneIBFMRunner:
    """Runs trained Kuavo I-BFM policy inside MuJoCo freejoint scene."""

    def __init__(self, xml_path: Path, ckpt_path: Path, latents_path: Path) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)

        self.root_qpos_adr = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "root_freejoint")])
        self.root_dof_adr = int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "root_freejoint")])

        self.leg_qpos = [int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in LEG_JOINTS]
        self.leg_dof = [int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in LEG_JOINTS]
        self.leg_act = [int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{n}_motor")) for n in LEG_JOINTS]

        self.arm_qpos = [int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in ARM_JOINTS]
        self.arm_dof = [int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in ARM_JOINTS]
        self.arm_act = [int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{n}_motor")) for n in ARM_JOINTS]

        self.head_qpos = [int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in ("zhead_1_joint", "zhead_2_joint")]
        self.head_dof = [int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in ("zhead_1_joint", "zhead_2_joint")]
        self.head_act = [int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{n}_motor")) for n in ("zhead_1_joint", "zhead_2_joint")]

        self.l_foot_touch_adr = int(self.model.sensor_adr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "l_foot_touch")])
        self.r_foot_touch_adr = int(self.model.sensor_adr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "r_foot_touch")])
        self.l_hand_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "zarm_l7_link")
        self.r_hand_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "zarm_r7_link")

        self.policy = KuavoIBFMModel().cpu().eval()
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.policy.load_state_dict(ckpt["model"])

        npz = np.load(latents_path)
        self.skill_latents: Dict[str, torch.Tensor] = {
            k: torch.from_numpy(npz[k]).float().unsqueeze(0) for k in npz.files
        }

        self.kp_arm = np.array([280, 280, 200, 240, 95, 95, 95] * 2, dtype=np.float64)
        self.kd_arm = np.array([28, 28, 20, 24, 9.5, 9.5, 9.5] * 2, dtype=np.float64)

        self.last_action = np.zeros(ACTION_DIM, dtype=np.float32)
        self.history = np.zeros((HISTORY_LEN, PROP_DIM), dtype=np.float32)
        self.q_leg_des = LEG_Q_DEFAULT.astype(np.float64).copy()
        self.gait_phase = 0.0

    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.root_qpos_adr : self.root_qpos_adr + 7] = [0.0, 0.0, STAND_BASE_Z, 1.0, 0.0, 0.0, 0.0]
        for idx, v in zip(self.leg_qpos, LEG_Q_DEFAULT):
            self.data.qpos[idx] = float(v)
        for idx, v in zip(self.arm_qpos, ARM_Q_SAFE):
            self.data.qpos[idx] = float(v)
        self.data.qpos[self.head_qpos[0]] = 0.0
        self.data.qpos[self.head_qpos[1]] = 0.20
        mujoco.mj_forward(self.model, self.data)
        self.last_action.fill(0.0)
        self.history.fill(0.0)
        self.q_leg_des = LEG_Q_DEFAULT.astype(np.float64).copy()
        self.gait_phase = 0.0

    def select_latent(self, vx: float, vy: float, wz: float, carrying: bool) -> torch.Tensor:
        """Command continuous hyperspherical latent combining reward-inferred basis skills + B(s_beh_cmd)."""
        s_beh = torch.tensor(
            [[vx, vy, 0.0, wz, 0.0, 0.0, 1.0 if carrying else 0.0]],
            dtype=torch.float32,
        )
        with torch.no_grad():
            z_direct = self.policy.backward_map(s_beh)

        speed = abs(vx) + abs(vy) + 0.5 * abs(wz)
        if carrying:
            if speed < 0.05:
                return self.skill_latents["carry_stand"]
            latents = [z_direct, self.skill_latents["carry_walk_fwd"]]
            weights = [0.75, 0.25]
            return blend_sphere_latents(latents, weights)
        if speed < 0.05:
            return self.skill_latents["stand"]
        return blend_sphere_latents([z_direct], [1.0])

    def run_segment(
        self, duration: float, vx: float, vy: float, wz: float, carrying: bool = False
    ) -> Dict[str, float]:
        steps = int(round(duration / POLICY_DT))
        substeps = max(1, int(round(POLICY_DT / self.model.opt.timestep)))
        arm_target = ARM_Q_CARRY.astype(np.float64) if carrying else ARM_Q_SAFE.astype(np.float64)

        q0 = self.data.qpos[self.root_qpos_adr : self.root_qpos_adr + 7].copy()
        p0 = q0[:3].copy()
        yaw0 = quat_to_yaw_wxyz(q0[3:7])

        vx_list, vy_list, wz_list, tilt_list, z_list = [], [], [], [], []
        l_contacts, r_contacts = [], []
        fallen = False

        for _ in range(steps):
            quat = self.data.qpos[self.root_qpos_adr + 3 : self.root_qpos_adr + 7]
            ang_vel_b = self.data.qvel[self.root_dof_adr + 3 : self.root_dof_adr + 6]
            lin_vel_w = self.data.qvel[self.root_dof_adr : self.root_dof_adr + 3]
            lin_vel_b = quat_rotate_inverse_wxyz(quat, lin_vel_w)
            proj_grav = quat_rotate_inverse_wxyz(quat, np.array([0.0, 0.0, -1.0]))

            q_leg = np.array([self.data.qpos[i] for i in self.leg_qpos], dtype=np.float32)
            dq_leg = np.array([self.data.qvel[i] for i in self.leg_dof], dtype=np.float32)
            q_arm = np.array([self.data.qpos[i] for i in self.arm_qpos], dtype=np.float32)

            is_moving = (abs(vx) > 0.04) or (abs(vy) > 0.04) or (abs(wz) > 0.06)
            if is_moving:
                self.gait_phase = (self.gait_phase + POLICY_DT * GAIT_FREQ_HZ) % 1.0
            else:
                self.gait_phase = 0.0
            gait_sc = np.array(
                [np.sin(2.0 * np.pi * self.gait_phase), np.cos(2.0 * np.pi * self.gait_phase)],
                dtype=np.float32,
            )

            s_prop = np.concatenate(
                [
                    (ang_vel_b * 0.25).astype(np.float32),
                    proj_grav.astype(np.float32),
                    q_leg - LEG_Q_DEFAULT,
                    dq_leg * 0.05,
                    self.last_action,
                    gait_sc,
                ]
            )
            arm_ctx = np.concatenate([q_arm - ARM_Q_SAFE, np.array([1.0 if carrying else 0.0], dtype=np.float32)])

            z = self.select_latent(vx, vy, wz, carrying)
            with torch.no_grad():
                act = (
                    self.policy.actor_mean(
                        torch.from_numpy(s_prop).unsqueeze(0),
                        torch.from_numpy(self.history.reshape(1, -1)),
                        torch.from_numpy(arm_ctx).unsqueeze(0),
                        z,
                    )
                    .squeeze(0)
                    .numpy()
                )
            act = np.clip(act, -4.0, 4.0)
            self.q_leg_des = LEG_Q_DEFAULT.astype(np.float64) + ACTION_SCALE * act.astype(np.float64)

            self.history = np.concatenate([self.history[1:], s_prop[None, :]], axis=0)
            self.last_action = act.astype(np.float32)

            for _ in range(substeps):
                # Legs: exact training PD without qfrc_bias
                ql = np.array([self.data.qpos[i] for i in self.leg_qpos])
                dql = np.array([self.data.qvel[i] for i in self.leg_dof])
                tau_leg = KP_LEG * (self.q_leg_des - ql) - KD_LEG * dql
                tau_leg = np.clip(tau_leg, -TORQUE_LIMITS_LEG, TORQUE_LIMITS_LEG)
                for a_id, t in zip(self.leg_act, tau_leg):
                    self.data.ctrl[a_id] = float(t)

                # Arms + head: gravity compensated PD
                qa = np.array([self.data.qpos[i] for i in self.arm_qpos])
                dqa = np.array([self.data.qvel[i] for i in self.arm_dof])
                tau_arm = self.kp_arm * (arm_target - qa) - self.kd_arm * dqa + self.data.qfrc_bias[self.arm_dof]
                for a_id, t in zip(self.arm_act, tau_arm):
                    r = self.model.actuator_ctrlrange[a_id]
                    self.data.ctrl[a_id] = float(np.clip(t, r[0], r[1]))

                qh = np.array([self.data.qpos[i] for i in self.head_qpos])
                dqh = np.array([self.data.qvel[i] for i in self.head_dof])
                tau_h = np.array([25.0, 45.0]) * (np.array([0.0, 0.20]) - qh) - np.array([3.5, 5.5]) * dqh + self.data.qfrc_bias[self.head_dof]
                for a_id, t in zip(self.head_act, tau_h):
                    r = self.model.actuator_ctrlrange[a_id]
                    self.data.ctrl[a_id] = float(np.clip(t, r[0], r[1]))

                # Simulated 1.2 kg tote payload (~5.89 N per hand) when carrying
                if carrying:
                    self.data.xfrc_applied[self.l_hand_body_id, 2] = -5.886
                    self.data.xfrc_applied[self.r_hand_body_id, 2] = -5.886
                else:
                    self.data.xfrc_applied[self.l_hand_body_id, 2] = 0.0
                    self.data.xfrc_applied[self.r_hand_body_id, 2] = 0.0

                mujoco.mj_step(self.model, self.data)

            pz = float(self.data.qpos[self.root_qpos_adr + 2])
            tilt_deg = float(np.degrees(np.arccos(np.clip(-proj_grav[2], -1.0, 1.0))))
            vx_list.append(float(lin_vel_b[0]))
            vy_list.append(float(lin_vel_b[1]))
            wz_list.append(float(ang_vel_b[2]))
            tilt_list.append(tilt_deg)
            z_list.append(pz)
            l_contacts.append(float(self.data.sensordata[self.l_foot_touch_adr] > 15.0))
            r_contacts.append(float(self.data.sensordata[self.r_foot_touch_adr] > 15.0))

            if pz < 0.56 or tilt_deg > 50.0:
                fallen = True
                break

        p1 = self.data.qpos[self.root_qpos_adr : self.root_qpos_adr + 3]
        yaw1 = quat_to_yaw_wxyz(self.data.qpos[self.root_qpos_adr + 3 : self.root_qpos_adr + 7])
        vx_arr = np.asarray(vx_list, dtype=float)
        steady_vx = vx_arr[min(len(vx_arr) - 1, 50) :]  # after 1.0 s ramp-up
        rev_pct = 0.0
        if vx > 0.10:
            rev_pct = float(np.mean(steady_vx < 0.0) * 100.0)
        elif vx < -0.10:
            rev_pct = float(np.mean(steady_vx > 0.0) * 100.0)
        return {
            "fallen": float(fallen),
            "dx": float(p1[0] - p0[0]),
            "dy": float(p1[1] - p0[1]),
            "dyaw_deg": float(np.degrees(wrap_angle(yaw1 - yaw0))),
            "mean_vx": float(np.mean(vx_arr)),
            "vx_std": float(np.std(steady_vx)),
            "rev_pct": rev_pct,
            "mean_vy": float(np.mean(vy_list)),
            "mean_wz": float(np.mean(wz_list)),
            "max_tilt_deg": float(np.max(tilt_list)),
            "min_z": float(np.min(z_list)),
            "l_duty": float(np.mean(l_contacts)),
            "r_duty": float(np.mean(r_contacts)),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default=str(PROJECT_ROOT / "checkpoints/kuavo_ibfm/ibfm_policy.pt"))
    parser.add_argument("--latents", type=str, default=str(PROJECT_ROOT / "checkpoints/kuavo_ibfm/skill_latents.npz"))
    args = parser.parse_args()

    runner = StandaloneIBFMRunner(
        PROJECT_ROOT / "scene/kuavo_tote_scene.xml",
        Path(args.ckpt),
        Path(args.latents),
    )

    tests = [
        ("stand_4s", 4.0, 0.0, 0.0, 0.0, False),
        ("walk_fwd_4s", 4.0, 0.45, 0.0, 0.0, False),
        ("walk_bwd_3s", 3.0, -0.25, 0.0, 0.0, False),
        ("turn_left_3s", 3.0, 0.0, 0.0, 0.65, False),
        ("turn_right_3s", 3.0, 0.0, 0.0, -0.65, False),
        ("carry_stand_3s", 3.0, 0.0, 0.0, 0.0, True),
        ("carry_walk_4s", 4.0, 0.32, 0.0, 0.0, True),
        ("carry_bwd_3s", 3.0, -0.24, 0.0, 0.0, True),
        ("carry_turnL_3s", 3.0, 0.0, 0.0, 0.45, True),
    ]

    all_ok = True
    for name, dur, vx, vy, wz, carry in tests:
        runner.reset()
        res = runner.run_segment(dur, vx, vy, wz, carry)
        ok = (res["fallen"] == 0.0) and (res["max_tilt_deg"] < 20.0)
        all_ok = all_ok and ok
        print(
            f"[{name:14s}] fallen={int(res['fallen'])} | mean_vx={res['mean_vx']:+.3f} (cmd {vx:+.2f}, std={res['vx_std']:.3f}, rev={res['rev_pct']:.1f}%) | "
            f"mean_wz={res['mean_wz']:+.3f} (cmd {wz:+.2f}) | dx={res['dx']:+.2f}m | dyaw={res['dyaw_deg']:+.1f}deg | "
            f"tilt={res['max_tilt_deg']:.1f}deg | z_min={res['min_z']:.3f} | duty=({res['l_duty']:.2f},{res['r_duty']:.2f})"
        )
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
