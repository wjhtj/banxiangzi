"""50 Hz Free-Floating I-BFM Locomotion Controller for Kuavo 4 Pro in MuJoCo.

Replaces the legacy planar-base + LIPM gait generator completely.
Uses the trained Forward-Backward hyperspherical representation + sphere_log_map
Residual Actor + zero-shot reward-inferred skill latents (Roboparty/I-BFM-Code).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import mujoco
import numpy as np
import torch

from .ibfm.model import (
    ACTION_DIM,
    ACTION_SCALE,
    ARM_JOINTS,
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
from .ibfm.spherical import blend_sphere_latents
from .ibfm.ttla import SphericalTTLA


def quat_rotate_inverse_wxyz(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3D vector v from world frame into body frame given MuJoCo wxyz quat."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    q_vec = np.array([x, y, z], dtype=np.float64)
    a = v * (2.0 * w * w - 1.0)
    b = np.cross(q_vec, v) * w * 2.0
    c = q_vec * float(np.dot(q_vec, v)) * 2.0
    return a - b + c


@dataclass
class IBFMLocomotionState:
    """Telemetry snapshot of the I-BFM neural locomotion policy."""

    vx_cmd: float = 0.0
    vy_cmd: float = 0.0
    wz_cmd: float = 0.0
    carrying: bool = False
    active_skill: str = "stand"
    l_contact: bool = True
    r_contact: bool = True
    latent_norm: float = float(np.sqrt(Z_DIM))
    pelvis_z: float = STAND_BASE_Z
    upright_deg: float = 0.0
    ttla_angle_deg: float = 0.0
    ttla_delta_norm: float = 0.0


class KuavoIBFMLocomotionController:
    """Queries trained I-BFM sphere-log Residual Actor at 50 Hz using pure onboard proprioception."""

    def __init__(
        self,
        model: mujoco.MjModel,
        ckpt_path: str | Path,
        latents_path: str | Path,
        device: str = "cpu",
        enable_ttla: bool = True,
    ) -> None:
        self.mj_model = model
        self.device = torch.device(device)
        if self.device.type == "cpu":
            torch.set_num_threads(1)

        self.root_qpos_adr = int(
            model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "root_freejoint")]
        )
        self.root_dof_adr = int(
            model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "root_freejoint")]
        )
        self.leg_qpos_ids = [
            int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)])
            for n in LEG_JOINTS
        ]
        self.leg_dof_ids = [
            int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)])
            for n in LEG_JOINTS
        ]
        self.arm_qpos_ids = [
            int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)])
            for n in ARM_JOINTS
        ]

        l_touch_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "l_foot_touch")
        r_touch_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "r_foot_touch")
        self.l_foot_touch_adr = int(model.sensor_adr[l_touch_id]) if l_touch_id >= 0 else -1
        self.r_foot_touch_adr = int(model.sensor_adr[r_touch_id]) if r_touch_id >= 0 else -1

        self.policy = KuavoIBFMModel().to(self.device).eval()
        ckpt = torch.load(Path(ckpt_path), map_location=self.device, weights_only=True)
        self.policy.load_state_dict(ckpt["model"])

        npz = np.load(Path(latents_path))
        self.skill_latents: Dict[str, torch.Tensor] = {
            k: torch.from_numpy(npz[k]).to(self.device, dtype=torch.float32).unsqueeze(0)
            for k in npz.files
        }

        self.last_action = np.zeros(ACTION_DIM, dtype=np.float32)
        self.history = np.zeros((HISTORY_LEN, PROP_DIM), dtype=np.float32)
        self.q_leg_des = LEG_Q_DEFAULT.astype(np.float64).copy()
        self.time_accum = 0.0
        self.gait_phase = 0.0
        self.enable_ttla = bool(enable_ttla)
        self.ttla = SphericalTTLA(z_dim=Z_DIM, device=self.device)
        self.state = IBFMLocomotionState()

    def reset(self) -> None:
        self.last_action.fill(0.0)
        self.history.fill(0.0)
        self.q_leg_des = LEG_Q_DEFAULT.astype(np.float64).copy()
        self.time_accum = 0.0
        self.gait_phase = 0.0
        self.ttla.reset()
        self.state = IBFMLocomotionState()

    def _select_latent(self, vx: float, vy: float, wz: float, carrying: bool) -> tuple[torch.Tensor, str]:
        s_beh = torch.tensor(
            [[vx, vy, 0.0, wz, 0.0, 0.0, 1.0 if carrying else 0.0]],
            device=self.device,
            dtype=torch.float32,
        )
        with torch.no_grad():
            z_direct = self.policy.backward_map(s_beh)

        speed = abs(vx) + abs(vy) + 0.5 * abs(wz)
        if carrying:
            if speed < 0.04:
                return (
                    blend_sphere_latents([self.skill_latents["carry_stand"], z_direct], [0.65, 0.35]),
                    "carry_stand",
                )
            latents: List[torch.Tensor] = [z_direct]
            weights: List[float] = [0.70]
            best_skill = "carry_walk_fwd" if vx >= -0.05 else "carry_walk_bwd"
            if vx > 0.04:
                latents.append(self.skill_latents["carry_walk_fwd"])
                weights.append(0.30 * min(1.0, max(0.2, abs(vx) / 0.32)))
            elif vx < -0.04:
                latents.append(self.skill_latents["carry_walk_bwd"])
                weights.append(0.30 * min(1.0, max(0.2, abs(vx) / 0.22)))
            if abs(wz) > 0.12:
                tk = "carry_turn_left" if wz > 0 else "carry_turn_right"
                latents.append(self.skill_latents[tk])
                weights.append(0.20 * min(1.0, abs(wz) / 0.55))
                if abs(vx) < 0.10:
                    best_skill = tk
            return blend_sphere_latents(latents, weights), best_skill

        if speed < 0.04:
            return (
                blend_sphere_latents([self.skill_latents["stand"], z_direct], [0.65, 0.35]),
                "stand",
            )

        latents = [z_direct]
        weights = [0.75]
        # Pick dominant locomotion skill label
        scores = {
            "walk_fwd": max(0.0, vx) / 0.45,
            "walk_bwd": max(0.0, -vx) / 0.28,
            "strafe_left": max(0.0, vy) / 0.22,
            "strafe_right": max(0.0, -vy) / 0.22,
            "turn_left": max(0.0, wz) / 0.65,
            "turn_right": max(0.0, -wz) / 0.65,
        }
        best_skill = max(scores.items(), key=lambda kv: kv[1])[0]
        for k, sc in scores.items():
            if sc > 0.05 and k in self.skill_latents:
                latents.append(self.skill_latents[k])
                weights.append(0.25 * min(1.0, sc))
        return blend_sphere_latents(latents, weights), best_skill

    def update(
        self,
        data: mujoco.MjData,
        dt: float,
        vx_cmd: float,
        vy_cmd: float,
        wz_cmd: float,
        carrying: bool = False,
        force_step: bool = False,
        vel_est_body: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Advance 50 Hz I-BFM policy clock and return desired 12-DOF leg joint positions."""
        self.time_accum += float(dt)
        if not force_step and self.time_accum < POLICY_DT - 1e-6:
            return self.q_leg_des

        if self.time_accum >= POLICY_DT - 1e-6:
            self.time_accum %= POLICY_DT

        quat = data.qpos[self.root_qpos_adr + 3 : self.root_qpos_adr + 7]
        ang_vel_b = data.qvel[self.root_dof_adr + 3 : self.root_dof_adr + 6]
        proj_grav = quat_rotate_inverse_wxyz(quat, np.array([0.0, 0.0, -1.0]))

        q_leg = np.array([data.qpos[i] for i in self.leg_qpos_ids], dtype=np.float32)
        dq_leg = np.array([data.qvel[i] for i in self.leg_dof_ids], dtype=np.float32)
        q_arm = np.array([data.qpos[i] for i in self.arm_qpos_ids], dtype=np.float32)

        is_moving = (abs(vx_cmd) > 0.04) or (abs(vy_cmd) > 0.04) or (abs(wz_cmd) > 0.06)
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
        arm_ctx = np.concatenate(
            [q_arm - ARM_Q_SAFE, np.array([1.0 if carrying else 0.0], dtype=np.float32)]
        )

        z_cmd, skill_name = self._select_latent(vx_cmd, vy_cmd, wz_cmd, carrying)
        if self.enable_ttla:
            if vel_est_body is None:
                lin_vel_w = data.qvel[self.root_dof_adr : self.root_dof_adr + 3]
                lin_vel_b = quat_rotate_inverse_wxyz(quat, lin_vel_w)
                est_vel = np.array([float(lin_vel_b[0]), float(lin_vel_b[1]), float(ang_vel_b[2])], dtype=np.float64)
            else:
                est_vel = np.asarray(vel_est_body[:3], dtype=np.float64)
            z_cmd = self.ttla.adapt(
                z_cmd,
                self.skill_latents,
                np.array([vx_cmd, vy_cmd, wz_cmd], dtype=np.float64),
                est_vel,
                carrying=bool(carrying),
            )
            ttla_ang = float(self.ttla.telemetry.geodesic_angle_deg)
            ttla_dn = float(self.ttla.telemetry.delta_norm)
        else:
            ttla_ang = 0.0
            ttla_dn = 0.0

        with torch.no_grad():
            sp_t = torch.from_numpy(s_prop).to(self.device).unsqueeze(0)
            h_t = torch.from_numpy(self.history.reshape(1, -1)).to(self.device)
            ac_t = torch.from_numpy(arm_ctx).to(self.device).unsqueeze(0)
            act = self.policy.actor_mean(sp_t, h_t, ac_t, z_cmd, detach_b_obs=True).squeeze(0).cpu().numpy()

        act = np.clip(act, -4.0, 4.0).astype(np.float32)
        self.q_leg_des = LEG_Q_DEFAULT.astype(np.float64) + ACTION_SCALE * act.astype(np.float64)
        self.history = np.concatenate([self.history[1:], s_prop[None, :]], axis=0)
        self.last_action = act

        l_contact = bool(
            self.l_foot_touch_adr >= 0 and data.sensordata[self.l_foot_touch_adr] > 15.0
        )
        r_contact = bool(
            self.r_foot_touch_adr >= 0 and data.sensordata[self.r_foot_touch_adr] > 15.0
        )
        pelvis_z = float(data.qpos[self.root_qpos_adr + 2])
        upright_deg = float(np.degrees(np.arccos(np.clip(-proj_grav[2], -1.0, 1.0))))
        self.state = IBFMLocomotionState(
            vx_cmd=float(vx_cmd),
            vy_cmd=float(vy_cmd),
            wz_cmd=float(wz_cmd),
            carrying=bool(carrying),
            active_skill=skill_name,
            l_contact=l_contact,
            r_contact=r_contact,
            latent_norm=float(torch.linalg.vector_norm(z_cmd).item()),
            pelvis_z=pelvis_z,
            upright_deg=upright_deg,
            ttla_angle_deg=ttla_ang,
            ttla_delta_norm=ttla_dn,
        )
        return self.q_leg_des

    def compute_leg_torques(self, data: mujoco.MjData) -> np.ndarray:
        """Compute exact training-matched PD leg torques (no qfrc_bias)."""
        q_leg = np.array([data.qpos[i] for i in self.leg_qpos_ids], dtype=np.float64)
        dq_leg = np.array([data.qvel[i] for i in self.leg_dof_ids], dtype=np.float64)
        tau = KP_LEG * (self.q_leg_des - q_leg) - KD_LEG * dq_leg
        return np.clip(tau, -TORQUE_LIMITS_LEG, TORQUE_LIMITS_LEG)
