"""Whole-body controller for Kuavo 4 Pro using free-floating I-BFM RL locomotion
and gravity-compensated dual-arm 6-DOF PD manipulation (zero artificial base or LIPM)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Dict, Optional, Tuple

import mujoco
import numpy as np

if TYPE_CHECKING:
    from .kinematics import DualArmIK

from .contact_planner import (
    CarryContactMode,
    ForceAndContactPlanner,
    GripForcePlan,
    InWalkRegraspController,
)
from .ibfm.model import LEG_JOINTS, LEG_Q_DEFAULT, STAND_BASE_Z
from .ibfm_locomotion import (
    IBFMLocomotionState,
    KuavoIBFMLocomotionController,
    quat_rotate_inverse_wxyz,
)
from .kinematics import (
    LEFT_ARM_JOINTS,
    LEFT_ARM_SAFE,
    RIGHT_ARM_JOINTS,
    RIGHT_ARM_SAFE,
)
from .pose_controller import SE2ControlGains, SE2VelocityController

HEAD_JOINTS = ["zhead_1_joint", "zhead_2_joint"]


def wrap_angle(angle: float) -> float:
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


class WholeBodyController:
    """Actuates Kuavo's 12 leg joints via 50 Hz I-BFM policy and 16 upper-body joints via PD+gravity."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        config: Dict,
        ckpt_path: Optional[str | Path] = None,
        latents_path: Optional[str | Path] = None,
        enable_ttla: bool = True,
        enable_gimbal: bool = True,
    ):
        self.model = model
        self.data = data
        self.config = config
        self.rcfg = config["robot"]

        self.use_grasp_assist = bool(self.rcfg.get("use_grasp_assist", False))

        # Free-floating pelvis root joint
        root_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "root_freejoint")
        self.root_qpos_adr = int(model.jnt_qposadr[root_jid])
        self.root_dof_adr = int(model.jnt_dofadr[root_jid])

        # Joint, DOF, and actuator index mappings
        self.leg_qpos_ids = [self._jnt_qpos(n) for n in LEG_JOINTS]
        self.leg_dof_ids = [self._jnt_dof(n) for n in LEG_JOINTS]
        self.leg_act_ids = [self._act_id(f"{n}_motor") for n in LEG_JOINTS]

        self.larm_qpos_ids = [self._jnt_qpos(n) for n in LEFT_ARM_JOINTS]
        self.larm_dof_ids = [self._jnt_dof(n) for n in LEFT_ARM_JOINTS]
        self.larm_act_ids = [self._act_id(f"{n}_motor") for n in LEFT_ARM_JOINTS]

        self.rarm_qpos_ids = [self._jnt_qpos(n) for n in RIGHT_ARM_JOINTS]
        self.rarm_dof_ids = [self._jnt_dof(n) for n in RIGHT_ARM_JOINTS]
        self.rarm_act_ids = [self._act_id(f"{n}_motor") for n in RIGHT_ARM_JOINTS]

        self.head_qpos_ids = [self._jnt_qpos(n) for n in HEAD_JOINTS]
        self.head_dof_ids = [self._jnt_dof(n) for n in HEAD_JOINTS]
        self.head_act_ids = [self._act_id(f"{n}_motor") for n in HEAD_JOINTS]

        # Optional grasp assist weld IDs
        self.l_weld_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "l_grasp_assist")
        self.r_weld_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "r_grasp_assist")

        # Touch sensor addresses (palms + optional whole-body chest & forearm pads)
        self.l_touch_adr = self._sensor_adr("l_palm_touch")
        self.r_touch_adr = self._sensor_adr("r_palm_touch")
        self.chest_touch_adr = self._opt_sensor_adr("chest_touch")
        self.l_forearm_touch_adr = self._opt_sensor_adr("l_forearm_touch")
        self.r_forearm_touch_adr = self._opt_sensor_adr("r_forearm_touch")

        self.l_palm_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "l_hand_palm")
        self.r_palm_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "r_hand_palm")
        self.l_forearm_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "l_forearm_site")
        self.r_forearm_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "r_forearm_site")
        self._jacp = np.zeros((3, model.nv), dtype=float)

        # Upper-body PD gains (legs use exact I-BFM training KP_LEG / KD_LEG inside locomotion controller)
        self.kp_arm = np.array([280.0, 280.0, 200.0, 240.0, 95.0, 95.0, 95.0], dtype=float)
        self.kd_arm = np.array([28.0, 28.0, 20.0, 24.0, 9.5, 9.5, 9.5], dtype=float)
        self.kp_head = np.array([25.0, 45.0], dtype=float)
        self.kd_head = np.array([3.5, 5.5], dtype=float)

        # Resolve I-BFM checkpoint & reward-inferred skill latents
        project_root = Path(__file__).resolve().parent.parent
        resolved_ckpt = (
            Path(ckpt_path)
            if ckpt_path is not None
            else project_root / self.rcfg.get("ibfm_ckpt", "checkpoints/kuavo_ibfm/ibfm_policy.pt")
        )
        resolved_latents = (
            Path(latents_path)
            if latents_path is not None
            else project_root / self.rcfg.get("ibfm_latents", "checkpoints/kuavo_ibfm/skill_latents.npz")
        )
        self.locomotion = KuavoIBFMLocomotionController(
            model, resolved_ckpt, resolved_latents, device="cpu", enable_ttla=enable_ttla
        )
        self.enable_gimbal = bool(enable_gimbal)

        self.se2_ctrl = SE2VelocityController(
            SE2ControlGains(
                max_vx=float(self.rcfg.get("max_lin_vel", 0.45)),
                max_vy=0.20,
                max_wz=float(self.rcfg.get("max_ang_vel", 0.70)),
                carry_max_vx=float(self.rcfg.get("carry_max_lin_vel", 0.32)),
                carry_max_vy=0.14,
                carry_max_wz=float(self.rcfg.get("carry_max_ang_vel", 0.50)),
            )
        )

        # Internal commanded references
        self.base_cmd = np.array(self.rcfg["home_pose"], dtype=float)
        self.cmd_vel_body = np.zeros(3, dtype=float)
        self.carrying = False
        self.q_larm_cmd = LEFT_ARM_SAFE.copy()
        self.q_rarm_cmd = RIGHT_ARM_SAFE.copy()
        self.q_head_cmd = np.array([0.0, 0.05], dtype=float)
        self.grasp_assist_active = False
        self.arm_swing_enabled = False
        self.q_leg_cmd = LEG_Q_DEFAULT.astype(float).copy()
        self._stable_steps = 0

        # Active 50 Hz IMU world-frame gimbal, multi-contact force plan & in-walk regrasp
        self.contact_planner = ForceAndContactPlanner()
        self.regrasp_ctrl = InWalkRegraspController()
        self._grip_plan: Optional[GripForcePlan] = None
        self._arm_ff_l = np.zeros(7, dtype=float)
        self._arm_ff_r = np.zeros(7, dtype=float)
        self._last_wrist_util = 0.0
        self._gimbal_active = False
        self._gimbal_ik: Optional["DualArmIK"] = None
        self._gimbal_box_rel = np.array([0.38, 0.0, 1.03], dtype=float)
        self._gimbal_box_width_y = 0.32
        self._gimbal_base_squeeze = 0.032
        self._gimbal_squeeze_offset = 0.0
        self._gimbal_rp_filt = np.zeros(2, dtype=float)  # [roll, pitch]
        self._gimbal_pz_filt = float(STAND_BASE_Z)
        self._gimbal_time_accum = 0.0

    def _opt_sensor_adr(self, name: str) -> int:
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        return int(self.model.sensor_adr[sid]) if sid >= 0 else -1

    def _jnt_qpos(self, name: str) -> int:
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        return int(self.model.jnt_qposadr[jid])

    def _jnt_dof(self, name: str) -> int:
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        return int(self.model.jnt_dofadr[jid])

    def _act_id(self, name: str) -> int:
        return int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name))

    def _sensor_adr(self, name: str) -> int:
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        return int(self.model.sensor_adr[sid])

    def reset_robot_state(self, home_pose: Optional[np.ndarray] = None) -> None:
        pose = np.array(self.rcfg["home_pose"], dtype=float) if home_pose is None else np.asarray(home_pose, dtype=float)
        self.base_cmd = pose.copy()
        self.cmd_vel_body[:] = 0.0
        self.carrying = False
        self.q_larm_cmd = LEFT_ARM_SAFE.copy()
        self.q_rarm_cmd = RIGHT_ARM_SAFE.copy()
        self.q_head_cmd = np.array([0.0, 0.05], dtype=float)
        self.arm_swing_enabled = False
        self.set_grasp_assist(False)

        yaw = float(pose[2])
        stand_z = float(self.rcfg.get("stand_base_z", STAND_BASE_Z))
        self.data.qpos[self.root_qpos_adr : self.root_qpos_adr + 3] = [float(pose[0]), float(pose[1]), stand_z]
        self.data.qpos[self.root_qpos_adr + 3 : self.root_qpos_adr + 7] = [
            np.cos(0.5 * yaw),
            0.0,
            0.0,
            np.sin(0.5 * yaw),
        ]
        self.q_leg_cmd = LEG_Q_DEFAULT.astype(float).copy()
        self.data.qpos[self.leg_qpos_ids] = self.q_leg_cmd
        self.data.qpos[self.larm_qpos_ids] = self.q_larm_cmd
        self.data.qpos[self.rarm_qpos_ids] = self.q_rarm_cmd
        self.data.qpos[self.head_qpos_ids] = self.q_head_cmd
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self.locomotion.reset()
        self.se2_ctrl.reset()
        self._stable_steps = 0
        self._grip_plan = None
        self.regrasp_ctrl.reset()
        self._arm_ff_l[:] = 0.0
        self._arm_ff_r[:] = 0.0
        self._last_wrist_util = 0.0
        self._gimbal_active = False
        self._gimbal_squeeze_offset = 0.0
        self._gimbal_rp_filt[:] = 0.0
        self._gimbal_pz_filt = float(STAND_BASE_Z)
        self._gimbal_time_accum = 0.0
        self.q_leg_cmd = self.locomotion.update(self.data, 0.0, 0.0, 0.0, 0.0, carrying=False, force_step=True)

    def get_base_pose(self) -> np.ndarray:
        """Returns live pelvis [x, y, yaw] in world frame from <freejoint/>."""
        p = self.data.qpos[self.root_qpos_adr : self.root_qpos_adr + 3]
        q = self.data.qpos[self.root_qpos_adr + 3 : self.root_qpos_adr + 7]
        w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
        yaw = float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
        return np.array([float(p[0]), float(p[1]), yaw], dtype=float)

    def get_base_pose_7d(self) -> np.ndarray:
        """Returns exact 7D pelvis pose [x, y, z, qw, qx, qy, qz] for live-tilt-compensated IK."""
        return self.data.qpos[self.root_qpos_adr : self.root_qpos_adr + 7].copy()

    def get_base_velocity_body(self) -> np.ndarray:
        """Returns live body-frame velocity [vx, vy, wz]."""
        quat = self.data.qpos[self.root_qpos_adr + 3 : self.root_qpos_adr + 7]
        lin_vel_w = self.data.qvel[self.root_dof_adr : self.root_dof_adr + 3]
        lin_vel_b = quat_rotate_inverse_wxyz(quat, lin_vel_w)
        ang_vel_b = self.data.qvel[self.root_dof_adr + 3 : self.root_dof_adr + 6]
        return np.array([float(lin_vel_b[0]), float(lin_vel_b[1]), float(ang_vel_b[2])], dtype=float)

    def get_locomotion_state(self) -> IBFMLocomotionState:
        return self.locomotion.state

    def is_double_support_stable(self, max_speed: float = 0.14, max_wz: float = 0.25) -> bool:
        """True when both feet are grounded and pelvis velocities have calmed."""
        st = self.locomotion.state
        vel_b = self.get_base_velocity_body()
        speed = float(np.hypot(vel_b[0], vel_b[1]))
        ok_now = bool(st.l_contact and st.r_contact and speed <= max_speed and abs(vel_b[2]) <= max_wz and st.upright_deg < 12.0)
        self._stable_steps = (self._stable_steps + 1) if ok_now else 0
        return self._stable_steps >= 3

    def is_fallen(self) -> bool:
        """True if pelvis collapsed below 0.56 m or torso tilted past 45 degrees."""
        pz = float(self.data.qpos[self.root_qpos_adr + 2])
        quat = self.data.qpos[self.root_qpos_adr + 3 : self.root_qpos_adr + 7]
        proj_g = quat_rotate_inverse_wxyz(quat, np.array([0.0, 0.0, -1.0]))
        tilt_deg = float(np.degrees(np.arccos(np.clip(-proj_g[2], -1.0, 1.0))))
        return bool(pz < 0.56 or tilt_deg > 45.0 or not np.isfinite(pz))

    def get_arm_qpos(self) -> Tuple[np.ndarray, np.ndarray]:
        return (
            self.data.qpos[self.larm_qpos_ids].copy(),
            self.data.qpos[self.rarm_qpos_ids].copy(),
        )

    def get_palm_touch(self) -> Tuple[float, float]:
        return (
            float(self.data.sensordata[self.l_touch_adr]),
            float(self.data.sensordata[self.r_touch_adr]),
        )

    def get_multicontact_touch(self) -> Dict[str, float]:
        """Return onboard normal contact forces across palms, chest brace pad, and forearms."""
        return {
            "l_palm": float(self.data.sensordata[self.l_touch_adr]) if self.l_touch_adr >= 0 else 0.0,
            "r_palm": float(self.data.sensordata[self.r_touch_adr]) if self.r_touch_adr >= 0 else 0.0,
            "chest": float(self.data.sensordata[self.chest_touch_adr]) if self.chest_touch_adr >= 0 else 0.0,
            "l_forearm": float(self.data.sensordata[self.l_forearm_touch_adr]) if self.l_forearm_touch_adr >= 0 else 0.0,
            "r_forearm": float(self.data.sensordata[self.r_forearm_touch_adr]) if self.r_forearm_touch_adr >= 0 else 0.0,
        }

    def get_wrist_torque_util(self) -> float:
        """Peak wrist actuator utilization ratio relative to Kuavo's official 14.1 Nm limit."""
        return float(self._last_wrist_util)

    def set_grip_plan(self, plan: Optional[GripForcePlan], enable_inwalk_regrasp: bool = True) -> None:
        """Activate or clear a pre-computed mass-conditioned grip & multi-contact force plan."""
        self._grip_plan = plan
        self.regrasp_ctrl.enabled = bool(enable_inwalk_regrasp)
        if plan is None:
            self._arm_ff_l[:] = 0.0
            self._arm_ff_r[:] = 0.0
            self.regrasp_ctrl.state = self.regrasp_ctrl.IDLE
            self.regrasp_ctrl.phase_timer = 0.0
            self.regrasp_ctrl.anomaly_timer = 0.0
            self.regrasp_ctrl.cooldown_left = 0.0

    def set_grasp_assist(self, active: bool) -> None:
        if not self.use_grasp_assist:
            active = False
        self.grasp_assist_active = active
        for wid in (self.l_weld_id, self.r_weld_id):
            if wid < 0:
                continue
            if active:
                b1 = int(self.model.eq_obj1id[wid])
                b2 = int(self.model.eq_obj2id[wid])
                p1 = self.data.xpos[b1]
                p2 = self.data.xpos[b2]
                R1 = self.data.xmat[b1].reshape(3, 3)
                q1 = self.data.xquat[b1]
                q2 = self.data.xquat[b2]
                q1_inv = np.zeros(4, dtype=float)
                q_rel = np.zeros(4, dtype=float)
                mujoco.mju_negQuat(q1_inv, q1)
                mujoco.mju_mulQuat(q_rel, q1_inv, q2)
                self.model.eq_data[wid, 0:3] = 0.0
                self.model.eq_data[wid, 3:6] = R1.T @ (p2 - p1)
                self.model.eq_data[wid, 6:10] = q_rel
                self.model.eq_data[wid, 10] = 1.0
                self.data.eq_active[wid] = 1
            else:
                self.data.eq_active[wid] = 0

    def set_arm_targets(self, q_left: np.ndarray, q_right: np.ndarray) -> None:
        self.q_larm_cmd = np.asarray(q_left, dtype=float).copy()
        self.q_rarm_cmd = np.asarray(q_right, dtype=float).copy()

    def set_head_angles(self, yaw: float, pitch: float) -> None:
        self.q_head_cmd = np.array([
            float(np.clip(yaw, -1.2, 1.2)),
            float(np.clip(pitch, -0.45, 0.70)),
        ], dtype=float)

    def look_at_world_point(self, target_world: np.ndarray) -> None:
        """Compute head yaw & pitch so head_camera points toward target_world."""
        base = self.get_base_pose()
        head_pos = np.array([base[0], base[1], float(self.rcfg["stand_base_z"]) + 0.75], dtype=float)
        vec = np.asarray(target_world, dtype=float) - head_pos
        horiz = float(np.hypot(vec[0], vec[1]))
        world_yaw = float(np.arctan2(vec[1], vec[0]))
        rel_yaw = wrap_angle(world_yaw - base[2])
        desired_down_angle = float(np.arctan2(-vec[2], max(horiz, 0.15)))
        head_pitch = desired_down_angle - 0.488
        self.set_head_angles(rel_yaw, head_pitch)

    def step_base_toward(
        self,
        target_pose: np.ndarray,
        dt: float,
        carrying: bool = False,
        pos_tol: float = 0.04,
        yaw_tol: float = 0.06,
        settle_feet: bool = True,
    ) -> bool:
        """Track target SE(2) pose via closed-loop Twist commands into I-BFM locomotion."""
        if self.is_fallen():
            return False

        tgt = np.asarray(target_pose, dtype=float)
        if np.linalg.norm(tgt[:2] - self.base_cmd[:2]) > 0.05 or abs(wrap_angle(tgt[2] - self.base_cmd[2])) > 0.15:
            self.se2_ctrl.reset()
        self.base_cmd = tgt.copy()
        actual = self.get_base_pose()
        vx, vy, wz, reached = self.se2_ctrl.compute_cmd_vel(
            actual,
            target_pose,
            dt,
            carrying=carrying,
            pos_tol=pos_tol,
            yaw_tol=yaw_tol,
        )
        if reached:
            vx, vy, wz = 0.0, 0.0, 0.0
        self.apply_cmd_vel(vx, vy, wz, dt, carrying=carrying)

        if not reached:
            self._stable_steps = 0
            return False
        if not settle_feet:
            return True
        return self.is_double_support_stable()

    def set_carry_gimbal(
        self,
        active: bool,
        ik: Optional["DualArmIK"] = None,
        box_rel_pos: Optional[np.ndarray] = None,
        box_width_y: float = 0.32,
        base_squeeze: float = 0.032,
    ) -> None:
        """Enable/disable 50 Hz IMU world-level carry gimbal + palm contact impedance."""
        if not self.enable_gimbal:
            active = False
        self._gimbal_active = bool(active)
        if active:
            if ik is not None:
                self._gimbal_ik = ik
            if box_rel_pos is not None:
                self._gimbal_box_rel = np.asarray(box_rel_pos, dtype=float).copy()
            self._gimbal_box_width_y = float(box_width_y)
            self._gimbal_base_squeeze = float(base_squeeze)
            self._gimbal_squeeze_offset = 0.0
            self._gimbal_time_accum = 0.0
            quat = self.data.qpos[self.root_qpos_adr + 3 : self.root_qpos_adr + 7]
            roll0, pitch0 = self._imu_roll_pitch(quat)
            self._gimbal_rp_filt = np.array([roll0, pitch0], dtype=float)
            self._gimbal_pz_filt = float(self.data.qpos[self.root_qpos_adr + 2])

    @staticmethod
    def _imu_roll_pitch(quat_wxyz: np.ndarray) -> Tuple[float, float]:
        w, x, y, z = float(quat_wxyz[0]), float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3])
        sinr_cosp = 2.0 * (w * x + y * z)
        cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
        roll = float(np.arctan2(sinr_cosp, cosr_cosp))
        sinp = float(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
        pitch = float(np.arcsin(sinp))
        return roll, pitch

    def update_carry_gimbal(self, dt: float) -> None:
        """50 Hz active world-level wrist/arm compensation using pure onboard IMU + palm touch."""
        if (not self._gimbal_active) or (self._gimbal_ik is None):
            return
        self._gimbal_time_accum += float(dt)
        if self._gimbal_time_accum < 0.02 - 1e-6:
            return
        self._gimbal_time_accum %= 0.02

        quat = self.data.qpos[self.root_qpos_adr + 3 : self.root_qpos_adr + 7]
        roll_raw, pitch_raw = self._imu_roll_pitch(quat)
        pz_raw = float(self.data.qpos[self.root_qpos_adr + 2])

        # Low-pass filter torso attitude (IMU) and pelvis vertical bobbing to reject sharp heel-strike noise
        self._gimbal_rp_filt = 0.68 * self._gimbal_rp_filt + 0.32 * np.array([roll_raw, pitch_raw], dtype=float)
        self._gimbal_pz_filt = 0.65 * self._gimbal_pz_filt + 0.35 * pz_raw

        roll_f = float(np.clip(self._gimbal_rp_filt[0], -0.28, 0.28))
        pitch_f = float(np.clip(self._gimbal_rp_filt[1], -0.28, 0.28))

        # Build gravity-aligned local torso quaternion R = R_y(pitch_f) @ R_x(roll_f) (yaw=0)
        cr, sr = float(np.cos(0.5 * roll_f)), float(np.sin(0.5 * roll_f))
        cp, sp = float(np.cos(0.5 * pitch_f)), float(np.sin(0.5 * pitch_f))
        q_roll = np.array([cr, sr, 0.0, 0.0], dtype=float)
        q_pitch = np.array([cp, 0.0, sp, 0.0], dtype=float)
        q_rp = np.zeros(4, dtype=float)
        mujoco.mju_mulQuat(q_rp, q_pitch, q_roll)

        # Whole-body multi-contact & palm impedance + in-walk regrasping
        touch = self.get_multicontact_touch()
        lstate = self.get_locomotion_state()
        moving = (abs(self.cmd_vel_body[0]) > 0.04) or (abs(self.cmd_vel_body[1]) > 0.04) or (abs(self.cmd_vel_body[2]) > 0.06)
        plan = self._grip_plan
        mode = plan.mode if plan is not None else CarryContactMode.SUSPENDED_FAST

        dx_rg, dz_rg, dsq_rg = self.regrasp_ctrl.step(
            dt=0.02,
            carrying=True,
            moving=moving,
            gait_phase=float(self.locomotion.gait_phase),
            l_contact=lstate.l_contact,
            r_contact=lstate.r_contact,
            touch=touch,
            wrist_util=self._last_wrist_util,
            mode=mode,
        )

        f_min = min(touch["l_palm"], touch["r_palm"])
        f_max = max(touch["l_palm"], touch["r_palm"])
        touch_floor = 9.0 if mode == CarryContactMode.CHEST_BRACE_CRADLE else 12.0
        if f_min < touch_floor:
            self._gimbal_squeeze_offset = min(0.012, self._gimbal_squeeze_offset + 0.0007)
        elif f_max > 56.0:
            self._gimbal_squeeze_offset = max(-0.002, self._gimbal_squeeze_offset - 0.0003)
        squeeze_eff = self._gimbal_base_squeeze + self._gimbal_squeeze_offset + dsq_rg

        box_rel_eff = self._gimbal_box_rel.copy()
        if plan is not None and mode == CarryContactMode.CHEST_BRACE_CRADLE:
            box_rel_eff[0] = plan.carry_x_rel_m
        box_rel_eff[0] += dx_rg
        box_rel_eff[2] += dz_rg

        palm_z_off = plan.palm_z_offset_m if plan is not None else 0.0
        roll_rad = plan.forearm_roll_rad if plan is not None else 0.0

        base_local_7d = np.array(
            [0.0, 0.0, float(np.clip(self._gimbal_pz_filt, 0.78, 0.92)), q_rp[0], q_rp[1], q_rp[2], q_rp[3]],
            dtype=float,
        )
        ql_tgt, qr_tgt, _ = self._gimbal_ik.solve_bimanual_box(
            base_local_7d,
            box_rel_eff,
            0.0,
            self._gimbal_box_width_y,
            lateral_clearance=-squeeze_eff,
            palm_z_offset=palm_z_off,
            forearm_roll_rad=roll_rad,
            q_init_left=self.q_larm_cmd,
            q_init_right=self.q_rarm_cmd,
            max_iter=12,
        )
        alpha_arm = 0.65 if self.regrasp_ctrl.state != InWalkRegraspController.IDLE else 0.45
        self.q_larm_cmd = (1.0 - alpha_arm) * self.q_larm_cmd + alpha_arm * ql_tgt
        self.q_rarm_cmd = (1.0 - alpha_arm) * self.q_rarm_cmd + alpha_arm * qr_tgt

    def _update_ff_wrenches(self) -> None:
        """Compute J^T feed-forward clamp, chest-brace & shoulder-loaded lift torques (wrist scaled down)."""
        if (not self.carrying) or (self._grip_plan is None) or (not self._grip_plan.ff_wrench_enabled):
            self._arm_ff_l *= 0.5
            self._arm_ff_r *= 0.5
            return

        plan = self._grip_plan
        yaw = float(self.get_base_pose()[2])
        c, s = float(np.cos(yaw)), float(np.sin(yaw))
        R_yaw = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)

        # In CHEST_BRACE_CRADLE, pull inward (-X_body) onto chest rubber pad; scale palm clamping cleanly
        fx_brace = -0.35 * plan.f_brace_chest_n if plan.mode == CarryContactMode.CHEST_BRACE_CRADLE else 0.0
        f_clamp = 0.28 * plan.f_normal_palm_n
        fz_lift = 0.45 * plan.f_lift_per_hand_n

        f_l_w = R_yaw @ np.array([fx_brace, -f_clamp, fz_lift], dtype=float)
        f_r_w = R_yaw @ np.array([fx_brace, +f_clamp, fz_lift], dtype=float)

        tau_l_raw = np.zeros(7, dtype=float)
        tau_r_raw = np.zeros(7, dtype=float)
        if self.l_palm_site_id >= 0:
            mujoco.mj_jacSite(self.model, self.data, self._jacp, None, self.l_palm_site_id)
            tau_l_raw += self._jacp[:, self.larm_dof_ids].T @ f_l_w
        if self.r_palm_site_id >= 0:
            mujoco.mj_jacSite(self.model, self.data, self._jacp, None, self.r_palm_site_id)
            tau_r_raw += self._jacp[:, self.rarm_dof_ids].T @ f_r_w

        # Offload 100% of brace/lift feed-forward into ±66.7/75 Nm shoulders/elbows (0 extra torque on ±14.1 Nm wrists)
        wrist_scale = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=float)
        tau_l_raw = np.clip(tau_l_raw * wrist_scale, -24.0, 24.0)
        tau_r_raw = np.clip(tau_r_raw * wrist_scale, -24.0, 24.0)
        self._arm_ff_l = 0.65 * self._arm_ff_l + 0.35 * tau_l_raw
        self._arm_ff_r = 0.65 * self._arm_ff_r + 0.35 * tau_r_raw

    def apply_cmd_vel(
        self,
        vx_body: float,
        vy_body: float,
        wz: float,
        dt: float,
        carrying: bool = False,
        vel_est_body: Optional[np.ndarray] = None,
    ) -> None:
        """Drive Kuavo using body-frame /cmd_vel Twist (vx, vy, wz) into 50 Hz I-BFM+TTLA policy."""
        self.carrying = bool(carrying)
        self.cmd_vel_body = np.array([float(vx_body), float(vy_body), float(wz)], dtype=float)
        self.q_leg_cmd = self.locomotion.update(
            self.data, dt, float(vx_body), float(vy_body), float(wz),
            carrying=self.carrying, vel_est_body=vel_est_body,
        )
        if self._gimbal_active and self.carrying:
            self.update_carry_gimbal(dt)
        self._update_ff_wrenches()

    def settle_gait(self, dt: float, carrying: Optional[bool] = None) -> None:
        """Maintain stationary balance via I-BFM z_stand / z_carry_stand skill latent."""
        use_carry = self.carrying if carrying is None else bool(carrying)
        self.apply_cmd_vel(0.0, 0.0, 0.0, dt, carrying=use_carry)

    def _apply_pd_torques(
        self,
        qpos_ids,
        dof_ids,
        act_ids,
        q_des: np.ndarray,
        kp: np.ndarray,
        kd: np.ndarray,
        tau_ff: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        q = self.data.qpos[qpos_ids]
        qd = self.data.qvel[dof_ids]
        bias = self.data.qfrc_bias[dof_ids]
        tau = kp * (q_des - q) - kd * qd + bias
        if tau_ff is not None:
            tau = tau + tau_ff
        applied = np.zeros_like(tau)
        for idx, aid in enumerate(act_ids):
            lo, hi = self.model.actuator_ctrlrange[aid]
            val = float(np.clip(tau[idx], lo, hi))
            self.data.ctrl[aid] = val
            applied[idx] = val
        return applied

    def apply_controls(self) -> None:
        """Write I-BFM PD leg torques and gravity-compensated PD+FF arm/head torques."""
        tau_leg = self.locomotion.compute_leg_torques(self.data)
        for aid, t in zip(self.leg_act_ids, tau_leg):
            self.data.ctrl[aid] = float(t)

        q_l_des = self.q_larm_cmd.copy()
        q_r_des = self.q_rarm_cmd.copy()
        kp_eff = self.kp_arm.copy()
        kd_eff = self.kd_arm.copy()
        if self.carrying and self._grip_plan is not None and self._grip_plan.mode == CarryContactMode.CHEST_BRACE_CRADLE:
            # Compliant wrist gains prevent wrist fighting chest/forearm load path
            kp_eff[4:] = 52.0
            kd_eff[4:] = 6.0
        tau_l = self._apply_pd_torques(
            self.larm_qpos_ids, self.larm_dof_ids, self.larm_act_ids, q_l_des, kp_eff, kd_eff, tau_ff=self._arm_ff_l
        )
        tau_r = self._apply_pd_torques(
            self.rarm_qpos_ids, self.rarm_dof_ids, self.rarm_act_ids, q_r_des, kp_eff, kd_eff, tau_ff=self._arm_ff_r
        )
        peak_wrist = max(float(np.max(np.abs(tau_l[4:]))), float(np.max(np.abs(tau_r[4:]))))
        self._last_wrist_util = peak_wrist / 14.1
        self._apply_pd_torques(
            self.head_qpos_ids, self.head_dof_ids, self.head_act_ids, self.q_head_cmd, self.kp_head, self.kd_head
        )
