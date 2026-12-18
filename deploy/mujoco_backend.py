"""MuJoCo backend implementing KuavoRobotInterface with optional realistic odometry drift."""

from __future__ import annotations

from typing import Dict, Optional

import mujoco
import numpy as np

from control import WholeBodyController
from deploy.robot_interface import KuavoRobotInterface, OdometryReading, SafetyGuard, SafetyLimits


def _wrap_angle(a: float) -> float:
    return float(np.arctan2(np.sin(a), np.cos(a)))


class MujocoKuavoBackend(KuavoRobotInterface):
    """Drives Kuavo in MuJoCo via /cmd_vel, arm targets, and head gaze with simulated noisy odometry."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        controller: WholeBodyController,
        sim2real_cfg: Dict,
        seed: int = 42,
    ):
        self.model = model
        self.data = data
        self.ctrl = controller
        self.cfg = sim2real_cfg
        self.substeps = 5

        scfg = sim2real_cfg["safety"]
        self.guard = SafetyGuard(SafetyLimits(
            max_vx_mps=float(scfg["max_vx_mps"]),
            max_vy_mps=float(scfg["max_vy_mps"]),
            max_wz_rps=float(scfg["max_wz_rps"]),
            carry_max_vx_mps=float(scfg["carry_max_vx_mps"]),
            carry_max_vy_mps=float(scfg["carry_max_vy_mps"]),
            carry_max_wz_rps=float(scfg["carry_max_wz_rps"]),
            max_arm_joint_rate_rps=float(scfg["max_arm_joint_rate_rps"]),
            watchdog_timeout_s=float(scfg["watchdog_timeout_s"]),
            geofence_xy=tuple(float(x) for x in scfg["geofence_xy"]),
        ))

        dcfg = sim2real_cfg["sim_odom_drift"]
        self.inject_drift = bool(dcfg.get("enabled", True))
        self.scale_err = float(dcfg.get("linear_scale_error", 0.06))
        self.gyro_bias_rps = float(np.deg2rad(float(dcfg.get("yaw_gyro_bias_deg_s", 1.8))))
        self.vel_noise_std = np.array(dcfg.get("vel_noise_std", [0.015, 0.015, 0.025]), dtype=float)
        self.rng = np.random.default_rng(seed)

        self.odom_pose = np.zeros(3, dtype=float)
        self.last_vel_body = np.zeros(3, dtype=float)
        self.prev_cmd_vel = np.zeros(3, dtype=float)
        self.last_est_pose: Optional[np.ndarray] = None

    def connect(self) -> None:
        pass

    def disconnect(self) -> None:
        pass

    def reset(self, init_pose: np.ndarray, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)
        self.ctrl.reset_robot_state(init_pose)
        self.odom_pose = np.asarray(init_pose, dtype=float).copy()
        self.last_vel_body[:] = 0.0
        self.prev_cmd_vel[:] = 0.0
        self.last_est_pose = self.odom_pose.copy()
        self.guard.last_arm_l = None
        self.guard.last_arm_r = None

    def get_true_pose(self) -> np.ndarray:
        """Ground-truth pose (for evaluation ONLY — never fed to controller!)."""
        return self.ctrl.get_base_pose()

    def get_odometry(self) -> OdometryReading:
        return OdometryReading(
            timestamp_s=float(self.data.time),
            pose_xy_yaw=self.odom_pose.copy(),
            vel_body=self.last_vel_body.copy(),
        )

    def _update_noisy_odometry(self, vx_true: float, vy_true: float, wz_true: float, dt: float) -> None:
        if self.inject_drift:
            moving = (abs(vx_true) + abs(vy_true) + abs(wz_true)) > 0.01
            noise = self.rng.normal(0.0, self.vel_noise_std) if moving else np.zeros(3, dtype=float)
            bias = self.gyro_bias_rps if moving else 0.0
            vx_meas = vx_true * (1.0 + self.scale_err) + float(noise[0])
            vy_meas = vy_true * (1.0 + self.scale_err) + float(noise[1])
            wz_meas = wz_true + bias + float(noise[2])
        else:
            vx_meas, vy_meas, wz_meas = vx_true, vy_true, wz_true

        self.last_vel_body = np.array([vx_meas, vy_meas, wz_meas], dtype=float)
        yaw = float(self.odom_pose[2])
        c, s = float(np.cos(yaw)), float(np.sin(yaw))
        self.odom_pose[0] += (c * vx_meas - s * vy_meas) * dt
        self.odom_pose[1] += (s * vx_meas + c * vy_meas) * dt
        self.odom_pose[2] = _wrap_angle(yaw + wz_meas * dt)

    def send_cmd_vel(
        self,
        vx: float,
        vy: float,
        wz: float,
        dt: float,
        carrying: bool = False,
        vel_est_body: Optional[np.ndarray] = None,
    ) -> None:
        cvx, cvy, cwz = self.guard.filter_cmd_vel(vx, vy, wz, est_pose=self.last_est_pose, carrying=carrying)
        self.prev_cmd_vel = np.array([cvx, cvy, cwz], dtype=float)
        self.ctrl.apply_cmd_vel(
            cvx,
            cvy,
            cwz,
            dt,
            carrying=carrying,
            vel_est_body=self.last_vel_body if vel_est_body is None else vel_est_body,
        )
        vel_true = self.ctrl.get_base_velocity_body()
        self._update_noisy_odometry(vel_true[0], vel_true[1], vel_true[2], dt)

    def send_arm_targets(self, q_left_rad: np.ndarray, q_right_rad: np.ndarray, dt: float) -> None:
        ql, qr = self.guard.filter_arm_targets(q_left_rad, q_right_rad, dt)
        self.ctrl.set_arm_targets(ql, qr)

    def send_head_angles(self, yaw_rad: float, pitch_rad: float) -> None:
        self.ctrl.set_head_angles(yaw_rad, pitch_rad)

    def step_physics(self) -> None:
        for _ in range(self.substeps):
            self.ctrl.apply_controls()
            mujoco.mj_step(self.model, self.data)

    def emergency_stop(self) -> None:
        self.ctrl.settle_gait(0.01)
        self.last_vel_body[:] = 0.0
