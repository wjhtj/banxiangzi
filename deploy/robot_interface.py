"""Hardware Abstraction Layer (HAL) & SafetyGuard for MuJoCo <-> Real Kuavo 4 Pro."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np


@dataclass
class OdometryReading:
    timestamp_s: float
    pose_xy_yaw: np.ndarray     # Integrated raw odometry pose [x, y, yaw] (subject to drift)
    vel_body: np.ndarray        # Body-frame velocities [vx, vy, wz]


@dataclass
class SafetyLimits:
    max_vx_mps: float = 0.45
    max_vy_mps: float = 0.22
    max_wz_rps: float = 0.75
    carry_max_vx_mps: float = 0.30
    carry_max_vy_mps: float = 0.14
    carry_max_wz_rps: float = 0.48
    max_arm_joint_rate_rps: float = 0.85
    watchdog_timeout_s: float = 0.35
    geofence_xy: Tuple[float, float, float, float] = (-0.70, 1.35, -1.55, 0.70)


class SafetyGuard:
    """Enforces velocity bounds, geofence braking, arm slew-rate limiting, and watchdog timeout."""

    def __init__(self, limits: Optional[SafetyLimits] = None):
        self.lim = limits or SafetyLimits()
        self.last_cmd_wall_t = time.monotonic()
        self.last_arm_l: Optional[np.ndarray] = None
        self.last_arm_r: Optional[np.ndarray] = None
        self.clamp_events = 0

    def filter_cmd_vel(
        self,
        vx: float,
        vy: float,
        wz: float,
        est_pose: Optional[np.ndarray] = None,
        carrying: bool = False,
    ) -> Tuple[float, float, float]:
        self.last_cmd_wall_t = time.monotonic()
        mx = self.lim.carry_max_vx_mps if carrying else self.lim.max_vx_mps
        my = self.lim.carry_max_vy_mps if carrying else self.lim.max_vy_mps
        mw = self.lim.carry_max_wz_rps if carrying else self.lim.max_wz_rps

        cvx = float(np.clip(vx, -mx, mx))
        cvy = float(np.clip(vy, -my, my))
        cwz = float(np.clip(wz, -mw, mw))
        if (cvx, cvy, cwz) != (float(vx), float(vy), float(wz)):
            self.clamp_events += 1

        # Geofence check: halt outward linear motion if robot crosses safety box
        if est_pose is not None:
            x, y, yaw = float(est_pose[0]), float(est_pose[1]), float(est_pose[2])
            xmin, xmax, ymin, ymax = self.lim.geofence_xy
            c, s = float(np.cos(yaw)), float(np.sin(yaw))
            vx_w = c * cvx - s * cvy
            vy_w = s * cvx + c * cvy
            if (x < xmin and vx_w < 0) or (x > xmax and vx_w > 0):
                vx_w = 0.0
                self.clamp_events += 1
            if (y < ymin and vy_w < 0) or (y > ymax and vy_w > 0):
                vy_w = 0.0
                self.clamp_events += 1
            cvx = c * vx_w + s * vy_w
            cvy = -s * vx_w + c * vy_w

        return cvx, cvy, cwz

    def filter_arm_targets(
        self,
        q_left: np.ndarray,
        q_right: np.ndarray,
        dt: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        ql = np.asarray(q_left, dtype=float).copy()
        qr = np.asarray(q_right, dtype=float).copy()
        if dt > 0.0 and self.last_arm_l is not None and self.last_arm_r is not None:
            max_step = self.lim.max_arm_joint_rate_rps * dt
            ql = self.last_arm_l + np.clip(ql - self.last_arm_l, -max_step, max_step)
            qr = self.last_arm_r + np.clip(qr - self.last_arm_r, -max_step, max_step)
        self.last_arm_l = ql.copy()
        self.last_arm_r = qr.copy()
        return ql, qr

    def is_watchdog_expired(self) -> bool:
        return (time.monotonic() - self.last_cmd_wall_t) > self.lim.watchdog_timeout_s


class KuavoRobotInterface(ABC):
    """Unified robot HAL shared by MuJoCo simulation and real Kuavo 4 Pro deployment."""

    @abstractmethod
    def connect(self) -> None:
        ...

    @abstractmethod
    def disconnect(self) -> None:
        ...

    @abstractmethod
    def get_odometry(self) -> OdometryReading:
        ...

    @abstractmethod
    def send_cmd_vel(self, vx: float, vy: float, wz: float, dt: float, carrying: bool = False) -> None:
        ...

    @abstractmethod
    def send_arm_targets(self, q_left_rad: np.ndarray, q_right_rad: np.ndarray, dt: float) -> None:
        ...

    @abstractmethod
    def send_head_angles(self, yaw_rad: float, pitch_rad: float) -> None:
        ...

    @abstractmethod
    def emergency_stop(self) -> None:
        ...
