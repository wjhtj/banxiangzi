"""Closed-loop SE(2) velocity controller (/cmd_vel) driven by EKF pose estimates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


def wrap_angle(angle: float) -> float:
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


@dataclass
class SE2ControlGains:
    kp_x: float = 1.35
    kp_y: float = 1.45
    kp_yaw: float = 1.90
    max_vx: float = 0.45
    max_vy: float = 0.22
    max_wz: float = 0.75
    carry_max_vx: float = 0.30
    carry_max_vy: float = 0.14
    carry_max_wz: float = 0.48
    max_ax: float = 0.65
    max_ay: float = 0.42
    max_aw: float = 1.05
    carry_max_ax: float = 0.32
    carry_max_ay: float = 0.22
    carry_max_aw: float = 0.40


class SE2VelocityController:
    """Hardware-agnostic closed-loop SE(2) pose controller outputting body-frame (vx, vy, wz)."""

    def __init__(self, gains: SE2ControlGains | None = None):
        self.g = gains or SE2ControlGains()
        self.prev_cmd = np.zeros(3, dtype=float)
        self._in_near_zone = False

    def reset(self) -> None:
        self.prev_cmd[:] = 0.0
        self._in_near_zone = False

    def compute_cmd_vel(
        self,
        pose_est: np.ndarray,
        pose_target: np.ndarray,
        dt: float,
        carrying: bool = False,
        pos_tol: float = 0.014,
        yaw_tol: float = 0.022,
    ) -> Tuple[float, float, float, bool]:
        """Compute acceleration- & speed-limited body-frame Twist (vx, vy, wz).

        Returns:
            (vx_body, vy_body, wz, reached)
        """
        dx_w = float(pose_target[0]) - float(pose_est[0])
        dy_w = float(pose_target[1]) - float(pose_est[1])
        yaw_est = float(pose_est[2])
        e_yaw = wrap_angle(float(pose_target[2]) - yaw_est)
        if abs(abs(e_yaw) - np.pi) < 0.05:
            e_yaw = abs(e_yaw)

        # Rotate world position error into robot body frame
        c, s = float(np.cos(yaw_est)), float(np.sin(yaw_est))
        e_x = c * dx_w + s * dy_w
        e_y = -s * dx_w + c * dy_w

        dist = float(np.hypot(e_x, e_y))
        reached = (dist <= pos_tol) and (abs(e_yaw) <= yaw_tol)
        if reached:
            raw_cmd = np.zeros(3, dtype=float)
        else:
            vx_lim = self.g.carry_max_vx if carrying else self.g.max_vx
            vy_lim = self.g.carry_max_vy if carrying else self.g.max_vy
            wz_lim = self.g.carry_max_wz if carrying else self.g.max_wz

            # Short pure-backward retreat (never latch on intermediate pass-through waypoints where yaw_tol > 1.5)
            is_intermediate = (yaw_tol > 1.5)
            is_short_retreat = (not is_intermediate) and (dist < 0.55) and (e_x < -0.04) and (abs(e_y) < 0.28) and (abs(e_yaw) < 0.55)
            if is_intermediate:
                self._in_near_zone = False
            elif is_short_retreat or dist <= 0.26 or (dist <= 0.45 and abs(e_yaw) < 0.52):
                self._in_near_zone = True
            elif dist > 0.62:
                self._in_near_zone = False

            wz_cap = 0.25 if carrying else 0.34
            wz_min = 0.18 if carrying else 0.20

            if is_short_retreat:
                vx_des = (-0.22 if carrying else -0.20) if abs(e_x) > 0.045 else 0.0
                vy_des = 0.0
                wz_des = float(np.clip(0.55 * e_yaw, -0.22, 0.22)) if abs(e_yaw) > 0.05 else 0.0
            elif not self._in_near_zone:
                # Far cruise: smooth cosine^2 speed attenuation without abrupt cliff brake
                bearing = float(np.arctan2(dy_w, dx_w))
                e_heading = wrap_angle(bearing - yaw_est)
                if abs(abs(e_heading) - np.pi) < 0.05:
                    e_heading = abs(e_heading)
                turn_thresh = 0.50 if dist > 0.45 else 0.68
                if abs(e_heading) > turn_thresh:
                    vx_des = 0.0
                    vy_des = 0.0
                    wz_des = float(np.sign(e_heading) * max(wz_min, min(wz_cap, 0.68 * abs(e_heading))))
                else:
                    v_cruise = min(vx_lim, max(0.20, 0.85 * dist))
                    if dist < 0.48:
                        v_cruise = min(v_cruise, 0.23)
                    vx_des = float(v_cruise * max(0.30, float(np.cos(e_heading)) ** 2))
                    vy_des = 0.0
                    wz_des = float(np.clip(1.00 * e_heading, -wz_cap, wz_cap))
            else:
                # Latched near destination: keep velocity above I-BFM deadband while hunting-free inside pos_tol
                if abs(e_yaw) > max(0.16, yaw_tol):
                    vx_des = 0.0
                    vy_des = 0.0
                    wz_des = float(np.sign(e_yaw) * max(wz_min, min(wz_cap, 0.60 * abs(e_yaw))))
                else:
                    if abs(e_x) > pos_tol * 0.78:
                        vx_des = float(np.sign(e_x) * max(0.16, min(0.22, 1.35 * abs(e_x))))
                        vy_des = 0.0
                    elif abs(e_y) > pos_tol * 0.78:
                        vx_des = 0.0
                        vy_des = float(np.sign(e_y) * 0.13)
                    else:
                        vx_des = 0.0
                        vy_des = 0.0
                    wz_des = (
                        float(np.sign(e_yaw) * max(wz_min, min(wz_cap, 0.60 * abs(e_yaw))))
                        if abs(e_yaw) > yaw_tol * 0.80
                        else 0.0
                    )

            raw_cmd = np.array([vx_des, vy_des, wz_des], dtype=float)

        # Acceleration limiting
        if dt > 0.0:
            ax_lim = self.g.carry_max_ax if carrying else self.g.max_ax
            ay_lim = self.g.carry_max_ay if carrying else self.g.max_ay
            aw_lim = self.g.carry_max_aw if carrying else self.g.max_aw
            max_delta = np.array([ax_lim * dt, ay_lim * dt, aw_lim * dt], dtype=float)
            delta = np.clip(raw_cmd - self.prev_cmd, -max_delta, max_delta)
            cmd = self.prev_cmd + delta
        else:
            cmd = raw_cmd

        self.prev_cmd = cmd.copy()
        return float(cmd[0]), float(cmd[1]), float(cmd[2]), reached
