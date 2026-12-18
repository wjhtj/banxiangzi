"""Direction 5: Gait-Phase-Synchronized Ego-Exo Object-Centric Visual Servoing.

Combines:
1. GaitPhaseOpticalGate: identifies double-support, low-angular-rate optical windows
   during bipedal walking to weight EKF visual measurements cleanly and gate close-range
   RGB-D perception / visual place verification.
2. ObjectCentricVisualServo: evaluates dual-arm IK manipulability directly in robot
   body frame relative to visually detected targets (blue tote box or green CHECK_POSITION
   pad), eliminating brittle global waypoint deadbands.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np


def _wrap_angle(a: float) -> float:
    return float(np.arctan2(np.sin(a), np.cos(a)))


@dataclass
class OpticalGateStatus:
    in_window: bool
    quality_weight: float
    l_contact: bool
    r_contact: bool
    upright_deg: float
    omega_rp_rps: float


class GaitPhaseOpticalGate:
    """Locks precision RGB-D sampling & EKF weighting to calm double-support optical windows."""

    def __init__(
        self,
        max_rp_rate: float = 0.42,
        max_upright_deg: float = 9.5,
        swing_weight: float = 0.25,
    ) -> None:
        self.max_rp_rate = float(max_rp_rate)
        self.max_upright_deg = float(max_upright_deg)
        self.swing_weight = float(swing_weight)

    def evaluate(
        self,
        l_contact: bool,
        r_contact: bool,
        upright_deg: float,
        ang_vel_body: np.ndarray,
    ) -> OpticalGateStatus:
        omega_rp = float(np.hypot(float(ang_vel_body[0]), float(ang_vel_body[1])))
        dsp = bool(l_contact and r_contact)
        calm = (omega_rp <= self.max_rp_rate) and (upright_deg <= self.max_upright_deg)
        in_win = bool(dsp and calm)
        if in_win:
            w = 1.0
        elif dsp:
            w = 0.55
        else:
            w = self.swing_weight
        return OpticalGateStatus(
            in_window=in_win,
            quality_weight=w,
            l_contact=l_contact,
            r_contact=r_contact,
            upright_deg=float(upright_deg),
            omega_rp_rps=omega_rp,
        )


def wait_for_optical_window(
    ctrl,
    step_once_fn: Callable[[], None],
    dt: float,
    carrying: bool = False,
    max_wait_s: float = 0.65,
    gate: Optional[GaitPhaseOpticalGate] = None,
) -> OpticalGateStatus:
    """Pause briefly until Kuavo enters a calm double-support optical window before RGB-D capture."""
    g = gate or GaitPhaseOpticalGate()
    n = max(1, int(round(max_wait_s / max(dt, 1e-3))))
    status = OpticalGateStatus(False, 0.25, False, False, 0.0, 0.0)
    for _ in range(n):
        ctrl.settle_gait(dt, carrying=carrying)
        step_once_fn()
        st = ctrl.get_locomotion_state()
        q = ctrl.get_base_pose_7d()[3:7]
        dof_adr = ctrl.root_dof_adr
        omega_b = ctrl.data.qvel[dof_adr + 3 : dof_adr + 6]
        status = g.evaluate(st.l_contact, st.r_contact, st.upright_deg, omega_b)
        if status.in_window:
            break
        _ = q
    return status


class ObjectCentricVisualServo:
    """Workspace-envelope relative visual servo for rack tote pickup & workbench placement."""

    @staticmethod
    def body_frame_error(
        robot_pose: np.ndarray,
        obj_center_world: np.ndarray,
        obj_yaw: float,
    ) -> Tuple[float, float, float]:
        """Return (x_rel, y_rel, yaw_rel) of target object in robot body frame."""
        dx = float(obj_center_world[0]) - float(robot_pose[0])
        dy = float(obj_center_world[1]) - float(robot_pose[1])
        yaw_r = float(robot_pose[2])
        c, s = float(np.cos(yaw_r)), float(np.sin(yaw_r))
        x_rel = c * dx + s * dy
        y_rel = -s * dx + c * dy
        yaw_rel = _wrap_angle(float(obj_yaw) - yaw_r)
        return x_rel, y_rel, yaw_rel

    @classmethod
    def is_in_rack_ik_envelope(
        cls,
        robot_pose: np.ndarray,
        box_pos_vis: np.ndarray,
        box_yaw_vis: float,
    ) -> Tuple[bool, Tuple[float, float, float]]:
        """Check whether visually detected tote sits cleanly inside Kuavo's 7-DOF bimanual grasp envelope."""
        x_rel, y_rel, yaw_rel = cls.body_frame_error(robot_pose, box_pos_vis, box_yaw_vis)
        ok = (0.34 <= x_rel <= 0.50) and (abs(y_rel) <= 0.11) and (abs(yaw_rel) <= 0.16)
        return ok, (x_rel, y_rel, yaw_rel)

    @classmethod
    def is_in_workbench_ik_envelope(
        cls,
        robot_pose: np.ndarray,
        zone_pos_vis: np.ndarray,
        zone_yaw_vis: float,
    ) -> Tuple[bool, Tuple[float, float, float]]:
        """Check whether visually detected green CHECK_POSITION pad lies inside dual-arm place envelope."""
        x_rel, y_rel, yaw_rel = cls.body_frame_error(robot_pose, zone_pos_vis, zone_yaw_vis)
        ok = (0.33 <= x_rel <= 0.52) and (abs(y_rel) <= 0.13) and (abs(yaw_rel) <= 0.17)
        return ok, (x_rel, y_rel, yaw_rel)

    @staticmethod
    def desired_stand_pose_for_object(
        obj_center_world: np.ndarray,
        obj_yaw: float,
        standoff: float = 0.42,
    ) -> np.ndarray:
        """Convert live visually detected object pose into instantaneous SE(2) servo target."""
        approach = np.array([np.cos(obj_yaw), np.sin(obj_yaw)], dtype=float)
        xy = np.asarray(obj_center_world[:2], dtype=float) - float(standoff) * approach
        return np.array([float(xy[0]), float(xy[1]), float(obj_yaw)], dtype=float)
