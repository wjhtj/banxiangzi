"""Mass-Conditioned Pre-Computed Grip Force Planner, Whole-Body Exploitative
Multi-Contact Allocator (Chest Brace + Forearm Cradle), and Gait-Phase-Synchronized
In-Walk Regrasping Controller for Kuavo 4 Pro.

Overcomes Kuavo's official ±14.1 Nm wrist limit without modifying hardware actuators:
  - Light loads (<= 1.5 kg, wrist util <= 55%): SUSPENDED_FAST (x_rel=0.38 m)
  - Heavy loads (> 1.5 kg or forced brace): CHEST_BRACE_CRADLE (x_rel=0.275 m,
    box braces against compliant chest rubber pad + forearms cradle lower corners,
    sharing weight onto 75 Nm elbow/shoulder joints & chest friction).
  - In-Walk Regrasping: uses pure onboard palm/chest touch + wrist torque utilization
    to execute a 0.36 s gait-phase-locked micro-pop & re-seat without stopping walking.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional, Tuple

import numpy as np


class CarryContactMode(str, Enum):
    SUSPENDED_FAST = "SUSPENDED_FAST"
    CHEST_BRACE_CRADLE = "CHEST_BRACE_CRADLE"


@dataclass
class GripForcePlan:
    mass_kg: float
    mode: CarryContactMode
    f_normal_palm_n: float
    f_brace_chest_n: float
    f_lift_per_hand_n: float
    pred_wrist_torque_nm: float
    wrist_limit_ratio: float
    squeeze_pen_m: float
    carry_x_rel_m: float
    palm_z_offset_m: float
    forearm_roll_rad: float
    ff_wrench_enabled: bool = True


class ForceAndContactPlanner:
    """Computes optimal grip forces and multi-contact mode before grasp/lift."""

    @staticmethod
    def compute_plan(
        mass_kg: float,
        box_size_xyz: np.ndarray | Tuple[float, float, float] = (0.24, 0.32, 0.16),
        force_mode: Optional[CarryContactMode] = None,
        mu_palm: float = 1.6,
        mu_chest: float = 1.8,
        wrist_limit_nm: float = 14.1,
    ) -> GripForcePlan:
        m = max(0.2, float(mass_kg))
        _ = box_size_xyz
        g = 9.81
        a_z_dyn = 2.5
        safety_factor = 1.60

        f_vert_req = m * (g + a_z_dyn)
        f_n_req = (safety_factor * f_vert_req) / max(2.0 * float(mu_palm), 0.5)
        pred_wrist = 0.5 * f_vert_req * 0.145 + f_n_req * 0.015
        wrist_ratio = pred_wrist / max(float(wrist_limit_nm), 1.0)

        if force_mode is not None:
            mode = CarryContactMode(force_mode)
        elif (m <= 1.50) and (pred_wrist <= 0.55 * float(wrist_limit_nm)):
            mode = CarryContactMode.SUSPENDED_FAST
        else:
            mode = CarryContactMode.CHEST_BRACE_CRADLE

        if mode == CarryContactMode.SUSPENDED_FAST:
            f_n_palm = float(np.clip(f_n_req, 16.0, 42.0))
            f_brace = 0.0
            f_lift = float(0.50 * m * g)
            squeeze = float(np.clip(0.030 + 0.00025 * f_n_palm, 0.030, 0.038))
            carry_x = 0.385
            palm_z_off = 0.0
            roll_rad = 0.0
        else:
            # Whole-body multi-contact: chest normal friction supports up to ~60% weight & removes pitch lever arm
            f_brace = float(np.clip(1.15 * m * g, 18.0, 52.0))
            chest_shear_cap = 0.55 * float(mu_chest) * f_brace / 1.8
            rem_vert = max(0.35 * f_vert_req, f_vert_req - chest_shear_cap)
            f_n_palm = float(np.clip((1.35 * rem_vert) / max(2.0 * float(mu_palm), 0.5), 18.0, 48.0))
            f_lift = float(np.clip(0.42 * m * g, 5.0, 20.0))
            squeeze = float(np.clip(0.025 + 0.00022 * f_n_palm, 0.025, 0.033))
            carry_x = 0.275
            palm_z_off = -0.008
            roll_rad = 0.0

        return GripForcePlan(
            mass_kg=m,
            mode=mode,
            f_normal_palm_n=f_n_palm,
            f_brace_chest_n=f_brace,
            f_lift_per_hand_n=f_lift,
            pred_wrist_torque_nm=float(pred_wrist),
            wrist_limit_ratio=float(wrist_ratio),
            squeeze_pen_m=squeeze,
            carry_x_rel_m=carry_x,
            palm_z_offset_m=palm_z_off,
            forearm_roll_rad=roll_rad,
            ff_wrench_enabled=True,
        )

    @staticmethod
    def estimate_mass_from_lift(
        tau_arm_loaded: np.ndarray,
        tau_arm_empty: np.ndarray,
        lever_arm_m: float = 0.36,
    ) -> float:
        """Estimate lifted tote mass from onboard shoulder+elbow pitch torque delta (zero GT)."""
        # Shoulder pitch (idx 0, 7) and elbow pitch (idx 3, 10) resist vertical gravity load
        d_tau = abs(float(tau_arm_loaded[0] - tau_arm_empty[0])) + abs(float(tau_arm_loaded[7] - tau_arm_empty[7]))
        d_elb = abs(float(tau_arm_loaded[3] - tau_arm_empty[3])) + abs(float(tau_arm_loaded[10] - tau_arm_empty[10]))
        f_total = (0.7 * d_tau + 0.3 * d_elb) / max(float(lever_arm_m), 0.15)
        return float(np.clip(f_total / 9.81, 0.4, 6.0))


class InWalkRegraspController:
    """Gait-phase-synchronized dynamic in-walk re-seating without stopping locomotion."""

    IDLE = "IDLE"
    ARMED = "ARMED_WAIT_PHASE"
    MICRO_POP = "MICRO_POP"
    DYNAMIC_SHIFT = "DYNAMIC_SHIFT"
    RECLAMP = "RECLAMP_LOCK"

    def __init__(self, enabled: bool = True, cooldown_s: float = 1.8) -> None:
        self.enabled = bool(enabled)
        self.cooldown_s = float(cooldown_s)
        self.reset()

    def reset(self) -> None:
        self.state = self.IDLE
        self.phase_timer = 0.0
        self.cooldown_left = 0.0
        self.anomaly_timer = 0.0
        self.regrasp_count = 0
        self.last_trigger_reason = ""

    def step(
        self,
        dt: float,
        carrying: bool,
        moving: bool,
        gait_phase: float,
        l_contact: bool,
        r_contact: bool,
        touch: Dict[str, float],
        wrist_util: float,
        mode: CarryContactMode,
    ) -> Tuple[float, float, float]:
        """Advance 50 Hz in-walk regrasping FSM.

        Returns:
            (dx_offset_m, dz_offset_m, dsqueeze_offset_m) in robot body frame.
        """
        if (not self.enabled) or (not carrying) or (mode != CarryContactMode.CHEST_BRACE_CRADLE):
            self.state = self.IDLE
            self.anomaly_timer = 0.0
            return 0.0, 0.0, 0.0

        self.cooldown_left = max(0.0, self.cooldown_left - float(dt))

        # Active 3-stage inertial micro-pop & re-clamp trajectory (0.36 s total)
        if self.state == self.ARMED:
            # Synchronize launch with upward heave phase or double support transfer
            phase_up = (0.0 <= gait_phase <= 0.18) or (0.50 <= gait_phase <= 0.68)
            if phase_up or (l_contact and r_contact) or self.phase_timer > 0.35:
                self.state = self.MICRO_POP
                self.phase_timer = 0.0
                self.regrasp_count += 1
            else:
                self.phase_timer += float(dt)
            return 0.0, 0.0, 0.0

        if self.state == self.MICRO_POP:
            self.phase_timer += float(dt)
            u = min(1.0, self.phase_timer / 0.12)
            if self.phase_timer >= 0.12:
                self.state = self.DYNAMIC_SHIFT
                self.phase_timer = 0.0
            return -0.014 * u, +0.026 * u, +0.002 * u

        if self.state == self.DYNAMIC_SHIFT:
            self.phase_timer += float(dt)
            u = min(1.0, self.phase_timer / 0.12)
            if self.phase_timer >= 0.12:
                self.state = self.RECLAMP
                self.phase_timer = 0.0
            return -0.014 - 0.006 * u, +0.026 - 0.012 * u, +0.002 - 0.006 * u

        if self.state == self.RECLAMP:
            self.phase_timer += float(dt)
            u = min(1.0, self.phase_timer / 0.12)
            if self.phase_timer >= 0.12:
                self.state = self.IDLE
                self.phase_timer = 0.0
                self.cooldown_left = self.cooldown_s
                return 0.0, 0.0, +0.005
            return -0.020 * (1.0 - 0.6 * u), +0.014 * (1.0 - u), -0.004 + 0.009 * u

        # IDLE: monitor purely onboard palm/chest touch & wrist utilization for slip/overload
        if self.cooldown_left > 0.0 or not moving:
            self.anomaly_timer = 0.0
            return 0.0, 0.0, 0.0

        fl = float(touch.get("l_palm", 0.0))
        fr = float(touch.get("r_palm", 0.0))
        fc = float(touch.get("chest", 0.0))
        f_min = min(fl, fr)
        imb = abs(fl - fr) / max(fl + fr, 1e-3)

        slip_drop = (f_min < 12.0) or (imb > 0.40 and (fl + fr) > 5.0)
        wrist_sat = float(wrist_util) > 0.68
        chest_lost = (mode == CarryContactMode.CHEST_BRACE_CRADLE) and (fc < 6.5)

        if slip_drop or wrist_sat or chest_lost:
            self.anomaly_timer += float(dt)
            thresh = 0.06 if (wrist_sat or chest_lost) else 0.08
            if self.anomaly_timer >= thresh:
                self.anomaly_timer = 0.0
                self.state = self.ARMED
                self.phase_timer = 0.0
                if wrist_sat:
                    self.last_trigger_reason = f"wrist_sat({wrist_util*100:.0f}%)"
                elif chest_lost:
                    self.last_trigger_reason = f"chest_gap({fc:.1f}N)"
                else:
                    self.last_trigger_reason = f"palm_slip(L={fl:.1f},R={fr:.1f})"
        else:
            self.anomaly_timer = max(0.0, self.anomaly_timer - 0.5 * float(dt))

        return 0.0, 0.0, 0.0
