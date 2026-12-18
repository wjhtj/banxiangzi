"""Stance and corridor waypoint planner for Kuavo humanoid tote carrying."""

from __future__ import annotations

from typing import Dict, List

import numpy as np


class StancePlanner:
    """Computes collision-free humanoid base stances for rack pickup, carrying corridor,
    workbench placement, and return-to-home."""

    def __init__(self, config: Dict):
        self.cfg = config
        self.pcfg = config["planning"]
        self.rcfg = config["rack"]
        self.wcfg = config["workbench"]

    def plan_rack_stance(self, box_center_world: np.ndarray, box_yaw: float) -> np.ndarray:
        """Plan Kuavo base pose [x, y, yaw] in front of the rack facing the tote box.

        Ensures:
        - Robot faces directly along box approach axis (+X_box) so both hands are symmetric
          relative to the box sides.
        - Robot base stays safely outside the rack front clearance boundary (x <= rack_max_stand_x).
        """
        standoff = float(self.pcfg["rack_standoff_dist"])
        approach_dir = np.array([np.cos(box_yaw), np.sin(box_yaw)], dtype=float)
        stand_xy = np.asarray(box_center_world[:2], dtype=float) - standoff * approach_dir

        # Safety clamp against rack front posts & deck
        max_x = float(self.pcfg["rack_max_stand_x"])
        min_x = float(self.pcfg["rack_min_stand_x"])
        if stand_xy[0] > max_x:
            # Shift backward along approach_dir until x <= max_x
            if approach_dir[0] > 0.2:
                extra = (stand_xy[0] - max_x) / approach_dir[0]
                stand_xy = stand_xy - extra * approach_dir
            stand_xy[0] = min(stand_xy[0], max_x)
        stand_xy[0] = max(stand_xy[0], min_x)

        # Keep lateral stance within safe corridor width
        stand_xy[1] = float(np.clip(stand_xy[1], -0.42, 0.42))
        return np.array([stand_xy[0], stand_xy[1], float(box_yaw)], dtype=float)

    def plan_rack_retreat_pose(self, rack_stance: np.ndarray) -> np.ndarray:
        """Step straight back from rack to clear rack posts before turning."""
        retreat = float(self.pcfg["retreat_dist"])
        yaw = float(rack_stance[2])
        back_xy = rack_stance[:2] - retreat * np.array([np.cos(yaw), np.sin(yaw)], dtype=float)
        back_xy[0] = min(back_xy[0], 0.85)
        return np.array([back_xy[0], back_xy[1], yaw], dtype=float)

    def plan_corridor_to_workbench(self, current_pose: np.ndarray) -> List[np.ndarray]:
        """Collision-free corridor waypoints from rack retreat pose to workbench stance."""
        wb_pose = np.array(self.pcfg["workbench_stand_pose"], dtype=float)
        wb_yaw = float(wb_pose[2])

        # Waypoint 1: align in open workcell center in front of workbench before final approach
        pre_wb = np.array([wb_pose[0], wb_pose[1] + 0.35, wb_yaw], dtype=float)

        return [pre_wb, wb_pose]

    def plan_workbench_retreat_pose(self, wb_stance: np.ndarray) -> np.ndarray:
        """Step well clear of workbench front edge before turning home."""
        retreat = 0.36
        yaw = float(wb_stance[2])
        back_xy = wb_stance[:2] - retreat * np.array([np.cos(yaw), np.sin(yaw)], dtype=float)
        return np.array([back_xy[0], back_xy[1], yaw], dtype=float)

    def plan_return_home(self, current_pose: np.ndarray) -> List[np.ndarray]:
        """Direct return path from workbench retreat back to HOME_POINT (0, 0, 0)."""
        home = np.array(self.cfg["robot"]["home_pose"], dtype=float)
        return [home]
