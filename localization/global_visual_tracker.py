"""Pure RGB-D visual localization of Kuavo from the global overhead workcell camera.

Detects the two shoulder beacons (left=magenta, right=orange-red) in `global_camera`
without reading any simulator ground truth, back-projects them using metric depth &
extrinsics, and outputs Kuavo's SE(2) world pose [x, y, yaw].
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import mujoco
import numpy as np


@dataclass
class RobotVisualPose:
    success: bool
    pose: np.ndarray = field(default_factory=lambda: np.zeros(3))  # [x, y, yaw]
    left_beacon_w: np.ndarray = field(default_factory=lambda: np.zeros(3))
    right_beacon_w: np.ndarray = field(default_factory=lambda: np.zeros(3))
    beacon_sep_m: float = 0.0
    reason: str = "ok"


class GlobalCameraRobotTracker:
    """Visual tracker estimating Kuavo's world SE(2) pose from an overhead RGB-D camera."""

    def __init__(self, model: mujoco.MjModel, camera_name: str = "global_camera", width: int = 640, height: int = 480):
        self.model = model
        self.camera_name = camera_name
        self.width = width
        self.height = height
        self.cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        self.renderer = mujoco.Renderer(model, height=height, width=width)

    def close(self) -> None:
        self.renderer.close()

    def _get_intrinsics(self):
        fovy_deg = float(self.model.cam_fovy[self.cam_id])
        fy = (self.height * 0.5) / np.tan(np.deg2rad(fovy_deg) * 0.5)
        fx = fy
        cx = (self.width - 1) * 0.5
        cy = (self.height - 1) * 0.5
        return fx, fy, cx, cy

    def _mask_centroid_world(self, mask: np.ndarray, depth: np.ndarray, data: mujoco.MjData) -> Optional[np.ndarray]:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if num_labels <= 1:
            return None
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if int(stats[largest, cv2.CC_STAT_AREA]) < 6:
            return None

        vs, us = np.nonzero(labels == largest)
        ds = depth[vs, us].astype(float)
        valid = np.isfinite(ds) & (ds > 0.5) & (ds < 6.0)
        if np.count_nonzero(valid) < 4:
            return None

        us, vs, ds = us[valid].astype(float), vs[valid].astype(float), ds[valid]
        fx, fy, cx, cy = self._get_intrinsics()
        x_cam = (us - cx) * ds / fx
        y_cam = -(vs - cy) * ds / fy
        z_cam = -ds
        pts_cam = np.stack([x_cam, y_cam, z_cam], axis=1)

        cam_pos = data.cam_xpos[self.cam_id]
        cam_rot = data.cam_xmat[self.cam_id].reshape(3, 3)
        pts_w = pts_cam @ cam_rot.T + cam_pos

        # Keep beacon height band around Kuavo shoulder height (~1.30 - 1.55 m)
        pts_w = pts_w[(pts_w[:, 2] >= 1.20) & (pts_w[:, 2] <= 1.65)]
        if len(pts_w) < 3:
            return None
        return np.median(pts_w, axis=0)

    def estimate_robot_pose(self, data: mujoco.MjData) -> RobotVisualPose:
        if self.cam_id < 0:
            return RobotVisualPose(False, reason=f"Camera '{self.camera_name}' not found")

        self.renderer.disable_depth_rendering()
        self.renderer.update_scene(data, camera=self.camera_name)
        rgb = self.renderer.render().copy()

        self.renderer.enable_depth_rendering()
        self.renderer.update_scene(data, camera=self.camera_name)
        depth = self.renderer.render().copy()
        self.renderer.disable_depth_rendering()

        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

        # Left shoulder beacon: vivid magenta (H in [138, 172])
        mask_left = cv2.inRange(hsv, np.array([138, 80, 70]), np.array([172, 255, 255]))
        # Right shoulder beacon: vivid orange-red (H in [0, 14] or [174, 179])
        m_r1 = cv2.inRange(hsv, np.array([0, 110, 80]), np.array([14, 255, 255]))
        m_r2 = cv2.inRange(hsv, np.array([174, 110, 80]), np.array([179, 255, 255]))
        mask_right = cv2.bitwise_or(m_r1, m_r2)

        p_left = self._mask_centroid_world(mask_left, depth, data)
        p_right = self._mask_centroid_world(mask_right, depth, data)
        if p_left is None or p_right is None:
            return RobotVisualPose(
                False,
                reason=f"Shoulder beacons missing (L={p_left is not None}, R={p_right is not None})",
            )

        sep = float(np.linalg.norm(p_left[:2] - p_right[:2]))
        if not (0.25 <= sep <= 0.50):
            return RobotVisualPose(False, beacon_sep_m=sep, reason=f"Unexpected beacon separation {sep:.3f}m")

        center_xy = 0.5 * (p_left[:2] + p_right[:2])
        # Vector from right shoulder (-Y_base) to left shoulder (+Y_base)
        y_axis_xy = p_left[:2] - p_right[:2]
        # +X_base (forward heading) is 90 deg CW from +Y_base: [y, -x]
        yaw = float(np.arctan2(-y_axis_xy[0], y_axis_xy[1]))

        return RobotVisualPose(
            success=True,
            pose=np.array([center_xy[0], center_xy[1], yaw], dtype=float),
            left_beacon_w=p_left,
            right_beacon_w=p_right,
            beacon_sep_m=sep,
            reason="ok",
        )
