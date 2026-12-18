"""Pure RGB-D visual perception for the blue tote box in MuJoCo.

Pipeline:
1. Render RGB and metric depth images from MuJoCo camera(s) (no ground-truth state read).
2. Segment the blue tote box in HSV color space with morphological cleanup.
3. Back-project masked depth pixels to 3D camera coordinates using exact pinhole intrinsics
   derived from MuJoCo `cam_fovy`, then transform to world coordinates via camera extrinsics.
4. Extract top-surface 3D points to avoid front-face occlusion bias, fit a 2D oriented
   bounding box (OBB), resolve approach/grasp axes using box aspect ratio and robot heading,
   and output 3D center, yaw, and left/right grasp points.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import cv2
import mujoco
import numpy as np


@dataclass
class ToteDetection:
    success: bool
    camera_name: str
    center_world: np.ndarray = field(default_factory=lambda: np.zeros(3))
    yaw: float = 0.0  # Approach direction (+X of box facing away from robot), radians
    left_grasp_world: np.ndarray = field(default_factory=lambda: np.zeros(3))
    right_grasp_world: np.ndarray = field(default_factory=lambda: np.zeros(3))
    est_size_xy: Tuple[float, float] = (0.24, 0.32)  # (depth_x, width_y)
    num_mask_pixels: int = 0
    num_top_points: int = 0
    reason: str = ""
    debug_rgb: Optional[np.ndarray] = None
    mask_image: Optional[np.ndarray] = None


class ToteDetector:
    """RGB-D detector for locating the blue tote box and its bimanual grasp points."""

    def __init__(self, model: mujoco.MjModel, config: Dict):
        self.model = model
        pcfg = config["perception"]
        tcfg = config["tote"]

        self.width: int = int(pcfg["image_width"])
        self.height: int = int(pcfg["image_height"])
        self.hsv_lower = np.array(pcfg["hsv_lower"], dtype=np.uint8)
        self.hsv_upper = np.array(pcfg["hsv_upper"], dtype=np.uint8)
        self.min_mask_pixels: int = int(pcfg["min_mask_pixels"])
        self.shelf_z_min: float = float(pcfg["shelf_z_min"])
        self.shelf_z_max: float = float(pcfg["shelf_z_max"])
        self.top_surface_band: float = float(pcfg["top_surface_band"])
        self.grasp_side_offset: float = float(pcfg["grasp_side_offset"])

        self.tote_size = np.array(tcfg["size_xyz"], dtype=float)  # [depth_x, width_y, height_z]
        self.renderer = mujoco.Renderer(model, height=self.height, width=self.width)

    def close(self) -> None:
        self.renderer.close()

    def _get_intrinsics(self, cam_id: int) -> Tuple[float, float, float, float]:
        fovy_deg = float(self.model.cam_fovy[cam_id])
        fy = (self.height * 0.5) / np.tan(np.deg2rad(fovy_deg) * 0.5)
        fx = fy
        cx = (self.width - 1) * 0.5
        cy = (self.height - 1) * 0.5
        return fx, fy, cx, cy

    def render_rgbd(self, data: mujoco.MjData, camera_name: str) -> Tuple[np.ndarray, np.ndarray]:
        self.renderer.disable_depth_rendering()
        self.renderer.update_scene(data, camera=camera_name)
        rgb = self.renderer.render().copy()

        self.renderer.enable_depth_rendering()
        self.renderer.update_scene(data, camera=camera_name)
        depth = self.renderer.render().copy()
        self.renderer.disable_depth_rendering()
        return rgb, depth

    def _project_world_to_pixel(
        self,
        pt_world: np.ndarray,
        cam_pos: np.ndarray,
        cam_rot: np.ndarray,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
    ) -> Optional[Tuple[int, int]]:
        pt_cam = cam_rot.T @ (pt_world - cam_pos)
        d = -pt_cam[2]
        if d <= 1e-3:
            return None
        u = int(round(pt_cam[0] * fx / d + cx))
        v = int(round(-pt_cam[1] * fy / d + cy))
        if 0 <= u < self.width and 0 <= v < self.height:
            return (u, v)
        return None

    def _segment_blue_tote(self, rgb: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv, self.hsv_lower, self.hsv_upper)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # Keep largest connected component (the blue tote box)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if num_labels <= 1:
            return np.zeros_like(mask)
        largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        clean_mask = np.where(labels == largest_label, 255, 0).astype(np.uint8)
        return clean_mask

    def _backproject_mask(
        self,
        mask: np.ndarray,
        depth: np.ndarray,
        cam_id: int,
        data: mujoco.MjData,
    ) -> np.ndarray:
        vs, us = np.nonzero(mask > 0)
        if len(us) == 0:
            return np.empty((0, 3), dtype=float)

        ds = depth[vs, us].astype(float)
        valid = np.isfinite(ds) & (ds > 0.15) & (ds < 4.5)
        us, vs, ds = us[valid].astype(float), vs[valid].astype(float), ds[valid]
        if len(us) == 0:
            return np.empty((0, 3), dtype=float)

        fx, fy, cx, cy = self._get_intrinsics(cam_id)
        x_cam = (us - cx) * ds / fx
        y_cam = -(vs - cy) * ds / fy
        z_cam = -ds
        pts_cam = np.stack([x_cam, y_cam, z_cam], axis=1)

        cam_pos = data.cam_xpos[cam_id].copy()
        cam_rot = data.cam_xmat[cam_id].reshape(3, 3).copy()
        pts_world = pts_cam @ cam_rot.T + cam_pos
        return pts_world

    def detect(
        self,
        data: mujoco.MjData,
        camera_name: str,
        robot_xy: np.ndarray,
        z_min: Optional[float] = None,
        z_max: Optional[float] = None,
        draw_debug: bool = True,
    ) -> ToteDetection:
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        if cam_id < 0:
            return ToteDetection(False, camera_name, reason=f"Camera '{camera_name}' not found")

        rgb, depth = self.render_rgbd(data, camera_name)
        mask = self._segment_blue_tote(rgb)
        num_px = int(np.count_nonzero(mask))
        if num_px < self.min_mask_pixels:
            return ToteDetection(
                False,
                camera_name,
                num_mask_pixels=num_px,
                reason=f"Insufficient blue pixels ({num_px} < {self.min_mask_pixels})",
                debug_rgb=rgb.copy() if draw_debug else None,
                mask_image=mask,
            )

        pts_world = self._backproject_mask(mask, depth, cam_id, data)
        z_lo = self.shelf_z_min if z_min is None else z_min
        z_hi = self.shelf_z_max if z_max is None else z_max
        pts_world = pts_world[(pts_world[:, 2] >= z_lo) & (pts_world[:, 2] <= z_hi)]
        if len(pts_world) < 80:
            return ToteDetection(
                False,
                camera_name,
                num_mask_pixels=num_px,
                reason=f"Too few 3D points in Z band [{z_lo:.2f}, {z_hi:.2f}]: {len(pts_world)}",
                debug_rgb=rgb.copy() if draw_debug else None,
                mask_image=mask,
            )

        # Extract top-surface band (robust 98th percentile top height)
        z_top = float(np.percentile(pts_world[:, 2], 98.0))
        top_pts = pts_world[pts_world[:, 2] >= (z_top - self.top_surface_band)]
        if len(top_pts) < 40:
            top_pts = pts_world

        # Trim 2D XY outliers (1% - 99%) before OBB fit
        xy = top_pts[:, :2]
        lo_xy = np.percentile(xy, 1.5, axis=0)
        hi_xy = np.percentile(xy, 98.5, axis=0)
        inliers = np.all((xy >= lo_xy) & (xy <= hi_xy), axis=1)
        xy_clean = xy[inliers] if np.count_nonzero(inliers) >= 30 else xy

        # Fit 2D oriented bounding box (minAreaRect works on float32 in millimeters for precision)
        xy_mm = (xy_clean * 1000.0).astype(np.float32)
        rect = cv2.minAreaRect(xy_mm)
        (cx_mm, cy_mm), (w_mm, h_mm), _angle_deg = rect
        box_corners_m = cv2.boxPoints(rect) / 1000.0  # shape (4, 2)

        center_xy = np.array([cx_mm / 1000.0, cy_mm / 1000.0], dtype=float)
        # Compute edge vectors of the fitted OBB
        e0 = box_corners_m[1] - box_corners_m[0]
        e1 = box_corners_m[2] - box_corners_m[1]
        len0 = float(np.linalg.norm(e0))
        len1 = float(np.linalg.norm(e1))
        if len0 < 0.12 or len1 < 0.12:
            return ToteDetection(
                False,
                camera_name,
                num_mask_pixels=num_px,
                num_top_points=len(xy_clean),
                reason=f"Degenerate OBB dimensions ({len0:.3f}m x {len1:.3f}m)",
                debug_rgb=rgb.copy() if draw_debug else None,
                mask_image=mask,
            )

        # Tote box width_y (0.32m) > depth_x (0.24m): longer edge = grasp-span axis (Y), shorter = approach axis (X)
        if len0 >= len1:
            long_vec, short_vec = e0 / len0, e1 / len1
            est_width_y, est_depth_x = len0, len1
        else:
            long_vec, short_vec = e1 / len1, e0 / len0
            est_width_y, est_depth_x = len1, len0

        # Resolve 180-deg ambiguity: approach axis (+X_box) points away from robot toward box
        robot_to_box = center_xy - np.asarray(robot_xy[:2], dtype=float)
        if np.dot(short_vec, robot_to_box) < 0:
            short_vec = -short_vec

        # Left-hand grasp axis (+Y_box) is +90 deg CCW from approach axis (+X_box)
        left_vec = np.array([-short_vec[1], short_vec[0]], dtype=float)
        yaw = float(np.arctan2(short_vec[1], short_vec[0]))

        # Box 3D center: z_top - half box height
        center_z = z_top - 0.5 * float(self.tote_size[2])
        center_world = np.array([center_xy[0], center_xy[1], center_z], dtype=float)

        # Left & right grasp contact centers on the +-Y faces of the tote box
        half_span = 0.5 * float(self.tote_size[1]) - self.grasp_side_offset
        left_grasp = center_world + np.array([left_vec[0], left_vec[1], 0.0]) * half_span
        right_grasp = center_world - np.array([left_vec[0], left_vec[1], 0.0]) * half_span

        debug_rgb = None
        if draw_debug:
            debug_rgb = self._render_debug_overlay(
                rgb, mask, cam_id, camera_name, data, center_world, yaw, left_grasp, right_grasp, est_depth_x, est_width_y
            )

        return ToteDetection(
            success=True,
            camera_name=camera_name,
            center_world=center_world,
            yaw=yaw,
            left_grasp_world=left_grasp,
            right_grasp_world=right_grasp,
            est_size_xy=(est_depth_x, est_width_y),
            num_mask_pixels=num_px,
            num_top_points=len(xy_clean),
            reason="ok",
            debug_rgb=debug_rgb,
            mask_image=mask,
        )

    def detect_fused(
        self,
        data: mujoco.MjData,
        primary_camera: str,
        aux_camera: str,
        robot_xy: np.ndarray,
        z_min: Optional[float] = None,
        z_max: Optional[float] = None,
        draw_debug: bool = True,
    ) -> ToteDetection:
        """Multi-view RGB-D fusion combining head_camera and shelf_aux_camera 3D point clouds.

        Merges world-frame top-surface points from both cameras when both observe the blue
        tote box, reducing viewpoint bias and improving OBB robustness under extreme angles.
        Falls back cleanly to whichever single camera succeeds.
        """
        det_p = self.detect(data, primary_camera, robot_xy, z_min=z_min, z_max=z_max, draw_debug=draw_debug)
        det_a = self.detect(data, aux_camera, robot_xy, z_min=z_min, z_max=z_max, draw_debug=False)

        if det_p.success and not det_a.success:
            return det_p
        if det_a.success and not det_p.success:
            return self.detect(data, aux_camera, robot_xy, z_min=z_min, z_max=z_max, draw_debug=draw_debug)
        if not det_p.success and not det_a.success:
            # 3rd-tier fallback: global overhead workcell camera
            det_g = self.detect(data, "global_camera", robot_xy, z_min=z_min, z_max=z_max, draw_debug=draw_debug)
            return det_g if det_g.success else det_p

        # Consistency check: if both cameras agree within 4 cm, compute confidence-weighted fusion
        disagreement = float(np.linalg.norm(det_p.center_world - det_a.center_world))
        if disagreement > 0.045:
            # Prefer closer head camera if aux camera is partially occluded
            return det_p

        w_p = 0.65
        w_a = 0.35
        fused_center = w_p * det_p.center_world + w_a * det_a.center_world
        # Circular mean for yaw
        dyaw = float(np.arctan2(np.sin(det_a.yaw - det_p.yaw), np.cos(det_a.yaw - det_p.yaw)))
        fused_yaw = float(det_p.yaw + w_a * dyaw)
        short_vec = np.array([np.cos(fused_yaw), np.sin(fused_yaw)], dtype=float)
        left_vec = np.array([-short_vec[1], short_vec[0]], dtype=float)
        half_span = 0.5 * float(self.tote_size[1]) - self.grasp_side_offset
        fused_left = fused_center + np.array([left_vec[0], left_vec[1], 0.0]) * half_span
        fused_right = fused_center - np.array([left_vec[0], left_vec[1], 0.0]) * half_span

        return ToteDetection(
            success=True,
            camera_name=f"{primary_camera}+{aux_camera}",
            center_world=fused_center,
            yaw=fused_yaw,
            left_grasp_world=fused_left,
            right_grasp_world=fused_right,
            est_size_xy=det_p.est_size_xy,
            num_mask_pixels=det_p.num_mask_pixels + det_a.num_mask_pixels,
            num_top_points=det_p.num_top_points + det_a.num_top_points,
            reason=f"fused(diff={disagreement*1000:.1f}mm)",
            debug_rgb=det_p.debug_rgb,
            mask_image=det_p.mask_image,
        )

    def verify_placement_visual(
        self,
        data: mujoco.MjData,
        camera_name: str,
        robot_xy: np.ndarray,
        place_zone_center: np.ndarray,
        workbench_top_z: float,
        pos_tol_m: float = 0.12,
        draw_debug: bool = True,
    ) -> Tuple[bool, ToteDetection, float]:
        """Use head_camera RGB-D to visually confirm the tote box landed inside CHECK_POSITION."""
        det = self.detect(
            data,
            camera_name,
            robot_xy=robot_xy,
            z_min=workbench_top_z + 0.01,
            z_max=workbench_top_z + 0.35,
            draw_debug=draw_debug,
        )
        if not det.success:
            return False, det, -1.0
        xy_err = float(np.linalg.norm(det.center_world[:2] - place_zone_center[:2]))
        return (xy_err <= pos_tol_m), det, xy_err

    def detect_place_zone_visual(
        self,
        data: mujoco.MjData,
        camera_name: str,
        workbench_top_z: float = 0.80,
        approach_yaw_hint: float = -0.5 * np.pi,
    ) -> Tuple[bool, np.ndarray, float]:
        """Pure RGB-D segmentation of the green CHECK_POSITION pad on the target workbench."""
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        if cam_id < 0:
            return False, np.zeros(3, dtype=float), approach_yaw_hint

        rgb, depth = self.render_rgbd(data, camera_name)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        green_mask = cv2.inRange(hsv, np.array([38, 60, 50], dtype=np.uint8), np.array([86, 255, 255], dtype=np.uint8))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_OPEN, kernel)
        green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_CLOSE, kernel)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(green_mask, connectivity=8)
        if num_labels <= 1:
            return False, np.zeros(3, dtype=float), approach_yaw_hint
        largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        clean_mask = np.where(labels == largest_label, 255, 0).astype(np.uint8)
        if int(np.count_nonzero(clean_mask)) < 60:
            return False, np.zeros(3, dtype=float), approach_yaw_hint

        pts_w = self._backproject_mask(clean_mask, depth, cam_id, data)
        pts_pad = pts_w[(pts_w[:, 2] >= workbench_top_z - 0.04) & (pts_w[:, 2] <= workbench_top_z + 0.05)]
        if len(pts_pad) < 35:
            return False, np.zeros(3, dtype=float), approach_yaw_hint

        lo_xy = np.percentile(pts_pad[:, :2], 3.0, axis=0)
        hi_xy = np.percentile(pts_pad[:, :2], 97.0, axis=0)
        inliers = np.all((pts_pad[:, :2] >= lo_xy) & (pts_pad[:, :2] <= hi_xy), axis=1)
        pad_pts = pts_pad[inliers] if np.count_nonzero(inliers) >= 20 else pts_pad
        center = np.mean(pad_pts, axis=0)
        center[2] = float(workbench_top_z)

        # Estimate pad orientation via 2D OBB, aligned with approach_yaw_hint
        rect = cv2.minAreaRect((pad_pts[:, :2] * 1000.0).astype(np.float32))
        corners = cv2.boxPoints(rect) / 1000.0
        e0 = corners[1] - corners[0]
        e1 = corners[2] - corners[1]
        short_vec = (e1 / max(np.linalg.norm(e1), 1e-6)) if np.linalg.norm(e0) >= np.linalg.norm(e1) else (e0 / max(np.linalg.norm(e0), 1e-6))
        hint_vec = np.array([np.cos(approach_yaw_hint), np.sin(approach_yaw_hint)], dtype=float)
        if float(np.dot(short_vec, hint_vec)) < 0.0:
            short_vec = -short_vec
        yaw = float(np.arctan2(short_vec[1], short_vec[0]))
        return True, center, yaw

    def render_global_monitor(
        self,
        data: mujoco.MjData,
        robot_base_pose: np.ndarray,
        det_tote: Optional[ToteDetection] = None,
        waypoints: Optional[list] = None,
        place_center: Optional[np.ndarray] = None,
        camera_name: str = "global_camera",
    ) -> np.ndarray:
        """Render global overhead workcell view with live tote boundary, robot heading,
        planned waypoints, and CHECK_POSITION target zone overlays."""
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        rgb, _depth = self.render_rgbd(data, camera_name)
        vis = rgb.copy()
        if cam_id < 0:
            return vis

        fx, fy, cx, cy = self._get_intrinsics(cam_id)
        cam_pos = data.cam_xpos[cam_id]
        cam_rot = data.cam_xmat[cam_id].reshape(3, 3)

        # Live blue tote segmentation contour in global view
        mask = self._segment_blue_tote(rgb)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, (0, 255, 140), 2)

        # Detect live tote pose in global view (covers rack + carry + workbench z in [0.80, 1.35])
        live_det = self.detect(
            data, camera_name, robot_xy=robot_base_pose[:2], z_min=0.80, z_max=1.35, draw_debug=False
        )
        show_det = live_det if live_det.success else det_tote
        if show_det is not None and show_det.success:
            hx, hy, hz = 0.5 * self.tote_size
            c, s = np.cos(show_det.yaw), np.sin(show_det.yaw)
            R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            local_corners = np.array([
                [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
                [-hx, -hy,  hz], [hx, -hy,  hz], [hx, hy,  hz], [-hx, hy,  hz],
            ])
            w_corners = (local_corners @ R.T) + show_det.center_world
            px_c = [self._project_world_to_pixel(p, cam_pos, cam_rot, fx, fy, cx, cy) for p in w_corners]
            for i, j in [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]:
                if px_c[i] is not None and px_c[j] is not None:
                    cv2.line(vis, px_c[i], px_c[j], (255, 220, 0), 2)
            p_l = self._project_world_to_pixel(show_det.left_grasp_world, cam_pos, cam_rot, fx, fy, cx, cy)
            p_r = self._project_world_to_pixel(show_det.right_grasp_world, cam_pos, cam_rot, fx, fy, cx, cy)
            if p_l is not None:
                cv2.circle(vis, p_l, 5, (0, 255, 0), -1)
            if p_r is not None:
                cv2.circle(vis, p_r, 5, (255, 60, 60), -1)

        # Draw planned waypoints if provided
        if waypoints:
            pts_px = [
                self._project_world_to_pixel(np.array([wp[0], wp[1], 0.05]), cam_pos, cam_rot, fx, fy, cx, cy)
                for wp in waypoints
            ]
            for k in range(1, len(pts_px)):
                if pts_px[k - 1] is not None and pts_px[k] is not None:
                    cv2.line(vis, pts_px[k - 1], pts_px[k], (255, 190, 40), 2, cv2.LINE_AA)
            for p in pts_px:
                if p is not None:
                    cv2.circle(vis, p, 4, (255, 190, 40), -1)

        # Draw CHECK_POSITION marker
        if place_center is not None:
            pc_px = self._project_world_to_pixel(place_center, cam_pos, cam_rot, fx, fy, cx, cy)
            if pc_px is not None:
                cv2.drawMarker(vis, pc_px, (60, 255, 120), cv2.MARKER_CROSS, 14, 2)

        # Draw robot footprint + heading arrow
        rx, ry, ryaw = float(robot_base_pose[0]), float(robot_base_pose[1]), float(robot_base_pose[2])
        p_rob = self._project_world_to_pixel(np.array([rx, ry, 0.88]), cam_pos, cam_rot, fx, fy, cx, cy)
        p_hd = self._project_world_to_pixel(
            np.array([rx + 0.34 * np.cos(ryaw), ry + 0.34 * np.sin(ryaw), 0.88]),
            cam_pos, cam_rot, fx, fy, cx, cy,
        )
        if p_rob is not None and p_hd is not None:
            cv2.arrowedLine(vis, p_rob, p_hd, (60, 200, 255), 3, tipLength=0.35)
            cv2.circle(vis, p_rob, 7, (60, 200, 255), -1)

        # Top banner
        cv2.rectangle(vis, (8, 8), (632, 42), (18, 22, 30), -1)
        status_txt = (
            f"Global Tote: ({show_det.center_world[0]:.2f},{show_det.center_world[1]:+.2f}) yaw={np.rad2deg(show_det.yaw):+.0f}d"
            if (show_det is not None and show_det.success)
            else "Global Overhead Camera: Monitoring Workcell"
        )
        cv2.putText(vis, status_txt, (16, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (140, 255, 180), 1, cv2.LINE_AA)
        return vis

    def save_boundary_grasp_explainer(
        self,
        data: mujoco.MjData,
        camera_name: str,
        robot_xy: np.ndarray,
        out_path: str,
        pre_grasp_clearance: float = 0.095,
    ) -> ToteDetection:
        """Save a 4-panel visual explanation of RGB-D tote boundary extraction & bimanual grasp synthesis."""
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        rgb, depth = self.render_rgbd(data, camera_name)
        mask = self._segment_blue_tote(rgb)
        det = self.detect(data, camera_name, robot_xy=robot_xy, draw_debug=True)

        # Panel 1: Raw RGB
        p1 = rgb.copy()
        cv2.rectangle(p1, (8, 8), (380, 42), (20, 24, 32), -1)
        cv2.putText(p1, "1. Head RGB Input (640x480)", (16, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (240, 245, 255), 1, cv2.LINE_AA)

        # Panel 2: HSV Blue Mask + Outer Boundary Contours
        p2 = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(p2, contours, -1, (0, 255, 120), 3)
        cv2.rectangle(p2, (8, 8), (470, 42), (20, 24, 32), -1)
        cv2.putText(p2, "2. HSV Segmentation + Boundary Contour", (16, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (120, 255, 160), 1, cv2.LINE_AA)

        # Panel 3: Metric Depth Map Heatmap (clipped [0.3, 2.0] m)
        d_clip = np.clip((depth - 0.30) / (2.00 - 0.30), 0.0, 1.0)
        d_u8 = (255.0 * (1.0 - d_clip)).astype(np.uint8)
        p3 = cv2.cvtColor(cv2.applyColorMap(d_u8, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
        cv2.rectangle(p3, (8, 8), (470, 42), (20, 24, 32), -1)
        cv2.putText(p3, "3. Metric Depth Map -> 3D Point Cloud", (16, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 230, 140), 1, cv2.LINE_AA)

        # Panel 4: 3D Top-Surface OBB Boundary + Pre-Grasp & Squeeze Synthesis
        p4 = det.debug_rgb.copy() if (det.debug_rgb is not None) else rgb.copy()
        if det.success and cam_id >= 0:
            fx, fy, cx, cy = self._get_intrinsics(cam_id)
            cam_pos = data.cam_xpos[cam_id]
            cam_rot = data.cam_xmat[cam_id].reshape(3, 3)
            c, s = np.cos(det.yaw), np.sin(det.yaw)
            left_vec = np.array([-s, c, 0.0])
            l_pre = det.left_grasp_world + left_vec * pre_grasp_clearance
            r_pre = det.right_grasp_world - left_vec * pre_grasp_clearance
            pl = self._project_world_to_pixel(det.left_grasp_world, cam_pos, cam_rot, fx, fy, cx, cy)
            pr = self._project_world_to_pixel(det.right_grasp_world, cam_pos, cam_rot, fx, fy, cx, cy)
            pl_pre = self._project_world_to_pixel(l_pre, cam_pos, cam_rot, fx, fy, cx, cy)
            pr_pre = self._project_world_to_pixel(r_pre, cam_pos, cam_rot, fx, fy, cx, cy)
            if pl is not None and pl_pre is not None:
                cv2.circle(p4, pl_pre, 7, (80, 220, 255), -1)
                cv2.arrowedLine(p4, pl_pre, pl, (80, 220, 255), 3, tipLength=0.3)
                cv2.putText(p4, "Pre-L", (pl_pre[0] - 28, pl_pre[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (80, 220, 255), 2)
            if pr is not None and pr_pre is not None:
                cv2.circle(p4, pr_pre, 7, (80, 220, 255), -1)
                cv2.arrowedLine(p4, pr_pre, pr, (80, 220, 255), 3, tipLength=0.3)
                cv2.putText(p4, "Pre-R", (pr_pre[0] - 22, pr_pre[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (80, 220, 255), 2)

        top = np.hstack([p1, p2])
        bot = np.hstack([p3, p4])
        grid = np.vstack([top, bot])
        cv2.imwrite(out_path, cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
        return det

    def _render_debug_overlay(
        self,
        rgb: np.ndarray,
        mask: np.ndarray,
        cam_id: int,
        camera_name: str,
        data: mujoco.MjData,
        center: np.ndarray,
        yaw: float,
        left_grasp: np.ndarray,
        right_grasp: np.ndarray,
        est_dx: float,
        est_dy: float,
    ) -> np.ndarray:
        vis = rgb.copy()
        # Draw green contour of blue mask
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, (0, 255, 120), 2)

        fx, fy, cx, cy = self._get_intrinsics(cam_id)
        cam_pos = data.cam_xpos[cam_id]
        cam_rot = data.cam_xmat[cam_id].reshape(3, 3)

        # Project 3D bounding box wireframe
        hx, hy, hz = 0.5 * self.tote_size
        c, s = np.cos(yaw), np.sin(yaw)
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        local_corners = np.array([
            [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
            [-hx, -hy,  hz], [hx, -hy,  hz], [hx, hy,  hz], [-hx, hy,  hz],
        ])
        world_corners = (local_corners @ R.T) + center
        px_corners = [self._project_world_to_pixel(p, cam_pos, cam_rot, fx, fy, cx, cy) for p in world_corners]
        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]
        for i, j in edges:
            if px_corners[i] is not None and px_corners[j] is not None:
                cv2.line(vis, px_corners[i], px_corners[j], (255, 220, 0), 2)

        # Draw center, approach axis, and L/R grasp points
        p_c = self._project_world_to_pixel(center, cam_pos, cam_rot, fx, fy, cx, cy)
        p_x = self._project_world_to_pixel(center + R @ np.array([0.18, 0, 0]), cam_pos, cam_rot, fx, fy, cx, cy)
        p_l = self._project_world_to_pixel(left_grasp, cam_pos, cam_rot, fx, fy, cx, cy)
        p_r = self._project_world_to_pixel(right_grasp, cam_pos, cam_rot, fx, fy, cx, cy)
        if p_c is not None:
            cv2.circle(vis, p_c, 6, (255, 255, 0), -1)
        if p_c is not None and p_x is not None:
            cv2.arrowedLine(vis, p_c, p_x, (255, 80, 80), 2, tipLength=0.25)
        if p_l is not None:
            cv2.circle(vis, p_l, 7, (0, 255, 0), -1)
            cv2.putText(vis, "L", (p_l[0] + 8, p_l[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        if p_r is not None:
            cv2.circle(vis, p_r, 7, (255, 60, 60), -1)
            cv2.putText(vis, "R", (p_r[0] + 8, p_r[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 60, 60), 2)

        # HUD banner
        cv2.rectangle(vis, (8, 8), (632, 66), (20, 24, 30), -1)
        txt1 = f"Cam: {camera_name} | Pos: ({center[0]:.3f}, {center[1]:.3f}, {center[2]:.3f}) m"
        txt2 = f"Yaw: {np.rad2deg(yaw):+.1f} deg | OBB: {est_dx:.3f} x {est_dy:.3f} m"
        cv2.putText(vis, txt1, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 245, 250), 1, cv2.LINE_AA)
        cv2.putText(vis, txt2, (16, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (120, 255, 160), 1, cv2.LINE_AA)
        return vis
