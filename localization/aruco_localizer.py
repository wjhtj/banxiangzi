#!/usr/bin/env python3
"""Real-robot ArUco fiducial pose estimator (DICT_4X4_50) for workshop deployment.

Used when migrating from MuJoCo color beacons to a physical Kuavo 4 Pro + RealSense /
overhead USB camera: print ArUco ID 0 (Kuavo backpack) and ID 1 (blue tote box) and
estimate 6-DOF pose via cv2.solvePnP (SOLVEPNP_IPPE_SQUARE).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np


@dataclass
class ArucoDetection:
    marker_id: int
    pos_cam: np.ndarray
    rot_cam: np.ndarray
    yaw_cam: float
    corners_px: np.ndarray


class ArucoPoseLocalizer:
    """Detects and estimates 6-DOF pose of printed ArUco markers."""

    def __init__(self, dict_id: int = cv2.aruco.DICT_4X4_50):
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
        self.params = cv2.aruco.DetectorParameters()
        self.detector = cv2.aruco.ArucoDetector(self.aruco_dict, self.params)

    def detect_markers(
        self,
        rgb_or_bgr: np.ndarray,
        camera_matrix: np.ndarray,
        dist_coeffs: np.ndarray,
        marker_size_m: float,
    ) -> Dict[int, ArucoDetection]:
        corners_list, ids, _ = self.detector.detectMarkers(rgb_or_bgr)
        results: Dict[int, ArucoDetection] = {}
        if ids is None:
            return results

        half = 0.5 * float(marker_size_m)
        obj_pts = np.array([
            [-half,  half, 0.0],
            [ half,  half, 0.0],
            [ half, -half, 0.0],
            [-half, -half, 0.0],
        ], dtype=np.float32)

        for corners, mid_arr in zip(corners_list, ids):
            mid = int(mid_arr[0])
            img_pts = corners.reshape(4, 2).astype(np.float32)
            ok, rvec, tvec = cv2.solvePnP(
                obj_pts, img_pts, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_IPPE_SQUARE
            )
            if not ok:
                continue
            R, _ = cv2.Rodrigues(rvec)
            yaw = float(np.arctan2(R[1, 0], R[0, 0]))
            results[mid] = ArucoDetection(
                marker_id=mid,
                pos_cam=tvec.reshape(3).astype(float),
                rot_cam=R.astype(float),
                yaw_cam=yaw,
                corners_px=img_pts,
            )
        return results

    def estimate_pose(
        self,
        rgb_or_bgr: np.ndarray,
        camera_matrix: np.ndarray,
        dist_coeffs: np.ndarray,
        marker_size_m: float,
        target_id: int,
    ) -> Optional[ArucoDetection]:
        dets = self.detect_markers(rgb_or_bgr, camera_matrix, dist_coeffs, marker_size_m)
        return dets.get(int(target_id))

    @staticmethod
    def generate_printable_markers(out_dir: Path, marker_ids: Tuple[int, ...] = (0, 1, 2, 3), px_size: int = 600) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        for mid in marker_ids:
            tag = cv2.aruco.generateImageMarker(aruco_dict, int(mid), px_size)
            bordered = cv2.copyMakeBorder(tag, 60, 80, 60, 60, cv2.BORDER_CONSTANT, value=255)
            cv2.putText(
                bordered,
                f"Kuavo Project-A | DICT_4X4_50 ID={mid}",
                (60, px_size + 115),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                0,
                2,
                cv2.LINE_AA,
            )
            cv2.imwrite(str(out_dir / f"aruco_4x4_id{mid}.png"), bordered)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate printable ArUco 4x4 markers for real Kuavo deployment")
    parser.add_argument("--generate", type=str, default="", help="Output directory for printable PNG tags")
    args = parser.parse_args()
    if args.generate:
        out_dir = Path(args.generate)
        ArucoPoseLocalizer.generate_printable_markers(out_dir)
        print(f"Generated printable ArUco tags (IDs 0-3) in {out_dir}")


if __name__ == "__main__":
    main()
