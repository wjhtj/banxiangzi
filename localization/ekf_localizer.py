"""3-state SE(2) Extended Kalman Filter (EKF) for Kuavo humanoid localization.

Fuses:
- Prediction step: body-frame odometry velocities (v_fwd, v_lat, w_yaw) at 100 Hz
- Measurement update: external visual/ArUco pose measurements [x, y, yaw] at 10-30 Hz
  with angle-wrapped innovation, Mahalanobis outlier gating, and Joseph-form covariance update.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def wrap_angle(angle: float) -> float:
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


class RobotEKFLocalizer:
    """SE(2) Extended Kalman Filter estimating [x, y, yaw] in world frame."""

    def __init__(
        self,
        init_pose: Optional[np.ndarray] = None,
        init_cov_diag: Tuple[float, float, float] = (0.01, 0.01, 0.02),
        process_noise_diag: Tuple[float, float, float] = (0.015, 0.015, 0.03),
        meas_noise_diag: Tuple[float, float, float] = (0.0004, 0.0004, 0.002),
    ):
        self.x = np.zeros(3, dtype=float) if init_pose is None else np.asarray(init_pose, dtype=float).copy()
        self.x[2] = wrap_angle(self.x[2])
        self.P = np.diag(np.asarray(init_cov_diag, dtype=float))
        self.q_diag = np.asarray(process_noise_diag, dtype=float)
        self.r_default = np.diag(np.asarray(meas_noise_diag, dtype=float))
        self.update_count = 0
        self.rejected_count = 0

    def reset(self, init_pose: np.ndarray, init_cov_diag: Tuple[float, float, float] = (0.005, 0.005, 0.01)) -> None:
        self.x = np.asarray(init_pose, dtype=float).copy()
        self.x[2] = wrap_angle(self.x[2])
        self.P = np.diag(np.asarray(init_cov_diag, dtype=float))
        self.update_count = 0
        self.rejected_count = 0

    def predict(self, v_fwd: float, v_lat: float, w_yaw: float, dt: float) -> np.ndarray:
        """Propagate SE(2) state & covariance using body-frame odometry velocities."""
        if dt <= 0.0:
            return self.x.copy()

        yaw = float(self.x[2])
        c, s = float(np.cos(yaw)), float(np.sin(yaw))

        dx_w = (c * v_fwd - s * v_lat) * dt
        dy_w = (s * v_fwd + c * v_lat) * dt
        dyaw = float(w_yaw) * dt

        self.x[0] += dx_w
        self.x[1] += dy_w
        self.x[2] = wrap_angle(yaw + dyaw)

        # Jacobian F = d f(x, u) / d x
        F = np.eye(3, dtype=float)
        F[0, 2] = (-s * v_fwd - c * v_lat) * dt
        F[1, 2] = (c * v_fwd - s * v_lat) * dt

        # Process noise scaled with motion + small baseline floor for gyro bias drift
        speed_scale = float(np.hypot(v_fwd, v_lat)) + 0.35 * abs(w_yaw) + 0.08
        Q = np.diag([
            (self.q_diag[0] * speed_scale * dt) ** 2 + 4e-6,
            (self.q_diag[1] * speed_scale * dt) ** 2 + 4e-6,
            (self.q_diag[2] * speed_scale * dt) ** 2 + 8e-6,
        ])
        self.P = F @ self.P @ F.T + Q
        return self.x.copy()

    def update_pose(
        self,
        z_x: float,
        z_y: float,
        z_yaw: float,
        R: Optional[np.ndarray] = None,
        gate_chi2: float = 25.0,
    ) -> Tuple[bool, np.ndarray]:
        """Fuse an external [x, y, yaw] pose measurement with Mahalanobis gating.

        Returns:
            (accepted, updated_state [x, y, yaw])
        """
        R_mat = self.r_default if R is None else np.asarray(R, dtype=float)
        H = np.eye(3, dtype=float)

        y_innov = np.array([
            float(z_x) - float(self.x[0]),
            float(z_y) - float(self.x[1]),
            wrap_angle(float(z_yaw) - float(self.x[2])),
        ], dtype=float)

        S = H @ self.P @ H.T + R_mat
        S_inv = np.linalg.inv(S)
        d2 = float(y_innov.T @ S_inv @ y_innov)
        if gate_chi2 > 0.0 and d2 > gate_chi2:
            self.rejected_count += 1
            return False, self.x.copy()

        K = self.P @ H.T @ S_inv
        self.x = self.x + K @ y_innov
        self.x[2] = wrap_angle(float(self.x[2]))

        # Joseph stabilized covariance update
        I_KH = np.eye(3, dtype=float) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R_mat @ K.T
        self.update_count += 1
        return True, self.x.copy()

    def get_pose(self) -> np.ndarray:
        return self.x.copy()

    def get_std_xyz(self) -> np.ndarray:
        return np.sqrt(np.maximum(np.diag(self.P), 0.0))
