"""Damped-Least-Squares 6-DOF Inverse Kinematics for Kuavo 4 Pro dual 7-DOF arms."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import mujoco
import numpy as np

LEFT_ARM_JOINTS = [f"zarm_l{i}_joint" for i in range(1, 8)]
RIGHT_ARM_JOINTS = [f"zarm_r{i}_joint" for i in range(1, 8)]

# Comfortable elbows-down bimanual ready posture for null-space regularization
LEFT_ARM_POSTURE = np.array([-0.38, 0.14, 0.08, -1.25, 0.0, 0.0, 0.0], dtype=float)
RIGHT_ARM_POSTURE = np.array([-0.38, -0.14, -0.08, -1.25, 0.0, 0.0, 0.0], dtype=float)

# Safe neutral carrying/walking posture when arms are empty (tucked neatly at sides, clear of racks/tables)
LEFT_ARM_SAFE = np.array([0.05, 0.14, 0.0, -0.32, 0.0, 0.0, 0.0], dtype=float)
RIGHT_ARM_SAFE = np.array([0.05, -0.14, 0.0, -0.32, 0.0, 0.0, 0.0], dtype=float)

# High shelf-clearance ready posture (compact & safely above 0.82m rack/workbench)
LEFT_ARM_READY = np.array([-0.04, 0.10, 0.0, -1.75, 0.0, 0.0, 0.0], dtype=float)
RIGHT_ARM_READY = np.array([-0.04, -0.10, 0.0, -1.75, 0.0, 0.0, 0.0], dtype=float)


def rot_x(roll: float) -> np.ndarray:
    c, s = np.cos(roll), np.sin(roll)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=float)


def rot_z(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def rot_y(pitch: float) -> np.ndarray:
    c, s = np.cos(pitch), np.sin(pitch)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=float)


def make_palm_rotation(heading_yaw: float, tilt_pitch: float = 0.0) -> np.ndarray:
    """Desired world rotation matrix for Kuavo left/right hand palm site.

    When heading_yaw=0 and tilt_pitch=0:
      - Hand -Z (fingers) points along +X_world (forward)
      - Hand +X (thumb)   points along +Z_world (up)
      - Left palm (-Y) faces -Y_world (inward); Right palm (+Y) faces +Y_world (inward)
    """
    return rot_z(heading_yaw) @ rot_y(-0.5 * np.pi + tilt_pitch)


def rotation_error_so3(R_target: np.ndarray, R_curr: np.ndarray) -> np.ndarray:
    """Compute 3D angular error vector in world frame taking R_curr -> R_target."""
    R_err = R_target @ R_curr.T
    trace = np.clip((np.trace(R_err) - 1.0) * 0.5, -1.0, 1.0)
    theta = float(np.arccos(trace))
    if theta < 1e-6:
        return 0.5 * np.array([
            R_err[2, 1] - R_err[1, 2],
            R_err[0, 2] - R_err[2, 0],
            R_err[1, 0] - R_err[0, 1],
        ])
    denom = 2.0 * np.sin(theta)
    if abs(denom) < 1e-6:
        # Near pi: fallback to skew approximation
        return 0.5 * np.array([
            R_err[2, 1] - R_err[1, 2],
            R_err[0, 2] - R_err[2, 0],
            R_err[1, 0] - R_err[0, 1],
        ])
    axis = np.array([
        R_err[2, 1] - R_err[1, 2],
        R_err[0, 2] - R_err[2, 0],
        R_err[1, 0] - R_err[0, 1],
    ]) / denom
    return theta * axis


class DualArmIK:
    """6-DOF damped-least-squares Jacobian IK solver with null-space posture regularization."""

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.ik_data = mujoco.MjData(model)

        self.root_jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "root_freejoint")
        self.root_qpos_adr = int(model.jnt_qposadr[self.root_jnt_id])
        self.stand_base_z = float(model.qpos0[self.root_qpos_adr + 2])

        self.arm_info: Dict[str, Dict] = {}
        for side, jnames, sname, posture in [
            ("left", LEFT_ARM_JOINTS, "l_hand_palm", LEFT_ARM_POSTURE),
            ("right", RIGHT_ARM_JOINTS, "r_hand_palm", RIGHT_ARM_POSTURE),
        ]:
            jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in jnames]
            qpos_ids = [int(model.jnt_qposadr[j]) for j in jids]
            dof_ids = [int(model.jnt_dofadr[j]) for j in jids]
            qmin = np.array([model.jnt_range[j, 0] for j in jids], dtype=float)
            qmax = np.array([model.jnt_range[j, 1] for j in jids], dtype=float)
            site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, sname)
            self.arm_info[side] = {
                "jids": jids,
                "qpos_ids": qpos_ids,
                "dof_ids": dof_ids,
                "qmin": qmin,
                "qmax": qmax,
                "site_id": site_id,
                "posture": posture.copy(),
            }

    def solve_arm(
        self,
        side: str,
        base_pose: np.ndarray,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        q_init: Optional[np.ndarray] = None,
        max_iter: int = 80,
        pos_tol: float = 1.5e-3,
        rot_tol: float = 2.0e-2,
        damping: float = 0.04,
        rot_weight: float = 0.45,
        null_weight: float = 0.08,
    ) -> Tuple[np.ndarray, float, float]:
        """Solve 6-DOF IK for one arm given base_pose=[x, y, yaw] or 7D [x, y, z, qw, qx, qy, qz].

        Returns:
            (q_sol (7,), pos_err_m, rot_err_rad)
        """
        info = self.arm_info[side]
        qpos_ids = info["qpos_ids"]
        dof_ids = info["dof_ids"]
        qmin, qmax = info["qmin"], info["qmax"]
        site_id = info["site_id"]
        q_post = info["posture"]

        self.ik_data.qpos[:] = 0.0
        adr = self.root_qpos_adr
        if len(base_pose) >= 7:
            self.ik_data.qpos[adr : adr + 7] = np.asarray(base_pose[:7], dtype=float)
        else:
            yaw = float(base_pose[2])
            z_base = float(base_pose[3]) if len(base_pose) >= 4 else self.stand_base_z
            self.ik_data.qpos[adr : adr + 3] = [float(base_pose[0]), float(base_pose[1]), z_base]
            self.ik_data.qpos[adr + 3 : adr + 7] = [np.cos(0.5 * yaw), 0.0, 0.0, np.sin(0.5 * yaw)]

        q = q_post.copy() if q_init is None else np.clip(np.asarray(q_init, dtype=float).copy(), qmin, qmax)

        jacp = np.zeros((3, self.model.nv), dtype=float)
        jacr = np.zeros((3, self.model.nv), dtype=float)
        I6 = np.eye(6, dtype=float)
        I7 = np.eye(7, dtype=float)

        pos_err_norm = 1e9
        rot_err_norm = 1e9

        for _ in range(max_iter):
            self.ik_data.qpos[qpos_ids] = q
            mujoco.mj_fwdPosition(self.model, self.ik_data)

            curr_pos = self.ik_data.site_xpos[site_id]
            curr_rot = self.ik_data.site_xmat[site_id].reshape(3, 3)

            e_pos = target_pos - curr_pos
            e_rot = rotation_error_so3(target_rot, curr_rot)
            pos_err_norm = float(np.linalg.norm(e_pos))
            rot_err_norm = float(np.linalg.norm(e_rot))

            if pos_err_norm < pos_tol and rot_err_norm < rot_tol:
                break

            mujoco.mj_jacSite(self.model, self.ik_data, jacp, jacr, site_id)
            Jp = jacp[:, dof_ids]
            Jr = jacr[:, dof_ids] * rot_weight
            J = np.vstack([Jp, Jr])
            e = np.concatenate([e_pos, e_rot * rot_weight])

            # Damped pseudoinverse: J^T (J J^T + lambda^2 I)^-1
            JJt = J @ J.T + (damping ** 2) * I6
            J_pinv = J.T @ np.linalg.solve(JJt, I6)
            dq_task = J_pinv @ e

            # Null-space projection toward natural elbows-down posture
            N = I7 - J_pinv @ J
            dq_null = null_weight * (N @ (q_post - q))

            dq = dq_task + dq_null
            step_norm = float(np.linalg.norm(dq))
            if step_norm > 0.25:
                dq *= 0.25 / step_norm

            q = np.clip(q + dq, qmin, qmax)

        return q, pos_err_norm, rot_err_norm

    def solve_bimanual_box(
        self,
        base_pose: np.ndarray,
        box_center_world: np.ndarray,
        box_yaw: float,
        box_width_y: float,
        lateral_clearance: float,
        q_init_left: Optional[np.ndarray] = None,
        q_init_right: Optional[np.ndarray] = None,
        palm_x_offset: float = 0.0,
        palm_z_offset: float = 0.0,
        palm_tilt_pitch: float = 0.0,
        forearm_roll_rad: float = 0.0,
        max_iter: int = 80,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Solve dual-arm IK to place palms symmetrically on the +-Y sides of a tote box.

        Args:
            base_pose: [x, y, yaw] of robot base_link in world frame
            box_center_world: [x, y, z] center of box
            box_yaw: box approach heading (+X_box) in world frame
            box_width_y: physical box width between left & right faces (e.g., 0.32 m)
            lateral_clearance: >0 opens hands outside box; <0 commands inward squeeze penetration
            palm_x_offset: forward/backward shift along box +X_box
            palm_z_offset: vertical shift along +Z_world

        Returns:
            (q_left (7,), q_right (7,), max_pos_err_m)
        """
        R_box = rot_z(box_yaw)
        half_y = 0.5 * box_width_y + lateral_clearance
        left_target = box_center_world + R_box @ np.array([palm_x_offset, +half_y, palm_z_offset])
        right_target = box_center_world + R_box @ np.array([palm_x_offset, -half_y, palm_z_offset])
        base_rot = make_palm_rotation(box_yaw, tilt_pitch=palm_tilt_pitch)
        if abs(forearm_roll_rad) > 1e-4:
            # Roll palms/forearms slightly inward underneath to cradle heavy boxes via elbow joints
            left_rot = rot_z(box_yaw) @ rot_x(+float(forearm_roll_rad)) @ rot_y(-0.5 * np.pi + palm_tilt_pitch)
            right_rot = rot_z(box_yaw) @ rot_x(-float(forearm_roll_rad)) @ rot_y(-0.5 * np.pi + palm_tilt_pitch)
        else:
            left_rot = base_rot
            right_rot = base_rot

        q_l, err_l, _ = self.solve_arm("left", base_pose, left_target, left_rot, q_init=q_init_left, max_iter=max_iter)
        q_r, err_r, _ = self.solve_arm("right", base_pose, right_target, right_rot, q_init=q_init_right, max_iter=max_iter)
        return q_l, q_r, max(err_l, err_r)
