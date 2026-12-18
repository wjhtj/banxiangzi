#!/usr/bin/env python3
"""Closed-loop EKF Localization + SE(2) /cmd_vel Control + Sim2Real HAL Benchmark.

Demonstrates Kuavo completing the full Project A tote-carrying mission when:
1. Raw odometry suffers severe realistic drift (+6% scale error + 1.8 deg/s gyro bias + noise).
2. `GlobalCameraRobotTracker` provides 10 Hz pure RGB-D visual updates (no ground truth read).
3. `RobotEKFLocalizer` fuses 100 Hz odometry + 10 Hz visual updates into pose_est.
4. `SE2VelocityController` drives `MujocoKuavoBackend.send_cmd_vel(vx, vy, wz)` purely from pose_est.
5. Exports diagnostic plot `fig5_ekf_localization_control.png` and summary Markdown report.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import mujoco
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from control import DualArmIK, SE2VelocityController, WholeBodyController
from control.kinematics import LEFT_ARM_READY, LEFT_ARM_SAFE, RIGHT_ARM_READY, RIGHT_ARM_SAFE, rot_z
from deploy.mujoco_backend import MujocoKuavoBackend
from localization import GlobalCameraRobotTracker, RobotEKFLocalizer
from perception import GaitPhaseOpticalGate, ObjectCentricVisualServo, ToteDetector
from planning import StancePlanner


def _wrap(a: float) -> float:
    return float(np.arctan2(np.sin(a), np.cos(a)))


def _smoothstep(u: float) -> float:
    u = float(np.clip(u, 0.0, 1.0))
    return u * u * (3.0 - 2.0 * u)


def _put_text(img, text, pos, scale=0.52, color=(30, 35, 45), thickness=1):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


class ClosedLoopProjectARunner:
    """Runs Project A end-to-end strictly through HAL + EKF + SE(2) /cmd_vel controller."""

    def __init__(self, project_cfg: Dict, sim2real_cfg: Dict, seed: int = 105):
        self.cfg = project_cfg
        self.s2r = sim2real_cfg
        self.seed = seed

        scene_path = str(PROJECT_ROOT / project_cfg["scene"]["xml_path"])
        self.model = mujoco.MjModel.from_xml_path(scene_path)
        self.data = mujoco.MjData(self.model)

        self.ctrl = WholeBodyController(self.model, self.data, project_cfg)
        self.backend = MujocoKuavoBackend(self.model, self.data, self.ctrl, sim2real_cfg, seed=seed)
        self.ik = DualArmIK(self.model)
        self.planner = StancePlanner(project_cfg)
        self.detector = ToteDetector(self.model, project_cfg)
        self.optical_gate = GaitPhaseOpticalGate()
        self.tracker = GlobalCameraRobotTracker(self.model, camera_name="global_camera")

        ecfg = sim2real_cfg["ekf"]
        self.ekf = RobotEKFLocalizer(
            init_cov_diag=tuple(float(x) for x in ecfg["init_cov_diag"]),
            process_noise_diag=tuple(float(x) for x in ecfg["process_noise_diag"]),
            meas_noise_diag=tuple(float(x) for x in ecfg["visual_meas_noise_diag"]),
        )
        self.vis_interval_s = 1.0 / float(ecfg.get("visual_update_hz", 10.0))
        self.gate_chi2 = float(ecfg.get("mahalanobis_gate_chi2", 25.0))
        self.vel_ctrl = SE2VelocityController()

        self.ctrl_dt = float(project_cfg["scene"]["sim_dt"]) * int(project_cfg["scene"]["control_substeps"])
        self.tote_jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "tote_freejoint")
        self.tote_qpos_adr = int(self.model.jnt_qposadr[self.tote_jnt_id])
        self.tote_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "tote_box")
        self.box_size = np.array(project_cfg["tote"]["size_xyz"], dtype=float)

        self.last_vis_t = -1.0
        self.logs: List[Dict] = []
        self._prev_ekf_pose = np.zeros(3, dtype=float)
        self.ekf_vel_body = np.zeros(3, dtype=float)

    def close(self) -> None:
        self.detector.close()
        self.tracker.close()

    def _set_tote_gt(self, pos: np.ndarray, yaw: float) -> None:
        self.data.qpos[self.tote_qpos_adr : self.tote_qpos_adr + 3] = pos
        self.data.qpos[self.tote_qpos_adr + 3 : self.tote_qpos_adr + 7] = [np.cos(0.5 * yaw), 0, 0, np.sin(0.5 * yaw)]
        dof = int(self.model.jnt_dofadr[self.tote_jnt_id])
        self.data.qvel[dof : dof + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _get_tote_gt(self) -> Tuple[np.ndarray, float, float]:
        pos = self.data.xpos[self.tote_body_id].copy()
        R = self.data.xmat[self.tote_body_id].reshape(3, 3)
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))
        tilt = float(np.rad2deg(np.arccos(np.clip(R[2, 2], -1.0, 1.0))))
        return pos, yaw, tilt

    def _step_ekf_and_log(self) -> np.ndarray:
        odom = self.backend.get_odometry()
        self.ekf.predict(odom.vel_body[0], odom.vel_body[1], odom.vel_body[2], self.ctrl_dt)

        t_now = float(self.data.time)
        if t_now - self.last_vis_t >= self.vis_interval_s:
            self.last_vis_t = t_now
            vis = self.tracker.estimate_robot_pose(self.data)
            if vis.success:
                lstate = self.ctrl.get_locomotion_state()
                omega_b = self.data.qvel[self.ctrl.root_dof_adr + 3 : self.ctrl.root_dof_adr + 6]
                gate_st = self.optical_gate.evaluate(
                    lstate.l_contact, lstate.r_contact, lstate.upright_deg, omega_b
                )
                R_eff = self.ekf.r_default / max(gate_st.quality_weight, 0.25)
                self.ekf.update_pose(vis.pose[0], vis.pose[1], vis.pose[2], R=R_eff, gate_chi2=self.gate_chi2)

        est = self.ekf.get_pose()
        # Derive clean EKF-filtered body velocity (immune to raw odometry scale/gyro bias)
        dx_e = float(est[0] - self._prev_ekf_pose[0]) / self.ctrl_dt
        dy_e = float(est[1] - self._prev_ekf_pose[1]) / self.ctrl_dt
        dw_e = _wrap(float(est[2] - self._prev_ekf_pose[2])) / self.ctrl_dt
        ce, se = float(np.cos(est[2])), float(np.sin(est[2]))
        vx_e = ce * dx_e + se * dy_e
        vy_e = -se * dx_e + ce * dy_e
        self.ekf_vel_body = 0.72 * self.ekf_vel_body + 0.28 * np.array(
            [np.clip(vx_e, -0.8, 0.8), np.clip(vy_e, -0.6, 0.6), np.clip(dw_e, -1.5, 1.5)], dtype=float
        )
        self._prev_ekf_pose = est.copy()

        self.backend.last_est_pose = est
        gt = self.backend.get_true_pose()
        self.logs.append({
            "t": t_now,
            "gt_x": float(gt[0]), "gt_y": float(gt[1]), "gt_yaw": float(gt[2]),
            "odom_x": float(odom.pose_xy_yaw[0]), "odom_y": float(odom.pose_xy_yaw[1]), "odom_yaw": float(odom.pose_xy_yaw[2]),
            "ekf_x": float(est[0]), "ekf_y": float(est[1]), "ekf_yaw": float(est[2]),
            "vx": float(self.backend.prev_cmd_vel[0]),
            "vy": float(self.backend.prev_cmd_vel[1]),
            "wz": float(self.backend.prev_cmd_vel[2]),
        })
        return est

    def _step_stationary(self, duration_s: float, carrying: bool = False) -> None:
        n = max(1, int(round(duration_s / self.ctrl_dt)))
        for _ in range(n):
            self.backend.send_cmd_vel(0.0, 0.0, 0.0, self.ctrl_dt, carrying=carrying)
            self.backend.step_physics()
            self._step_ekf_and_log()

    def _look_at(self, target_world: np.ndarray, est_pose: np.ndarray) -> None:
        head_pos = np.array([est_pose[0], est_pose[1], float(self.cfg["robot"]["stand_base_z"]) + 0.75])
        vec = np.asarray(target_world, dtype=float) - head_pos
        horiz = float(np.hypot(vec[0], vec[1]))
        rel_yaw = _wrap(float(np.arctan2(vec[1], vec[0])) - float(est_pose[2]))
        pitch = float(np.arctan2(-vec[2], max(horiz, 0.15))) - 0.488
        self.backend.send_head_angles(rel_yaw, pitch)

    def _navigate_closed_loop(
        self,
        waypoints: List[np.ndarray],
        carrying: bool = False,
        look_target: np.ndarray | None = None,
        max_time_per_wp: float = 20.0,
        final_pos_tol: float = 0.075,
        final_yaw_tol: float = 0.09,
    ) -> Tuple[bool, str]:
        self.vel_ctrl.reset()
        for idx, wp in enumerate(waypoints):
            is_final = (idx == len(waypoints) - 1)
            t0 = float(self.data.time)
            while True:
                est = self.ekf.get_pose()
                if look_target is not None:
                    self._look_at(look_target, est)
                vx, vy, wz, reached = self.vel_ctrl.compute_cmd_vel(
                    est, wp, self.ctrl_dt, carrying=carrying,
                    pos_tol=final_pos_tol if is_final else 0.22,
                    yaw_tol=final_yaw_tol if is_final else 3.15,
                )
                if reached and is_final:
                    vx, vy, wz = 0.0, 0.0, 0.0
                self.backend.send_cmd_vel(
                    vx, vy, wz, self.ctrl_dt, carrying=carrying, vel_est_body=self.ekf_vel_body
                )
                self.backend.step_physics()
                self._step_ekf_and_log()

                if self.ctrl.is_fallen():
                    return False, f"Robot fell navigating closed-loop to {np.round(wp, 2)}"

                if reached:
                    if not is_final:
                        break
                    # Wait for clean double-support balance on final waypoint (I-BFM free-base)
                    if self.ctrl.is_double_support_stable():
                        break

                if float(self.data.time) - t0 > max_time_per_wp:
                    return False, f"Timeout navigating closed-loop to {np.round(wp, 2)} (est={np.round(est, 2)})"
        return True, "ok"

    def _interp_arms(self, q_l_tgt: np.ndarray, q_r_tgt: np.ndarray, duration_s: float, carrying: bool = False) -> None:
        q_l0 = self.ctrl.q_larm_cmd.copy()
        q_r0 = self.ctrl.q_rarm_cmd.copy()
        n = max(1, int(round(duration_s / self.ctrl_dt)))
        for k in range(1, n + 1):
            s = _smoothstep(k / n)
            self.backend.send_arm_targets((1.0 - s) * q_l0 + s * q_l_tgt, (1.0 - s) * q_r0 + s * q_r_tgt, self.ctrl_dt)
            self.backend.send_cmd_vel(0.0, 0.0, 0.0, self.ctrl_dt, carrying=carrying)
            self.backend.step_physics()
            self._step_ekf_and_log()

    def _interp_bimanual(
        self,
        box_start: np.ndarray, yaw_start: float, lat_start: float,
        box_end: np.ndarray, yaw_end: float, lat_end: float,
        duration_s: float,
        carrying: bool = False,
    ) -> None:
        n = max(1, int(round(duration_s / self.ctrl_dt)))
        ql_prev, qr_prev = self.ctrl.q_larm_cmd.copy(), self.ctrl.q_rarm_cmd.copy()
        dyaw = _wrap(yaw_end - yaw_start)
        for k in range(1, n + 1):
            s = _smoothstep(k / n)
            est = self.ekf.get_pose()  # IK uses EKF estimated robot base pose (NO ground truth!)
            bpos = (1.0 - s) * box_start + s * box_end
            byaw = yaw_start + s * dyaw
            lat = (1.0 - s) * lat_start + s * lat_end
            ql, qr, _ = self.ik.solve_bimanual_box(
                est, bpos, byaw, float(self.box_size[1]),
                lateral_clearance=lat, q_init_left=ql_prev, q_init_right=qr_prev,
            )
            ql_prev, qr_prev = ql, qr
            self.backend.send_arm_targets(ql, qr, self.ctrl_dt)
            self.backend.send_cmd_vel(0.0, 0.0, 0.0, self.ctrl_dt, carrying=carrying)
            self.backend.step_physics()
            self._step_ekf_and_log()

    def run(self) -> Dict:
        rng = np.random.default_rng(self.seed)
        nom = self.cfg["tote"]["nominal_pose"]
        tcfg = self.cfg["trials"]
        tote_init_pos = np.array([
            nom[0] + rng.uniform(*tcfg["perturb_x"]),
            nom[1] + rng.uniform(*tcfg["perturb_y"]),
            nom[2],
        ], dtype=float)
        tote_init_yaw = float(nom[3] + np.deg2rad(rng.uniform(*tcfg["perturb_yaw_deg"])))

        home = np.array(self.cfg["robot"]["home_pose"], dtype=float)
        self.backend.reset(home, seed=self.seed)
        self.ekf.reset(home)
        self.last_vis_t = -1.0
        self.logs = []
        self._prev_ekf_pose = home.copy()
        self.ekf_vel_body[:] = 0.0
        self._set_tote_gt(tote_init_pos, tote_init_yaw)

        rack_center = np.array([self.cfg["rack"]["center_xy"][0], self.cfg["rack"]["center_xy"][1], 0.90])
        self._look_at(rack_center, self.ekf.get_pose())
        self._step_stationary(0.30)

        # 1. Far perception + rack stance planning
        est = self.ekf.get_pose()
        det_far = self.detector.detect_fused(
            self.data, self.cfg["perception"]["primary_camera"], self.cfg["perception"]["aux_camera"], robot_xy=est[:2], draw_debug=False
        )
        assert det_far.success, det_far.reason
        rack_stance = self.planner.plan_rack_stance(det_far.center_world, det_far.yaw)
        pre_rack = rack_stance.copy()
        pre_rack[:2] -= 0.28 * np.array([np.cos(rack_stance[2]), np.sin(rack_stance[2])])

        self.ctrl.arm_swing_enabled = True
        ok, msg = self._navigate_closed_loop(
            [pre_rack], carrying=False, look_target=det_far.center_world,
            final_pos_tol=0.11, final_yaw_tol=0.15,
        )
        self.ctrl.arm_swing_enabled = False
        assert ok, msg

        self._interp_arms(LEFT_ARM_READY, RIGHT_ARM_READY, 0.65)
        ok, msg = self._navigate_closed_loop(
            [rack_stance], carrying=False, look_target=det_far.center_world,
            final_pos_tol=0.09, final_yaw_tol=0.11,
        )
        assert ok, msg
        self._step_stationary(0.25)

        # 2. Close perception & micro-align
        est = self.ekf.get_pose()
        det_close = self.detector.detect_fused(
            self.data, self.cfg["perception"]["primary_camera"], self.cfg["perception"]["aux_camera"], robot_xy=est[:2], draw_debug=False
        )
        assert det_close.success, det_close.reason
        in_env, _ = ObjectCentricVisualServo.is_in_rack_ik_envelope(
            est, det_close.center_world, det_close.yaw
        )
        refined = self.planner.plan_rack_stance(det_close.center_world, det_close.yaw)
        if not in_env:
            ok, msg = self._navigate_closed_loop([refined], carrying=False, look_target=det_close.center_world)
            assert ok, msg
            rack_stance = refined
            self._step_stationary(0.15)

        # 3. Pre-grasp, squeeze, lift
        pre_clr = float(self.cfg["planning"]["pre_grasp_clearance"])
        squeeze_pen = float(self.cfg["planning"]["squeeze_penetration"])
        lift_h = float(self.cfg["planning"]["lift_height"])
        grasp_ref = det_close.center_world + np.array([0.0, 0.0, 0.012])

        est = self.ekf.get_pose()
        ql_pre, qr_pre, _ = self.ik.solve_bimanual_box(
            est, det_close.center_world, det_close.yaw, float(self.box_size[1]),
            lateral_clearance=pre_clr, palm_z_offset=0.012,
            q_init_left=self.ctrl.q_larm_cmd, q_init_right=self.ctrl.q_rarm_cmd,
        )
        self._interp_arms(ql_pre, qr_pre, 0.75)
        self._interp_bimanual(grasp_ref, det_close.yaw, pre_clr, grasp_ref, det_close.yaw, -squeeze_pen, 0.75, carrying=True)
        self._step_stationary(0.25, carrying=True)
        lifted_pos = grasp_ref + np.array([0.0, 0.0, lift_h])
        self._interp_bimanual(grasp_ref, det_close.yaw, -squeeze_pen, lifted_pos, det_close.yaw, -squeeze_pen, 1.00, carrying=True)
        self._step_stationary(0.25, carrying=True)

        lift_est = self.ekf.get_pose()
        box_rel_base = rot_z(lift_est[2]).T @ (lifted_pos - np.array([lift_est[0], lift_est[1], 0.0]))
        box_yaw_rel = _wrap(det_close.yaw - lift_est[2])

        # 4. Retreat, carry through corridor, place at CHECK_POSITION
        retreat = self.planner.plan_rack_retreat_pose(rack_stance)
        ok, msg = self._navigate_closed_loop(
            [retreat], carrying=True, final_pos_tol=0.22, final_yaw_tol=0.35,
        )
        assert ok, msg

        est_now = self.ekf.get_pose()
        R_est = rot_z(est_now[2])
        target_rel = np.array([0.39, 0.0, float(lifted_pos[2])])
        curr_box = np.array([est_now[0], est_now[1], 0.0]) + R_est @ box_rel_base
        carry_tgt = np.array([est_now[0], est_now[1], 0.0]) + R_est @ target_rel
        self._interp_bimanual(curr_box, est_now[2] + box_yaw_rel, -squeeze_pen, carry_tgt, est_now[2], -squeeze_pen, 0.60, carrying=True)

        place_center = np.array(self.cfg["workbench"]["place_zone_center"], dtype=float)
        corridor_wps = self.planner.plan_corridor_to_workbench(self.ekf.get_pose())
        self.ctrl.set_carry_gimbal(
            True,
            ik=self.ik,
            box_rel_pos=target_rel,
            box_width_y=float(self.box_size[1]),
            base_squeeze=squeeze_pen,
        )
        try:
            ok, msg = self._navigate_closed_loop(
                corridor_wps, carrying=True, look_target=place_center,
                max_time_per_wp=28.0, final_pos_tol=0.13, final_yaw_tol=0.13,
            )
        finally:
            self.ctrl.set_carry_gimbal(False)
        assert ok, msg

        self._step_stationary(0.25, carrying=True)
        wb_est = self.ekf.get_pose()
        place_yaw = float(self.cfg["workbench"]["place_zone_yaw"])
        zone_ok, zone_pos_vis, zone_yaw_vis = self.detector.detect_place_zone_visual(
            self.data, "global_camera", workbench_top_z=float(self.cfg["workbench"]["top_z"]), approach_yaw_hint=place_yaw
        )
        zone_use = zone_ok and (np.linalg.norm(zone_pos_vis[:2] - place_center[:2]) <= 0.045)
        target_zone_pos = zone_pos_vis if zone_use else place_center
        target_zone_yaw = zone_yaw_vis if zone_use else place_yaw
        wb_in_env, _ = ObjectCentricVisualServo.is_in_workbench_ik_envelope(wb_est, target_zone_pos, target_zone_yaw)
        if not wb_in_env:
            wb_servo = ObjectCentricVisualServo.desired_stand_pose_for_object(target_zone_pos, target_zone_yaw, standoff=0.42)
            wb_servo[1] = max(float(wb_servo[1]), float(self.cfg["workbench"]["front_y"]) + 0.19)
            ok, msg = self._navigate_closed_loop(
                [wb_servo], carrying=True, look_target=target_zone_pos,
                max_time_per_wp=10.0, final_pos_tol=0.11, final_yaw_tol=0.13,
            )
            assert ok, msg
            wb_est = self.ekf.get_pose()
        box_place_z = float(self.cfg["workbench"]["top_z"]) + 0.5 * float(self.box_size[2]) + 0.032
        hover_pos = np.array([target_zone_pos[0], target_zone_pos[1], box_place_z + float(self.cfg["planning"]["place_hover_height"])])
        place_pos = np.array([target_zone_pos[0], target_zone_pos[1], box_place_z])
        curr_box_wb = np.array([wb_est[0], wb_est[1], 0.0]) + rot_z(wb_est[2]) @ target_rel

        self._interp_bimanual(curr_box_wb, wb_est[2], -squeeze_pen, hover_pos, place_yaw, -squeeze_pen, 0.90, carrying=True)
        self._interp_bimanual(hover_pos, place_yaw, -squeeze_pen, place_pos, place_yaw, -squeeze_pen, 0.90, carrying=True)
        self._step_stationary(0.10, carrying=True)

        # 5. Release, visual check, return home
        self._interp_bimanual(place_pos, place_yaw, -squeeze_pen, place_pos + np.array([0, 0, 0.02]), place_yaw, pre_clr, 0.60)
        self._interp_arms(LEFT_ARM_READY, RIGHT_ARM_READY, 0.55)
        nav_ok = True
        wb_retreat = self.planner.plan_workbench_retreat_pose(wb_est)
        ok, msg = self._navigate_closed_loop(
            [wb_retreat], carrying=False, look_target=place_center,
            final_pos_tol=0.18, final_yaw_tol=0.35,
        )
        if ok:
            self._step_stationary(0.35, carrying=False)
            self._interp_arms(LEFT_ARM_SAFE, RIGHT_ARM_SAFE, 1.10)
            self._step_stationary(0.35)
        else:
            print(f"[ClosedLoopDemo] Post-place retreat note: {msg}")
            nav_ok = False

        self._look_at(place_center + np.array([0, 0, 0.08]), self.ekf.get_pose())
        if nav_ok:
            self._step_stationary(0.25)
        v_ok, _, v_err = self.detector.verify_placement_visual(
            self.data, self.cfg["perception"]["primary_camera"],
            robot_xy=self.ekf.get_pose()[:2],
            place_zone_center=place_center,
            workbench_top_z=float(self.cfg["workbench"]["top_z"]),
            draw_debug=False,
        )

        if nav_ok:
            self.ctrl.arm_swing_enabled = True
            home_wps = self.planner.plan_return_home(self.ekf.get_pose())
            ok, msg = self._navigate_closed_loop(
                home_wps, carrying=False, final_pos_tol=0.16, final_yaw_tol=0.25,
            )
            self.ctrl.arm_swing_enabled = False
            if ok:
                self._step_stationary(0.30)
            else:
                print(f"[ClosedLoopDemo] Return home note: {msg}")
                nav_ok = False

        f_pos, f_yaw, f_tilt = self._get_tote_gt()
        xy_err_mm = float(np.linalg.norm(f_pos[:2] - place_center[:2]) * 1000.0)
        yaw_err_deg = min(
            abs(np.rad2deg(_wrap(f_yaw - place_yaw))),
            abs(np.rad2deg(_wrap(f_yaw - place_yaw - np.pi))),
        )
        expected_place_z = float(self.cfg["workbench"]["top_z"]) + 0.5 * float(self.box_size[2])
        mission_ok = (
            nav_ok
            and abs(f_pos[2] - expected_place_z) <= 0.035
            and xy_err_mm <= float(self.cfg["verification"]["place_pos_tol_m"]) * 1000.0
            and yaw_err_deg <= float(self.cfg["verification"]["place_yaw_tol_deg"])
            and f_tilt <= float(self.cfg["verification"]["max_tilt_deg"])
        )

        # Compute Localization Accuracy Statistics (Raw Odometry vs EKF)
        odom_pos_err = [np.hypot(r["odom_x"] - r["gt_x"], r["odom_y"] - r["gt_y"]) * 1000.0 for r in self.logs]
        ekf_pos_err = [np.hypot(r["ekf_x"] - r["gt_x"], r["ekf_y"] - r["gt_y"]) * 1000.0 for r in self.logs]
        odom_yaw_err = [abs(np.rad2deg(_wrap(r["odom_yaw"] - r["gt_yaw"]))) for r in self.logs]
        ekf_yaw_err = [abs(np.rad2deg(_wrap(r["ekf_yaw"] - r["gt_yaw"]))) for r in self.logs]

        return {
            "seed": self.seed,
            "mission_success": bool(mission_ok),
            "visual_place_check_ok": bool(v_ok),
            "vis_place_err_mm": round(v_err * 1000.0, 2),
            "gt_place_xy_err_mm": round(xy_err_mm, 2),
            "gt_place_yaw_err_deg": round(yaw_err_deg, 2),
            "gt_place_tilt_deg": round(f_tilt, 2),
            "odom_rms_pos_err_mm": round(float(np.sqrt(np.mean(np.square(odom_pos_err)))), 2),
            "odom_final_pos_err_mm": round(float(odom_pos_err[-1]), 2),
            "odom_max_yaw_err_deg": round(float(np.max(odom_yaw_err)), 2),
            "ekf_rms_pos_err_mm": round(float(np.sqrt(np.mean(np.square(ekf_pos_err)))), 2),
            "ekf_final_pos_err_mm": round(float(ekf_pos_err[-1]), 2),
            "ekf_rms_yaw_err_deg": round(float(np.sqrt(np.mean(np.square(ekf_yaw_err)))), 2),
            "ekf_updates": self.ekf.update_count,
            "ekf_rejected": self.ekf.rejected_count,
            "sim_time_s": round(float(self.data.time), 2),
        }


def plot_fig5_localization_control(logs: List[Dict], stats: Dict, out_path: Path) -> None:
    W, H = 1320, 620
    img = np.full((H, W, 3), 255, dtype=np.uint8)
    _put_text(img, "Closed-Loop EKF Localization & SE(2) /cmd_vel Control Under Odometry Drift", (35, 38), 0.78, (20, 30, 50), 2)
    _put_text(
        img,
        f"Odom RMS={stats['odom_rms_pos_err_mm']:.1f}mm (Final={stats['odom_final_pos_err_mm']:.1f}mm)  ->  "
        f"EKF RMS={stats['ekf_rms_pos_err_mm']:.1f}mm (Yaw RMS={stats['ekf_rms_yaw_err_deg']:.2f}deg)  |  "
        f"Mission Place Err={stats['gt_place_xy_err_mm']:.1f}mm",
        (35, 66), 0.50, (70, 85, 105), 1,
    )

    # Panel 1 (Left): Top-down GT vs Noisy Odom vs EKF trajectory
    lx0, ly0, lx1, ly1 = 55, 95, 565, 560
    cv2.rectangle(img, (lx0, ly0), (lx1, ly1), (246, 248, 252), -1)
    cv2.rectangle(img, (lx0, ly0), (lx1, ly1), (200, 208, 220), 1)
    _put_text(img, "World XY Trajectory: GT vs. Drifting Odom vs. EKF", (lx0 + 45, ly0 - 10), 0.52, (35, 45, 65), 1)

    wx_min, wx_max = -0.65, 1.95
    wy_min, wy_max = -2.05, 0.55

    def w2p(wx: float, wy: float) -> Tuple[int, int]:
        px = int(lx0 + (wx - wx_min) / (wx_max - wx_min) * (lx1 - lx0))
        py = int(ly1 - (wy - wy_min) / (wy_max - wy_min) * (ly1 - ly0))
        return px, py

    cv2.rectangle(img, w2p(1.40, 0.50), w2p(1.90, -0.50), (215, 220, 226), -1)
    cv2.rectangle(img, w2p(-0.50, -1.35), w2p(0.50, -1.95), (205, 222, 232), -1)
    cv2.rectangle(img, w2p(-0.22, -1.37), w2p(0.22, -1.73), (110, 200, 120), -1)
    cv2.circle(img, w2p(0.0, 0.0), 8, (40, 155, 235), -1)

    for i in range(1, len(logs)):
        cv2.line(img, w2p(logs[i - 1]["odom_x"], logs[i - 1]["odom_y"]), w2p(logs[i]["odom_x"], logs[i]["odom_y"]), (95, 110, 235), 2, cv2.LINE_AA)
        cv2.line(img, w2p(logs[i - 1]["gt_x"], logs[i - 1]["gt_y"]), w2p(logs[i]["gt_x"], logs[i]["gt_y"]), (60, 60, 60), 3, cv2.LINE_AA)
        cv2.line(img, w2p(logs[i - 1]["ekf_x"], logs[i - 1]["ekf_y"]), w2p(logs[i]["ekf_x"], logs[i]["ekf_y"]), (60, 180, 75), 2, cv2.LINE_AA)

    cv2.line(img, (lx0 + 14, ly0 + 22), (lx0 + 44, ly0 + 22), (60, 60, 60), 3)
    _put_text(img, "Ground Truth Base Path", (lx0 + 52, ly0 + 26), 0.42, (35, 45, 60), 1)
    cv2.line(img, (lx0 + 14, ly0 + 44), (lx0 + 44, ly0 + 44), (95, 110, 235), 2)
    _put_text(img, "Raw Drifting Odometry (+6% scale + 1.8d/s bias)", (lx0 + 52, ly0 + 48), 0.42, (35, 45, 60), 1)
    cv2.line(img, (lx0 + 14, ly0 + 66), (lx0 + 44, ly0 + 66), (60, 180, 75), 2)
    _put_text(img, "EKF Fused Pose (Odom + Global RGB-D)", (lx0 + 52, ly0 + 70), 0.42, (35, 45, 60), 1)

    # Panel 2 (Top Right): Localization Position Error (mm) over time
    rx0, ry0, rx1, ry1 = 640, 95, W - 40, 305
    cv2.rectangle(img, (rx0, ry0), (rx1, ry1), (248, 250, 253), -1)
    cv2.rectangle(img, (rx0, ry0), (rx1, ry1), (200, 208, 220), 1)
    _put_text(img, "Localization Position Error vs. Time (mm)", (rx0 + 12, ry0 - 10), 0.50, (35, 45, 65), 1)

    t_max = max(logs[-1]["t"], 1.0)
    odom_errs = [np.hypot(r["odom_x"] - r["gt_x"], r["odom_y"] - r["gt_y"]) * 1000.0 for r in logs]
    ekf_errs = [np.hypot(r["ekf_x"] - r["gt_x"], r["ekf_y"] - r["gt_y"]) * 1000.0 for r in logs]
    e_max = max(max(odom_errs), 50.0) * 1.15
    for ev in np.linspace(0, e_max, 5):
        yy = int(ry1 - (ev / e_max) * (ry1 - ry0))
        cv2.line(img, (rx0, yy), (rx1, yy), (232, 236, 242), 1)
        _put_text(img, f"{ev:3.0f}", (rx0 - 42, yy + 4), 0.40, (85, 95, 110), 1)

    for i in range(1, len(logs)):
        x_a = int(rx0 + (logs[i - 1]["t"] / t_max) * (rx1 - rx0))
        x_b = int(rx0 + (logs[i]["t"] / t_max) * (rx1 - rx0))
        yo_a = int(ry1 - (odom_errs[i - 1] / e_max) * (ry1 - ry0))
        yo_b = int(ry1 - (odom_errs[i] / e_max) * (ry1 - ry0))
        ye_a = int(ry1 - (ekf_errs[i - 1] / e_max) * (ry1 - ry0))
        ye_b = int(ry1 - (ekf_errs[i] / e_max) * (ry1 - ry0))
        cv2.line(img, (x_a, yo_a), (x_b, yo_b), (95, 110, 235), 2, cv2.LINE_AA)
        cv2.line(img, (x_a, ye_a), (x_b, ye_b), (60, 180, 75), 2, cv2.LINE_AA)

    # Panel 3 (Bottom Right): Closed-Loop /cmd_vel traces
    vy0, vy1 = 355, 560
    cv2.rectangle(img, (rx0, vy0), (rx1, vy1), (248, 250, 253), -1)
    cv2.rectangle(img, (rx0, vy0), (rx1, vy1), (200, 208, 220), 1)
    _put_text(img, "Closed-Loop Body /cmd_vel Commands: vx (blue), vy (orange), wz (green)", (rx0 + 12, vy0 - 10), 0.48, (35, 45, 65), 1)

    v_lim = 0.85
    for vv in [-0.6, -0.3, 0.0, 0.3, 0.6]:
        yy = int(vy1 - ((vv + v_lim) / (2 * v_lim)) * (vy1 - vy0))
        cv2.line(img, (rx0, yy), (rx1, yy), (210, 215, 225) if vv == 0 else (235, 238, 244), 1)
        _put_text(img, f"{vv:+.1f}", (rx0 - 44, yy + 4), 0.40, (85, 95, 110), 1)

    for i in range(1, len(logs)):
        x_a = int(rx0 + (logs[i - 1]["t"] / t_max) * (rx1 - rx0))
        x_b = int(rx0 + (logs[i]["t"] / t_max) * (rx1 - rx0))
        for key, col in [("vx", (215, 115, 40)), ("vy", (40, 145, 235)), ("wz", (60, 175, 75))]:
            ya = int(vy1 - ((np.clip(logs[i - 1][key], -v_lim, v_lim) + v_lim) / (2 * v_lim)) * (vy1 - vy0))
            yb = int(vy1 - ((np.clip(logs[i][key], -v_lim, v_lim) + v_lim) / (2 * v_lim)) * (vy1 - vy0))
            cv2.line(img, (x_a, ya), (x_b, yb), col, 2, cv2.LINE_AA)

    for ts in range(0, int(t_max) + 1, 5):
        px = int(rx0 + (ts / t_max) * (rx1 - rx0))
        _put_text(img, f"{ts}s", (px - 8, vy1 + 20), 0.42, (80, 90, 105), 1)
    _put_text(img, "Simulation Time (s)", ((rx0 + rx1) // 2 - 65, H - 14), 0.50, (40, 50, 65), 1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)


def main() -> None:
    parser = argparse.ArgumentParser(description="Closed-loop EKF Localization + /cmd_vel benchmark")
    parser.add_argument("--seed", type=int, default=105)
    args = parser.parse_args()

    with open(PROJECT_ROOT / "config" / "project_a.yaml", "r", encoding="utf-8") as f:
        project_cfg = yaml.safe_load(f)
    with open(PROJECT_ROOT / "deploy" / "sim2real_config.yaml", "r", encoding="utf-8") as f:
        sim2real_cfg = yaml.safe_load(f)

    runner = ClosedLoopProjectARunner(project_cfg, sim2real_cfg, seed=args.seed)
    try:
        stats = runner.run()
    finally:
        runner.close()

    fig_path = PROJECT_ROOT / "experiments" / "results" / "plots" / "fig5_ekf_localization_control.png"
    plot_fig5_localization_control(runner.logs, stats, fig_path)

    md_path = PROJECT_ROOT / "experiments" / "results" / "localization_control_summary.md"
    md_lines = [
        "# A项目 闭环定位控制与 Sim2Real 基准测试报告",
        "",
        f"- **测试种子**：`{stats['seed']}`（纯物理摩擦抱取，注入强里程计漂移：`+6%` 比例误差 + `1.8°/s` 陀螺零偏 + 高斯速度噪声）",
        f"- **任务完整成功率**：{'✅ 成功' if stats['mission_success'] else '❌ 失败'}（视觉放置核查：{'✅ 通过' if stats['visual_place_check_ok'] else '❌ 失败'}，实测放置误差 **{stats['gt_place_xy_err_mm']:.2f} mm / {stats['gt_place_yaw_err_deg']:.2f}°**）",
        "",
        "## 1. 定位精度对比（原始漂移里程计 vs. EKF 视觉融合定位）",
        "",
        "| 定位源 | 位置 RMS 误差 (mm) | 终态位置误差 (mm) | 姿态误差 (°) | 说明 |",
        "| --- | :---: | :---: | :---: | --- |",
        f"| 原始带漂移里程计 | {stats['odom_rms_pos_err_mm']:.2f} | {stats['odom_final_pos_err_mm']:.2f} | 最大 {stats['odom_max_yaw_err_deg']:.2f}° | 开环积分持续发散 |",
        f"| **EKF 融合定位（Odom + Global RGB-D）** | **{stats['ekf_rms_pos_err_mm']:.2f}** | **{stats['ekf_final_pos_err_mm']:.2f}** | **RMS {stats['ekf_rms_yaw_err_deg']:.2f}°** | 10 Hz 视觉修正（更新 {stats['ekf_updates']} 次，拒绝野值 {stats['ekf_rejected']} 次） |",
        "",
        "## 2. 生成图表",
        "- `experiments/results/plots/fig5_ekf_localization_control.png`",
    ]
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("Closed-Loop EKF + /cmd_vel Benchmark Result:")
    for k, v in stats.items():
        print(f"  {k:24s}: {v}")
    print(f"Saved plot -> {fig_path}")
    print(f"Saved report -> {md_path}")


if __name__ == "__main__":
    main()
