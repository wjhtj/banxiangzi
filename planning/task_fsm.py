"""Finite State Machine (FSM) for Project A:
Humanoid visual recognition, bimanual pickup, carrying, workbench placement, and return-to-home.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, List, Optional, Tuple

import mujoco
import numpy as np

from control import CarryContactMode, DualArmIK, WholeBodyController
from control.kinematics import LEFT_ARM_READY, LEFT_ARM_SAFE, RIGHT_ARM_READY, RIGHT_ARM_SAFE, rot_z
from perception import ObjectCentricVisualServo, ToteDetection, ToteDetector, wait_for_optical_window
from planning.stance_planner import StancePlanner


class TaskState(str, Enum):
    INIT = "INIT"
    PERCEIVE_RACK = "PERCEIVE_RACK"
    PLAN_STANCE = "PLAN_STANCE"
    APPROACH_RACK = "APPROACH_RACK"
    RE_PERCEIVE_CLOSE = "RE_PERCEIVE_CLOSE"
    PRE_GRASP = "PRE_GRASP"
    GRASP_CLOSE = "GRASP_CLOSE"
    LIFT_BOX = "LIFT_BOX"
    RECOVER_REGRASP = "RECOVER_REGRASP"
    RETREAT_FROM_RACK = "RETREAT_FROM_RACK"
    CARRY_TO_TABLE = "CARRY_TO_TABLE"
    ALIGN_AND_PLACE = "ALIGN_AND_PLACE"
    RELEASE_AND_RETREAT = "RELEASE_AND_RETREAT"
    VISUAL_PLACE_CHECK = "VISUAL_PLACE_CHECK"
    RETURN_HOME = "RETURN_HOME"
    DONE = "DONE"
    FAILED = "FAILED"


@dataclass
class TrialMetrics:
    trial_id: int = 0
    seed: int = 0
    init_box_pos: List[float] = field(default_factory=list)
    init_box_yaw_deg: float = 0.0

    # Perception results (pure vision) & ground-truth error (evaluation only)
    perceived_box_pos: List[float] = field(default_factory=list)
    perceived_box_yaw_deg: float = 0.0
    perception_pos_err_mm: float = -1.0
    perception_yaw_err_deg: float = -1.0

    # Stage success flags
    perception_ok: bool = False
    grasp_ok: bool = False
    carry_ok: bool = False
    place_ok: bool = False
    visual_place_check_ok: bool = False
    return_home_ok: bool = False
    overall_success: bool = False
    recovery_attempts: int = 0
    recovery_succeeded: bool = False

    # Final placement accuracy
    final_box_pos: List[float] = field(default_factory=list)
    final_box_yaw_deg: float = 0.0
    place_xy_err_mm: float = -1.0
    visual_place_xy_err_mm: float = -1.0
    place_yaw_err_deg: float = -1.0
    place_tilt_deg: float = -1.0
    max_carry_tilt_deg: float = 0.0

    # Timing & diagnostics
    sim_time_s: float = 0.0
    wall_time_s: float = 0.0
    manual_intervention: int = 0
    failure_stage: str = "none"
    failure_reason: str = ""
    state_history: List[str] = field(default_factory=list)


def _quat_to_rotmat(quat_wxyz: np.ndarray) -> np.ndarray:
    mat = np.zeros(9, dtype=float)
    mujoco.mju_quat2Mat(mat, quat_wxyz)
    return mat.reshape(3, 3)


def _rotmat_to_yaw(R: np.ndarray) -> float:
    return float(np.arctan2(R[1, 0], R[0, 0]))


def _rotmat_tilt_deg(R: np.ndarray) -> float:
    cos_tilt = float(np.clip(R[2, 2], -1.0, 1.0))
    return float(np.rad2deg(np.arccos(cos_tilt)))


def _angle_diff_deg(a: float, b: float) -> float:
    return float(abs(np.rad2deg(np.arctan2(np.sin(a - b), np.cos(a - b)))))


def _smoothstep(u: float) -> float:
    u = float(np.clip(u, 0.0, 1.0))
    return u * u * (3.0 - 2.0 * u)


class ProjectATaskFSM:
    """Executes the full Project A perception -> planning -> control -> verification pipeline."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        config: Dict,
        detector: ToteDetector,
        controller: WholeBodyController,
        ik: DualArmIK,
        planner: StancePlanner,
        step_callback: Optional[Callable[[TaskState, float], None]] = None,
    ):
        self.model = model
        self.data = data
        self.cfg = config
        self.detector = detector
        self.ctrl = controller
        self.ik = ik
        self.planner = planner
        self.step_callback = step_callback

        self.sim_dt = float(config["scene"]["sim_dt"])
        self.substeps = int(config["scene"]["control_substeps"])
        self.ctrl_dt = self.sim_dt * self.substeps

        self.tote_jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "tote_freejoint")
        self.tote_qpos_adr = int(model.jnt_qposadr[self.tote_jnt_id])
        self.tote_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tote_box")

        self.box_size = np.array(config["tote"]["size_xyz"], dtype=float)
        self.pcfg = config["planning"]
        self.vcfg = config["verification"]
        self.wcfg = config["workbench"]

        self.state = TaskState.INIT
        self.last_far_detection: Optional[ToteDetection] = None
        self.last_close_detection: Optional[ToteDetection] = None
        self.last_place_detection: Optional[ToteDetection] = None
        self.record_telemetry: bool = False
        self.telemetry: List[Dict[str, float]] = []
        self._carry_tilt_exceed_ticks: int = 0

    # ---------- Ground-truth helpers (used ONLY for initialization & trial verification) ----------
    def _set_tote_pose_gt(self, pos: np.ndarray, yaw: float) -> None:
        self.data.qpos[self.tote_qpos_adr : self.tote_qpos_adr + 3] = pos
        self.data.qpos[self.tote_qpos_adr + 3 : self.tote_qpos_adr + 7] = [
            np.cos(0.5 * yaw),
            0.0,
            0.0,
            np.sin(0.5 * yaw),
        ]
        dof = int(self.model.jnt_dofadr[self.tote_jnt_id])
        self.data.qvel[dof : dof + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _get_tote_pose_gt(self) -> Tuple[np.ndarray, float, float]:
        """Returns (center_world, yaw_rad, tilt_deg) for evaluation & drop/placement verification."""
        pos = self.data.xpos[self.tote_body_id].copy()
        R = self.data.xmat[self.tote_body_id].reshape(3, 3)
        yaw = _rotmat_to_yaw(R)
        tilt = _rotmat_tilt_deg(R)
        return pos, yaw, tilt

    # ---------- Simulation stepping primitives ----------
    def _step_ctrl_once(self) -> None:
        for _ in range(self.substeps):
            self.ctrl.apply_controls()
            mujoco.mj_step(self.model, self.data)
        if self.record_telemetry:
            base = self.ctrl.get_base_pose()
            bpos, _byaw, btilt = self._get_tote_pose_gt()
            self.telemetry.append({
                "t": float(self.data.time),
                "state": self.state.value,
                "base_x": float(base[0]),
                "base_y": float(base[1]),
                "base_yaw": float(base[2]),
                "box_x": float(bpos[0]),
                "box_y": float(bpos[1]),
                "box_z": float(bpos[2]),
                "box_tilt_deg": float(btilt),
            })
        if self.step_callback is not None:
            self.step_callback(self.state, float(self.data.time))

    def _wait_sim(self, duration_s: float, carrying: bool = False) -> None:
        n = max(1, int(round(duration_s / self.ctrl_dt)))
        for _ in range(n):
            self.ctrl.settle_gait(self.ctrl_dt, carrying=carrying)
            self._step_ctrl_once()

    def _interpolate_arms(
        self, q_l_target: np.ndarray, q_r_target: np.ndarray, duration_s: float, carrying: bool = False
    ) -> None:
        q_l0 = self.ctrl.q_larm_cmd.copy()
        q_r0 = self.ctrl.q_rarm_cmd.copy()
        n = max(1, int(round(duration_s / self.ctrl_dt)))
        for k in range(1, n + 1):
            s = _smoothstep(k / n)
            self.ctrl.settle_gait(self.ctrl_dt, carrying=carrying)
            self.ctrl.set_arm_targets(
                (1.0 - s) * q_l0 + s * q_l_target,
                (1.0 - s) * q_r0 + s * q_r_target,
            )
            self._step_ctrl_once()

    def _interpolate_cartesian_bimanual(
        self,
        box_start: np.ndarray,
        yaw_start: float,
        lat_start: float,
        box_end: np.ndarray,
        yaw_end: float,
        lat_end: float,
        duration_s: float,
        palm_x_start: float = 0.0,
        palm_x_end: float = 0.0,
        monitor_carry: bool = False,
        expected_box_z_fn: Optional[Callable[[float], float]] = None,
        metrics: Optional[TrialMetrics] = None,
        carrying: bool = False,
        palm_tilt_start: float = 0.0,
        palm_tilt_end: float = 0.0,
        palm_z_start: float = 0.0,
        palm_z_end: float = 0.0,
        forearm_roll_start: float = 0.0,
        forearm_roll_end: float = 0.0,
    ) -> Tuple[bool, str]:
        """Smooth Cartesian dual-arm trajectory solved step-by-step via warm-started 6-DOF IK."""
        n = max(1, int(round(duration_s / self.ctrl_dt)))
        q_l_prev = self.ctrl.q_larm_cmd.copy()
        q_r_prev = self.ctrl.q_rarm_cmd.copy()
        dyaw = float(np.arctan2(np.sin(yaw_end - yaw_start), np.cos(yaw_end - yaw_start)))

        for k in range(1, n + 1):
            s = _smoothstep(k / n)
            self.ctrl.settle_gait(self.ctrl_dt, carrying=carrying)
            base_pose_7d = self.ctrl.get_base_pose_7d()
            bpos = (1.0 - s) * box_start + s * box_end
            byaw = yaw_start + s * dyaw
            lat = (1.0 - s) * lat_start + s * lat_end
            px = (1.0 - s) * palm_x_start + s * palm_x_end
            ptilt = (1.0 - s) * palm_tilt_start + s * palm_tilt_end
            pz = (1.0 - s) * palm_z_start + s * palm_z_end
            froll = (1.0 - s) * forearm_roll_start + s * forearm_roll_end

            q_l, q_r, _ = self.ik.solve_bimanual_box(
                base_pose_7d,
                bpos,
                byaw,
                float(self.box_size[1]),
                lateral_clearance=lat,
                q_init_left=q_l_prev,
                q_init_right=q_r_prev,
                palm_x_offset=px,
                palm_z_offset=pz,
                palm_tilt_pitch=ptilt,
                forearm_roll_rad=froll,
            )
            q_l_prev, q_r_prev = q_l, q_r
            self.ctrl.set_arm_targets(q_l, q_r)
            self._step_ctrl_once()

            if self.ctrl.is_fallen():
                return False, "Robot fell during bimanual manipulation"

            if monitor_carry:
                ok, reason = self._check_carry_integrity(
                    expected_z=float(bpos[2]) if expected_box_z_fn is None else expected_box_z_fn(s),
                    metrics=metrics,
                )
                if not ok:
                    return False, reason
        return True, "ok"

    def _move_base_waypoints(
        self,
        waypoints: List[np.ndarray],
        carrying: bool = False,
        look_target: Optional[np.ndarray] = None,
        expected_carry_z: Optional[float] = None,
        metrics: Optional[TrialMetrics] = None,
        max_time_per_wp: float = 20.0,
        final_pos_tol: float = 0.055,
        final_yaw_tol: float = 0.065,
    ) -> Tuple[bool, str]:
        for wp_idx, wp in enumerate(waypoints):
            is_final_wp = (wp_idx == len(waypoints) - 1)
            t_start = float(self.data.time)
            while True:
                if look_target is not None:
                    self.ctrl.look_at_world_point(look_target)
                reached = self.ctrl.step_base_toward(
                    wp,
                    self.ctrl_dt,
                    carrying=carrying,
                    pos_tol=final_pos_tol if is_final_wp else 0.22,
                    yaw_tol=final_yaw_tol if is_final_wp else 3.15,
                    settle_feet=is_final_wp,
                )
                self._step_ctrl_once()

                if self.ctrl.is_fallen():
                    return False, f"Robot fell navigating toward waypoint {np.round(wp, 2)}"

                if carrying and expected_carry_z is not None:
                    ok, reason = self._check_carry_integrity(expected_carry_z, metrics)
                    if not ok:
                        return False, reason
                if reached:
                    break
                if float(self.data.time) - t_start > max_time_per_wp:
                    return False, f"Timeout moving base to waypoint {np.round(wp, 2)}"
        return True, "ok"

    def _check_carry_integrity(self, expected_z: float, metrics: Optional[TrialMetrics]) -> Tuple[bool, str]:
        pos, _yaw, tilt = self._get_tote_pose_gt()
        if metrics is not None:
            metrics.max_carry_tilt_deg = max(metrics.max_carry_tilt_deg, tilt)

        drop_margin = float(self.vcfg["drop_z_margin"])
        max_tilt = float(self.vcfg["max_tilt_deg"])
        if pos[2] < expected_z - drop_margin:
            return False, f"Tote dropped during carry (z={pos[2]:.3f}m < expected {expected_z:.3f}m - {drop_margin:.2f}m)"
        if tilt > max_tilt:
            self._carry_tilt_exceed_ticks += 1
            if self._carry_tilt_exceed_ticks >= 5 or tilt > max_tilt + 8.0:
                return False, f"Tote tilted excessively during carry (tilt={tilt:.1f} deg > {max_tilt:.1f} deg)"
        else:
            self._carry_tilt_exceed_ticks = 0
        return True, "ok"

    def _set_state(self, new_state: TaskState, metrics: TrialMetrics) -> None:
        self.state = new_state
        metrics.state_history.append(new_state.value)

    # ---------- Full Task Execution ----------
    def run_episode(
        self,
        tote_init_pos: np.ndarray,
        tote_init_yaw: float,
        trial_id: int = 0,
        seed: int = 0,
        use_dual_camera_fusion: bool = True,
        inject_disturbance: bool = False,
        max_grasp_retries: int = 1,
        force_brace: bool = False,
    ) -> TrialMetrics:
        wall_t0 = time.perf_counter()
        metrics = TrialMetrics(
            trial_id=trial_id,
            seed=seed,
            init_box_pos=[round(float(x), 4) for x in tote_init_pos],
            init_box_yaw_deg=round(float(np.rad2deg(tote_init_yaw)), 2),
        )
        self.last_far_detection = None
        self.last_close_detection = None
        self.last_place_detection = None
        self.telemetry = []
        self._carry_tilt_exceed_ticks = 0

        # 1. INIT
        self._set_state(TaskState.INIT, metrics)
        mujoco.mj_resetData(self.model, self.data)
        self.ctrl.reset_robot_state()
        self._set_tote_pose_gt(np.asarray(tote_init_pos, dtype=float), float(tote_init_yaw))
        rack_center = np.array([self.cfg["rack"]["center_xy"][0], self.cfg["rack"]["center_xy"][1], 0.90])
        self.ctrl.look_at_world_point(rack_center)
        self._wait_sim(0.30)

        # 2. PERCEIVE_RACK (initial vision from HOME; gated on calm double-support optical window)
        self._set_state(TaskState.PERCEIVE_RACK, metrics)
        wait_for_optical_window(self.ctrl, self._step_ctrl_once, self.ctrl_dt, carrying=False, max_wait_s=0.45)
        base_pose = self.ctrl.get_base_pose()
        if use_dual_camera_fusion:
            det_far = self.detector.detect_fused(
                self.data,
                self.cfg["perception"]["primary_camera"],
                self.cfg["perception"]["aux_camera"],
                robot_xy=base_pose[:2],
                draw_debug=True,
            )
        else:
            det_far = self.detector.detect(
                self.data, self.cfg["perception"]["primary_camera"], robot_xy=base_pose[:2], draw_debug=True
            )
            if not det_far.success:
                det_far = self.detector.detect(
                    self.data, self.cfg["perception"]["aux_camera"], robot_xy=base_pose[:2], draw_debug=True
                )
        self.last_far_detection = det_far
        if not det_far.success:
            return self._fail(metrics, "perception", f"Initial detection failed: {det_far.reason}", wall_t0)

        # 3. PLAN_STANCE
        self._set_state(TaskState.PLAN_STANCE, metrics)
        rack_stance = self.planner.plan_rack_stance(det_far.center_world, det_far.yaw)

        # 4. APPROACH_RACK (walk to pre-rack stance 0.28m back with natural arm swing, raise arms, then step in)
        self._set_state(TaskState.APPROACH_RACK, metrics)
        pre_rack_stance = rack_stance.copy()
        pre_rack_stance[:2] -= 0.28 * np.array([np.cos(rack_stance[2]), np.sin(rack_stance[2])])
        self.ctrl.arm_swing_enabled = True
        ok, reason = self._move_base_waypoints(
            [pre_rack_stance], carrying=False, look_target=det_far.center_world,
            final_pos_tol=0.11, final_yaw_tol=0.15,
        )
        self.ctrl.arm_swing_enabled = False
        if not ok:
            return self._fail(metrics, "approach", reason, wall_t0)
        # Raise both arms safely above the 0.82m shelf deck while still clear of the rack
        self._interpolate_arms(LEFT_ARM_READY, RIGHT_ARM_READY, duration_s=0.65)
        ok, reason = self._move_base_waypoints(
            [rack_stance], carrying=False, look_target=det_far.center_world,
            final_pos_tol=0.09, final_yaw_tol=0.11,
        )
        if not ok:
            return self._fail(metrics, "approach", reason, wall_t0)
        self._wait_sim(0.20)

        # 5. RE_PERCEIVE_CLOSE (close-range head RGB-D refinement locked to double-support window)
        self._set_state(TaskState.RE_PERCEIVE_CLOSE, metrics)
        self.ctrl.look_at_world_point(det_far.center_world)
        wait_for_optical_window(self.ctrl, self._step_ctrl_once, self.ctrl_dt, carrying=False, max_wait_s=0.55)
        base_pose = self.ctrl.get_base_pose()
        det_close = self.detector.detect(
            self.data, self.cfg["perception"]["primary_camera"], robot_xy=base_pose[:2], draw_debug=True
        )
        if not det_close.success:
            det_close = self.detector.detect(
                self.data, self.cfg["perception"]["aux_camera"], robot_xy=base_pose[:2], draw_debug=True
            )
        self.last_close_detection = det_close
        if not det_close.success:
            return self._fail(metrics, "perception", f"Close-range detection failed: {det_close.reason}", wall_t0)

        # Log perception metrics against ground truth (evaluation ONLY)
        gt_pos, gt_yaw, _ = self._get_tote_pose_gt()
        metrics.perceived_box_pos = [round(float(x), 4) for x in det_close.center_world]
        metrics.perceived_box_yaw_deg = round(float(np.rad2deg(det_close.yaw)), 2)
        metrics.perception_pos_err_mm = round(float(np.linalg.norm(det_close.center_world - gt_pos) * 1000.0), 2)
        metrics.perception_yaw_err_deg = round(_angle_diff_deg(det_close.yaw, gt_yaw), 2)
        metrics.perception_ok = True

        # Object-centric visual servo check: refine stance only if tote lies outside 7-DOF bimanual IK envelope
        in_env, _ = ObjectCentricVisualServo.is_in_rack_ik_envelope(
            base_pose, det_close.center_world, det_close.yaw
        )
        refined_stance = self.planner.plan_rack_stance(det_close.center_world, det_close.yaw)
        if not in_env:
            ok, reason = self._move_base_waypoints([refined_stance], carrying=False, look_target=det_close.center_world)
            if not ok:
                return self._fail(metrics, "approach", reason, wall_t0)
            self._wait_sim(0.15)
            rack_stance = refined_stance

        box_est_pos = det_close.center_world.copy()
        box_est_yaw = float(det_close.yaw)

        # 6-8. PRE_GRASP -> GRASP_CLOSE -> LIFT_BOX (mass-conditioned pre-computed grip force + RECOVER_REGRASP)
        box_mass_kg = float(self.model.body_mass[self.tote_body_id])
        grip_plan = self.ctrl.contact_planner.compute_plan(
            box_mass_kg,
            self.box_size,
            force_mode=CarryContactMode.CHEST_BRACE_CRADLE if force_brace else None,
        )
        pre_clr = float(self.pcfg["pre_grasp_clearance"])
        squeeze_pen = max(float(self.pcfg["squeeze_penetration"]), float(grip_plan.squeeze_pen_m))
        grasp_z_offset = 0.012  # 1.2 cm above box center so palms clear shelf deck cleanly
        lift_h = float(self.pcfg["lift_height"])
        disturbance_injected = False
        lifted_pos = box_est_pos + np.array([0.0, 0.0, grasp_z_offset + lift_h])
        gt_pos_lift = tote_init_pos.copy()

        for attempt in range(max_grasp_retries + 1):
            curr_squeeze = squeeze_pen + (0.008 * attempt)  # Adaptive extra squeeze on retry

            # 6. PRE_GRASP
            self._set_state(TaskState.PRE_GRASP, metrics)
            base_pose_7d = self.ctrl.get_base_pose_7d()
            q_l_pre, q_r_pre, _ = self.ik.solve_bimanual_box(
                base_pose_7d, box_est_pos, box_est_yaw, float(self.box_size[1]),
                lateral_clearance=pre_clr, palm_x_offset=0.0, palm_z_offset=grasp_z_offset,
                q_init_left=self.ctrl.q_larm_cmd, q_init_right=self.ctrl.q_rarm_cmd,
            )
            self._interpolate_arms(q_l_pre, q_r_pre, duration_s=0.75)

            # Optional external disturbance injection on attempt 0 to demonstrate failure recovery
            if inject_disturbance and not disturbance_injected and attempt == 0:
                disturbance_injected = True
                cur_bpos, cur_byaw, _ = self._get_tote_pose_gt()
                # Shift box out of current grasp span (-22cm sideways) so attempt 0 misses cleanly
                shift_dir = -1.0 if cur_bpos[1] >= 0.0 else 1.0
                bumped_pos = cur_bpos + np.array([0.01, shift_dir * 0.22, 0.0])
                bumped_pos[1] = float(np.clip(bumped_pos[1], -0.26, 0.26))
                self._set_tote_pose_gt(bumped_pos, cur_byaw - shift_dir * np.deg2rad(16.0))
                self._wait_sim(0.15)

            # 7. GRASP_CLOSE (symmetric inward palm clamp + pre-computed feed-forward grip force)
            self._set_state(TaskState.GRASP_CLOSE, metrics)
            self.ctrl.set_grip_plan(grip_plan, enable_inwalk_regrasp=True)
            grasp_ref_pos = box_est_pos + np.array([0.0, 0.0, grasp_z_offset])
            self._interpolate_cartesian_bimanual(
                grasp_ref_pos, box_est_yaw, pre_clr,
                grasp_ref_pos, box_est_yaw, -curr_squeeze,
                duration_s=0.75, carrying=True,
            )
            self._wait_sim(0.25, carrying=True)

            if self.ctrl.use_grasp_assist:
                self.ctrl.set_grasp_assist(True)
                self._wait_sim(0.05, carrying=True)

            # 8. LIFT_BOX (lift ~13-14 cm off shelf, spec: 10-15 cm)
            self._set_state(TaskState.LIFT_BOX, metrics)
            lifted_pos = grasp_ref_pos + np.array([0.0, 0.0, lift_h])
            self._interpolate_cartesian_bimanual(
                grasp_ref_pos, box_est_yaw, -curr_squeeze,
                lifted_pos, box_est_yaw, -curr_squeeze,
                duration_s=1.00, carrying=True,
            )
            self._wait_sim(0.30, carrying=True)

            # Verify lift succeeded (box lifted >= 7.5 cm off shelf and not tilted)
            gt_pos_lift, _gt_yaw_lift, gt_tilt_lift = self._get_tote_pose_gt()
            actual_lift = float(gt_pos_lift[2] - float(self.cfg["rack"]["upper_shelf_z"]) - 0.5 * float(self.box_size[2]))
            if actual_lift >= 0.075 and gt_tilt_lift <= float(self.vcfg["max_tilt_deg"]):
                metrics.grasp_ok = True
                if attempt > 0:
                    metrics.recovery_succeeded = True
                squeeze_pen = curr_squeeze
                break

            # Grasp/lift failed -> attempt closed-loop RECOVER_REGRASP if retries remain
            if attempt < max_grasp_retries:
                metrics.recovery_attempts += 1
                self._set_state(TaskState.RECOVER_REGRASP, metrics)
                if self.ctrl.use_grasp_assist:
                    self.ctrl.set_grasp_assist(False)
                # Open arms wide and raise to high-ready clearance
                self._interpolate_arms(LEFT_ARM_READY, RIGHT_ARM_READY, duration_s=0.65)
                # Re-perceive the shifted box on the shelf using head RGB-D
                self.ctrl.look_at_world_point(rack_center)
                self._wait_sim(0.30)
                base_pose = self.ctrl.get_base_pose()
                det_rec = self.detector.detect_fused(
                    self.data,
                    self.cfg["perception"]["primary_camera"],
                    self.cfg["perception"]["aux_camera"],
                    robot_xy=base_pose[:2],
                    draw_debug=True,
                )
                if not det_rec.success:
                    return self._fail(metrics, "grasp", f"Recovery perception failed: {det_rec.reason}", wall_t0)
                self.last_close_detection = det_rec
                box_est_pos = det_rec.center_world.copy()
                box_est_yaw = float(det_rec.yaw)
                # Re-plan and align rack stance to the shifted box pose
                rack_stance = self.planner.plan_rack_stance(box_est_pos, box_est_yaw)
                self._move_base_waypoints([rack_stance], carrying=False, look_target=box_est_pos)
                self._wait_sim(0.20)
            else:
                return self._fail(
                    metrics,
                    "grasp",
                    f"Lift verification failed after {attempt + 1} attempts (lifted {actual_lift*100:.1f}cm, tilt={gt_tilt_lift:.1f}deg)",
                    wall_t0,
                )
        carry_expected_z = float(gt_pos_lift[2])
        # Capture the lifted box pose in robot base frame BEFORE stepping back from rack
        lift_base = self.ctrl.get_base_pose()
        box_rel_in_base = rot_z(lift_base[2]).T @ (
            lifted_pos - np.array([lift_base[0], lift_base[1], 0.0])
        )
        box_yaw_rel_in_base = float(np.arctan2(
            np.sin(box_est_yaw - lift_base[2]),
            np.cos(box_est_yaw - lift_base[2]),
        ))

        # 9. RETREAT_FROM_RACK
        self._set_state(TaskState.RETREAT_FROM_RACK, metrics)
        retreat_pose = self.planner.plan_rack_retreat_pose(rack_stance)
        ok, reason = self._move_base_waypoints(
            [retreat_pose], carrying=True, expected_carry_z=carry_expected_z, metrics=metrics,
            final_pos_tol=0.22, final_yaw_tol=0.35,
        )
        if not ok:
            return self._fail(metrics, "carry", reason, wall_t0)

        # Normalize carried box smoothly into planned carry pose (suspended fast vs chest-brace multi-contact)
        base_now = self.ctrl.get_base_pose()
        R_base = rot_z(base_now[2])
        standoff_carry = float(grip_plan.carry_x_rel_m)
        carry_cmd_z = float(lifted_pos[2])
        target_rel = np.array([standoff_carry, 0.0, carry_cmd_z])
        carry_world_target = np.array([base_now[0], base_now[1], 0.0]) + R_base @ target_rel
        curr_world_box = np.array([base_now[0], base_now[1], 0.0]) + R_base @ box_rel_in_base
        curr_world_yaw = float(base_now[2] + box_yaw_rel_in_base)
        ok, reason = self._interpolate_cartesian_bimanual(
            curr_world_box, curr_world_yaw, -squeeze_pen,
            carry_world_target, base_now[2], -squeeze_pen,
            duration_s=0.70, monitor_carry=True,
            expected_box_z_fn=lambda _s: carry_expected_z,
            metrics=metrics,
            carrying=True,
            palm_z_start=0.0,
            palm_z_end=float(grip_plan.palm_z_offset_m),
            forearm_roll_start=0.0,
            forearm_roll_end=float(grip_plan.forearm_roll_rad),
        )
        if not ok:
            self.ctrl.set_grip_plan(None)
            return self._fail(metrics, "carry", reason, wall_t0)

        # 10. CARRY_TO_TABLE (enable world-IMU gimbal carry stabilization + navigate corridor)
        self._set_state(TaskState.CARRY_TO_TABLE, metrics)
        self.ctrl.set_carry_gimbal(
            True,
            ik=self.ik,
            box_rel_pos=target_rel,
            box_width_y=float(self.box_size[1]),
            base_squeeze=squeeze_pen,
        )
        corridor_wps = self.planner.plan_corridor_to_workbench(self.ctrl.get_base_pose())
        place_center = np.array(self.wcfg["place_zone_center"], dtype=float)
        try:
            ok, reason = self._move_base_waypoints(
                corridor_wps,
                carrying=True,
                look_target=place_center,
                expected_carry_z=carry_expected_z,
                metrics=metrics,
                max_time_per_wp=28.0,
                final_pos_tol=0.13,
                final_yaw_tol=0.13,
            )
        finally:
            self.ctrl.set_carry_gimbal(False)
        if not ok:
            return self._fail(metrics, "carry", reason, wall_t0)
        metrics.carry_ok = True

        # 11. ALIGN_AND_PLACE (visual servo check to green CHECK_POSITION pad & gentle placement)
        self._set_state(TaskState.ALIGN_AND_PLACE, metrics)
        wait_for_optical_window(self.ctrl, self._step_ctrl_once, self.ctrl_dt, carrying=True, max_wait_s=0.45)
        wb_base = self.ctrl.get_base_pose()
        place_yaw = float(self.wcfg["place_zone_yaw"])
        zone_ok, zone_pos_vis, zone_yaw_vis = self.detector.detect_place_zone_visual(
            self.data,
            "global_camera",
            workbench_top_z=float(self.wcfg["top_z"]),
            approach_yaw_hint=place_yaw,
        )
        zone_use = zone_ok and (np.linalg.norm(zone_pos_vis[:2] - place_center[:2]) <= 0.045)
        target_zone_pos = zone_pos_vis if zone_use else place_center
        target_zone_yaw = zone_yaw_vis if zone_use else place_yaw
        wb_in_env, _ = ObjectCentricVisualServo.is_in_workbench_ik_envelope(
            wb_base, target_zone_pos, target_zone_yaw
        )
        if not wb_in_env:
            wb_servo = ObjectCentricVisualServo.desired_stand_pose_for_object(
                target_zone_pos, target_zone_yaw, standoff=0.42
            )
            wb_servo[1] = max(float(wb_servo[1]), float(self.wcfg["front_y"]) + 0.19)
            ok, reason = self._move_base_waypoints(
                [wb_servo], carrying=True, look_target=target_zone_pos,
                expected_carry_z=carry_expected_z, metrics=metrics,
                max_time_per_wp=10.0, final_pos_tol=0.11, final_yaw_tol=0.13,
            )
            if not ok:
                return self._fail(metrics, "place", reason, wall_t0)
            wb_base = self.ctrl.get_base_pose()
        box_place_z = float(self.wcfg["top_z"]) + 0.5 * float(self.box_size[2]) + 0.032
        hover_pos = np.array([
            target_zone_pos[0],
            target_zone_pos[1],
            box_place_z + float(self.pcfg["place_hover_height"]),
        ])
        place_pos = np.array([target_zone_pos[0], target_zone_pos[1], box_place_z])

        # Move carried box smoothly from current carry pose to hover directly above CHECK_POSITION
        curr_box_world = np.array([wb_base[0], wb_base[1], 0.0]) + rot_z(wb_base[2]) @ target_rel
        ok, reason = self._interpolate_cartesian_bimanual(
            curr_box_world, wb_base[2], -squeeze_pen,
            hover_pos, place_yaw, -squeeze_pen,
            duration_s=0.90, monitor_carry=True,
            expected_box_z_fn=lambda s: (1.0 - s) * carry_expected_z + s * (float(hover_pos[2]) - 0.025),
            metrics=metrics,
            carrying=True,
            palm_z_start=float(grip_plan.palm_z_offset_m),
            palm_z_end=0.0,
            forearm_roll_start=float(grip_plan.forearm_roll_rad),
            forearm_roll_end=0.0,
        )
        if not ok:
            self.ctrl.set_grip_plan(None)
            return self._fail(metrics, "place", reason, wall_t0)

        # Lower gently to 1.6 cm above CHECK_POSITION (prevents table-impact recoil on free-base legs)
        ok, reason = self._interpolate_cartesian_bimanual(
            hover_pos, place_yaw, -squeeze_pen,
            place_pos, place_yaw, -squeeze_pen,
            duration_s=0.90, carrying=True,
        )
        if not ok:
            return self._fail(metrics, "place", reason, wall_t0)
        self._wait_sim(0.10, carrying=True)

        # 12. RELEASE_AND_RETREAT
        self._set_state(TaskState.RELEASE_AND_RETREAT, metrics)
        self.ctrl.set_grip_plan(None)
        if self.ctrl.use_grasp_assist:
            self.ctrl.set_grasp_assist(False)

        # Open palms symmetrically outward
        self._interpolate_cartesian_bimanual(
            place_pos, place_yaw, -squeeze_pen,
            place_pos + np.array([0, 0, 0.02]), place_yaw, pre_clr,
            duration_s=0.60,
        )
        # Lift arms to high-ready pose cleanly above workbench before stepping back
        self._interpolate_arms(LEFT_ARM_READY, RIGHT_ARM_READY, duration_s=0.55)
        # Step back from workbench with empty hands cleanly (carrying=False uses stable walk_bwd without missing box forces)
        wb_retreat = self.planner.plan_workbench_retreat_pose(wb_base)
        ok, reason = self._move_base_waypoints(
            [wb_retreat], carrying=False, look_target=place_center,
            final_pos_tol=0.18, final_yaw_tol=0.35,
        )
        if not ok:
            return self._fail(metrics, "release_retreat", reason, wall_t0)
        self._wait_sim(0.35, carrying=False)
        # Return arms smoothly to safe neutral posture once settled clear of workbench
        self._interpolate_arms(LEFT_ARM_SAFE, RIGHT_ARM_SAFE, duration_s=1.10)
        self._wait_sim(0.35)

        # 12b. VISUAL_PLACE_CHECK (optical-window RGB-D verification that tote landed inside CHECK_POSITION)
        self._set_state(TaskState.VISUAL_PLACE_CHECK, metrics)
        self.ctrl.look_at_world_point(place_center + np.array([0.0, 0.0, 0.08]))
        wait_for_optical_window(self.ctrl, self._step_ctrl_once, self.ctrl_dt, carrying=False, max_wait_s=0.45)
        v_ok, v_det, v_err = self.detector.verify_placement_visual(
            self.data,
            self.cfg["perception"]["primary_camera"],
            robot_xy=self.ctrl.get_base_pose()[:2],
            place_zone_center=place_center,
            workbench_top_z=float(self.wcfg["top_z"]),
            pos_tol_m=float(self.vcfg["place_pos_tol_m"]) + 0.02,
            draw_debug=True,
        )
        self.last_place_detection = v_det
        metrics.visual_place_check_ok = bool(v_ok)
        if v_err >= 0:
            metrics.visual_place_xy_err_mm = round(v_err * 1000.0, 2)

        # 13. RETURN_HOME
        self._set_state(TaskState.RETURN_HOME, metrics)
        home_wps = self.planner.plan_return_home(self.ctrl.get_base_pose())
        self.ctrl.set_head_angles(0.0, 0.05)
        self.ctrl.arm_swing_enabled = True
        ok, reason = self._move_base_waypoints(
            home_wps, carrying=False, max_time_per_wp=30.0,
            final_pos_tol=0.14, final_yaw_tol=0.18,
        )
        self.ctrl.arm_swing_enabled = False
        if not ok:
            return self._fail(metrics, "return_home", reason, wall_t0)
        self._wait_sim(0.30)
        metrics.return_home_ok = True

        # Final Placement Verification
        f_pos, f_yaw, f_tilt = self._get_tote_pose_gt()
        xy_err = float(np.linalg.norm(f_pos[:2] - place_center[:2]))
        # Box is 180-deg symmetric about Z, so compare yaw mod pi
        yaw_err = min(_angle_diff_deg(f_yaw, place_yaw), _angle_diff_deg(f_yaw, place_yaw + np.pi))
        expected_place_z = float(self.wcfg["top_z"]) + 0.5 * float(self.box_size[2])

        metrics.final_box_pos = [round(float(x), 4) for x in f_pos]
        metrics.final_box_yaw_deg = round(float(np.rad2deg(f_yaw)), 2)
        metrics.place_xy_err_mm = round(xy_err * 1000.0, 2)
        metrics.place_yaw_err_deg = round(yaw_err, 2)
        metrics.place_tilt_deg = round(f_tilt, 2)

        place_ok = (
            abs(f_pos[2] - expected_place_z) <= 0.035
            and xy_err <= float(self.vcfg["place_pos_tol_m"])
            and yaw_err <= float(self.vcfg["place_yaw_tol_deg"])
            and f_tilt <= float(self.vcfg["max_tilt_deg"])
        )
        metrics.place_ok = place_ok
        if not place_ok:
            return self._fail(
                metrics,
                "place",
                f"Placement check failed: xy_err={xy_err*1000:.1f}mm, z={f_pos[2]:.3f}m, "
                f"yaw_err={yaw_err:.1f}deg, tilt={f_tilt:.1f}deg",
                wall_t0,
            )

        metrics.overall_success = True
        metrics.sim_time_s = round(float(self.data.time), 2)
        metrics.wall_time_s = round(time.perf_counter() - wall_t0, 2)
        self._set_state(TaskState.DONE, metrics)
        if self.step_callback is not None:
            self.step_callback(self.state, float(self.data.time))
        return metrics

    def _fail(self, metrics: TrialMetrics, stage: str, reason: str, wall_t0: float) -> TrialMetrics:
        self._set_state(TaskState.FAILED, metrics)
        metrics.failure_stage = stage
        metrics.failure_reason = reason
        metrics.overall_success = False
        metrics.sim_time_s = round(float(self.data.time), 2)
        metrics.wall_time_s = round(time.perf_counter() - wall_t0, 2)
        if self.step_callback is not None:
            self.step_callback(self.state, float(self.data.time))
        return metrics
