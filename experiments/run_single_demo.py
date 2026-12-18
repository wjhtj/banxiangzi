#!/usr/bin/env python3
"""Run a single Project A Kuavo tote-carrying demonstration.

Usage:
  # Interactive MuJoCo 3D viewer (real-time playback):
  python experiments/run_single_demo.py --viewer

  # Headless MP4 demo video with Picture-in-Picture head RGB-D view & FSM HUD:
  python experiments/run_single_demo.py --record experiments/results/demo_project_a.mp4

  # Custom box perturbation:
  python experiments/run_single_demo.py --viewer --x 1.58 --y 0.10 --yaw-deg 14
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np
import yaml
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from control import DualArmIK, WholeBodyController
from perception import ToteDetector
from planning import ProjectATaskFSM, StancePlanner, TaskState


def sample_perturbed_pose(cfg: dict, seed: int) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    nom = cfg["tote"]["nominal_pose"]
    tcfg = cfg["trials"]
    dx = float(rng.uniform(*tcfg["perturb_x"]))
    dy = float(rng.uniform(*tcfg["perturb_y"]))
    dyaw_deg = float(rng.uniform(*tcfg["perturb_yaw_deg"]))
    pos = np.array([nom[0] + dx, nom[1] + dy, nom[2]], dtype=float)
    yaw = float(nom[3] + np.deg2rad(dyaw_deg))
    return pos, yaw


def compose_hud_frame(
    main_rgb: np.ndarray,
    global_rgb: np.ndarray,
    head_rgb: np.ndarray,
    state: TaskState,
    sim_t: float,
    fsm: ProjectATaskFSM,
    grasp_mode: str,
) -> np.ndarray:
    """Compose a 1280x720 3-view HUD:
    - Left  (800x720): overview_camera + state telemetry & detected grasp bar
    - Top-R (480x360): global_camera overhead monitor (live boundary, robot heading, CHECK_POSITION)
    - Bot-R (480x360): head_camera RGB-D view (OBB wireframe & L/R grasp points)
    """
    canvas = np.full((720, 1280, 3), 20, dtype=np.uint8)

    # Left Main Panel (800x720)
    left = main_rgb.copy()
    H, W = left.shape[:2]

    # Top-left HUD card
    cv2.rectangle(left, (12, 12), (495, 138), (20, 24, 32), -1)
    cv2.rectangle(left, (12, 12), (495, 138), (75, 130, 210), 2)
    cv2.putText(
        left,
        "Project A: Kuavo 4 Pro Tote Carrying",
        (24, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (240, 245, 255),
        2,
        cv2.LINE_AA,
    )
    state_color = (100, 255, 140) if state == TaskState.DONE else (
        (255, 90, 90) if state == TaskState.FAILED else (
            (255, 150, 40) if state == TaskState.RECOVER_REGRASP else (255, 220, 80)
        )
    )
    cv2.putText(
        left,
        f"State: {state.value}",
        (24, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        state_color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        left,
        f"Sim Time: {sim_t:5.2f} s  |  Mode: {grasp_mode}",
        (24, 96),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (200, 210, 225),
        1,
        cv2.LINE_AA,
    )
    lstate = fsm.ctrl.get_locomotion_state()
    feet_tag = f"L:{int(lstate.l_contact)} R:{int(lstate.r_contact)}"
    dsp_tag = "LOCK" if (lstate.l_contact and lstate.r_contact) else "SWING"
    gimbal_tag = "ON" if fsm.ctrl._gimbal_active else "OFF"
    touch = fsm.ctrl.get_multicontact_touch()
    gp = fsm.ctrl._grip_plan
    mass_v = gp.mass_kg if gp is not None else float(fsm.model.body_mass[fsm.tote_body_id])
    mode_tag = ("BRACE" if gp.mode.value == "CHEST_BRACE_CRADLE" else "FAST") if gp is not None else "FREE"
    fn_cmd = gp.f_normal_palm_n if gp is not None else 0.0
    w_pct = min(999.0, 100.0 * fsm.ctrl.get_wrist_torque_util())
    rg_cnt = fsm.ctrl.regrasp_ctrl.regrasp_count
    cv2.putText(
        left,
        f"I-BFM S^63 | {lstate.active_skill} [{feet_tag}] | TTLA:{lstate.ttla_angle_deg:4.1f}d | GIMBAL:{gimbal_tag} | DSP:{dsp_tag}",
        (24, 122),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (140, 230, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        left,
        f"MASS:{mass_v:.1f}kg | {mode_tag} | FN:{fn_cmd:.0f}N | WRIST:{w_pct:.0f}% | CHEST:{touch['chest']:.0f}N | REGRASP:{rg_cnt}",
        (24, 144),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.39,
        (165, 245, 195),
        1,
        cv2.LINE_AA,
    )

    # Bottom bar with detected pose info once available
    det = fsm.last_close_detection or fsm.last_far_detection
    if det is not None and det.success:
        cv2.rectangle(left, (12, H - 42), (W - 12, H - 10), (20, 24, 32), -1)
        c = det.center_world
        info = (
            f"RGB-D Tote: ({c[0]:.3f},{c[1]:.3f},{c[2]:.3f})m "
            f"yaw={np.rad2deg(det.yaw):+.1f}d | "
            f"L=({det.left_grasp_world[0]:.2f},{det.left_grasp_world[1]:.2f}) "
            f"R=({det.right_grasp_world[0]:.2f},{det.right_grasp_world[1]:.2f})"
        )
        cv2.putText(
            left,
            info,
            (20, H - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (130, 255, 175),
            1,
            cv2.LINE_AA,
        )
    canvas[0:720, 0:800] = left

    # Top-Right Panel (480x360): Global Overhead Workcell Camera
    top_r = cv2.resize(global_rgb, (480, 360), interpolation=cv2.INTER_AREA)
    cv2.rectangle(top_r, (0, 334), (480, 360), (22, 26, 34), -1)
    cv2.putText(
        top_r,
        "Global Overhead Workcell Camera",
        (10, 353),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (160, 240, 200),
        1,
        cv2.LINE_AA,
    )
    canvas[0:360, 800:1280] = top_r

    # Bottom-Right Panel (480x360): Kuavo Head RGB-D View
    bot_r = cv2.resize(head_rgb, (480, 360), interpolation=cv2.INTER_AREA)
    cv2.rectangle(bot_r, (0, 334), (480, 360), (22, 26, 34), -1)
    cv2.putText(
        bot_r,
        "Kuavo Head RGB-D Camera",
        (10, 353),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (180, 230, 255),
        1,
        cv2.LINE_AA,
    )
    canvas[360:720, 800:1280] = bot_r

    # Clean divider lines between panels
    cv2.line(canvas, (800, 0), (800, 720), (65, 85, 120), 2)
    cv2.line(canvas, (800, 360), (1280, 360), (65, 85, 120), 2)
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single Project A Kuavo tote-carrying demo.")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "config" / "project_a.yaml"))
    parser.add_argument("--viewer", action="store_true", help="Open interactive MuJoCo 3D viewer.")
    parser.add_argument("--record", type=str, default="", help="Save MP4 demo video to this path.")
    parser.add_argument("--keyframes-dir", type=str, default="", help="Save stage keyframe PNGs to this dir.")
    parser.add_argument("--seed", type=int, default=-1, help="Perturbation seed (>=0). Default -1 uses nominal pose.")
    parser.add_argument("--x", type=float, default=None, help="Override tote initial X (m).")
    parser.add_argument("--y", type=float, default=None, help="Override tote initial Y (m).")
    parser.add_argument("--yaw-deg", type=float, default=None, help="Override tote initial yaw (deg).")
    parser.add_argument("--grasp-assist", action="store_true", help="Enable optional weld grasp assist.")
    parser.add_argument("--demo-recovery", action="store_true", help="Inject mid-grasp shelf bump to demonstrate closed-loop RECOVER_REGRASP.")
    parser.add_argument("--box-mass", type=float, default=None, help="Override tote box mass (kg) with scaled inertia.")
    parser.add_argument("--force-brace", action="store_true", help="Force whole-body CHEST_BRACE_CRADLE multi-contact mode.")
    parser.add_argument("--realtime-factor", type=float, default=1.0, help="Viewer speed multiplier.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.grasp_assist:
        cfg["robot"]["use_grasp_assist"] = True

    scene_path = str(PROJECT_ROOT / cfg["scene"]["xml_path"])
    model = mujoco.MjModel.from_xml_path(scene_path)
    if args.box_mass is not None and args.box_mass > 0:
        tbid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tote_box")
        orig_m = float(model.body_mass[tbid])
        model.body_mass[tbid] = float(args.box_mass)
        model.body_inertia[tbid] *= float(args.box_mass) / max(orig_m, 1e-3)
    data = mujoco.MjData(model)

    detector = ToteDetector(model, cfg)
    controller = WholeBodyController(model, data, cfg)
    ik = DualArmIK(model)
    planner = StancePlanner(cfg)

    if args.seed >= 0:
        tote_pos, tote_yaw = sample_perturbed_pose(cfg, args.seed)
    else:
        nom = cfg["tote"]["nominal_pose"]
        tote_pos = np.array(nom[:3], dtype=float)
        tote_yaw = float(nom[3])
    if args.x is not None:
        tote_pos[0] = args.x
    if args.y is not None:
        tote_pos[1] = args.y
    if args.yaw_deg is not None:
        tote_yaw = float(np.deg2rad(args.yaw_deg))

    grasp_mode = "Grasp-Assist" if cfg["robot"]["use_grasp_assist"] else "Pure-Physics"
    fps = int(cfg["scene"]["render_fps"])
    frame_interval = 1.0 / fps
    last_frame_t = [-1.0]
    frames = []

    main_renderer = mujoco.Renderer(model, height=720, width=800) if (args.record or args.keyframes_dir) else None
    pip_renderer = mujoco.Renderer(model, height=360, width=480) if (args.record or args.keyframes_dir) else None

    if args.keyframes_dir:
        os.makedirs(args.keyframes_dir, exist_ok=True)
    saved_kf = set()
    kf_targets = {
        TaskState.INIT,
        TaskState.APPROACH_RACK,
        TaskState.PRE_GRASP,
        TaskState.GRASP_CLOSE,
        TaskState.LIFT_BOX,
        TaskState.RECOVER_REGRASP,
        TaskState.CARRY_TO_TABLE,
        TaskState.ALIGN_AND_PLACE,
        TaskState.RELEASE_AND_RETREAT,
        TaskState.VISUAL_PLACE_CHECK,
        TaskState.DONE,
    }

    viewer_handle = [None]
    ctrl_dt = float(cfg["scene"]["sim_dt"]) * int(cfg["scene"]["control_substeps"])

    fsm_ref = [None]

    def step_cb(state: TaskState, sim_t: float) -> None:
        if viewer_handle[0] is not None:
            viewer_handle[0].sync()
            if args.realtime_factor > 0:
                time.sleep(ctrl_dt / args.realtime_factor)

        need_record = bool(args.record) and (sim_t - last_frame_t[0] >= frame_interval or state in (TaskState.DONE, TaskState.FAILED))
        need_kf = bool(args.keyframes_dir) and (state in kf_targets) and (state not in saved_kf)

        if (need_record or need_kf) and main_renderer is not None and pip_renderer is not None:
            main_renderer.update_scene(data, camera="overview_camera")
            main_rgb = main_renderer.render()

            # Show perception debug overlay in Head RGB-D panel during perception / visual verification states
            fsm = fsm_ref[0]
            if state in (TaskState.PERCEIVE_RACK, TaskState.PLAN_STANCE) and fsm.last_far_detection and fsm.last_far_detection.debug_rgb is not None:
                head_rgb = fsm.last_far_detection.debug_rgb
            elif state in (TaskState.RE_PERCEIVE_CLOSE, TaskState.PRE_GRASP, TaskState.RECOVER_REGRASP) and fsm.last_close_detection and fsm.last_close_detection.debug_rgb is not None:
                head_rgb = fsm.last_close_detection.debug_rgb
            elif state == TaskState.VISUAL_PLACE_CHECK and fsm.last_place_detection and fsm.last_place_detection.debug_rgb is not None:
                head_rgb = fsm.last_place_detection.debug_rgb
            else:
                pip_renderer.update_scene(data, camera="head_camera")
                head_rgb = pip_renderer.render()

            # Render live Global Overhead Workcell Monitor with tote boundary & CHECK_POSITION
            det_ref = fsm.last_close_detection or fsm.last_far_detection
            place_center = np.array(cfg["workbench"]["place_zone_center"], dtype=float)
            global_rgb = detector.render_global_monitor(
                data,
                controller.get_base_pose(),
                det_tote=det_ref,
                place_center=place_center,
            )

            composed = compose_hud_frame(main_rgb, global_rgb, head_rgb, state, sim_t, fsm, grasp_mode)
            if need_record:
                last_frame_t[0] = sim_t
                frames.append(composed)
            if need_kf:
                saved_kf.add(state)
                idx = len(saved_kf)
                Image.fromarray(composed).save(os.path.join(args.keyframes_dir, f"{idx:02d}_{state.value}.png"))

    fsm = ProjectATaskFSM(model, data, cfg, detector, controller, ik, planner, step_callback=step_cb)
    fsm_ref[0] = fsm

    print(f"[Project A Demo] Tote init pos={np.round(tote_pos, 3)}, yaw={np.rad2deg(tote_yaw):+.1f} deg, mode={grasp_mode}")
    if args.viewer:
        from mujoco import viewer as mj_viewer
        with mj_viewer.launch_passive(model, data) as viewer:
            viewer.cam.azimuth = 132.0
            viewer.cam.elevation = -24.0
            viewer.cam.distance = 3.4
            viewer.cam.lookat[:] = [0.65, -0.55, 0.85]
            viewer_handle[0] = viewer
            metrics = fsm.run_episode(
                tote_pos, tote_yaw, trial_id=0, seed=max(args.seed, 0),
                inject_disturbance=args.demo_recovery, force_brace=args.force_brace,
            )
            print("[Project A Demo] Finished. Press ESC or close window to exit.")
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.05)
    else:
        metrics = fsm.run_episode(
            tote_pos, tote_yaw, trial_id=0, seed=max(args.seed, 0),
            inject_disturbance=args.demo_recovery, force_brace=args.force_brace,
        )

    if args.record and frames:
        out_path = Path(args.record)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # Hold final frame for 1.5s so viewers can inspect the completed placement
        frames.extend([frames[-1]] * int(fps * 1.5))
        saved_h264 = False
        try:
            import imageio.v2 as iio
            import imageio_ffmpeg  # noqa: F401
            with iio.get_writer(
                str(out_path),
                fps=fps,
                codec="libx264",
                pixelformat="yuv420p",
                quality=8,
                output_params=["-profile:v", "main", "-movflags", "+faststart"],
            ) as w:
                for fr in frames:
                    w.append_data(fr)
            saved_h264 = True
        except Exception:
            saved_h264 = False

        if not saved_h264:
            h_f, w_f = frames[0].shape[:2]
            writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w_f, h_f))
            if not writer.isOpened():
                raise RuntimeError(f"Failed to open OpenCV VideoWriter for {out_path}")
            for fr in frames:
                writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
            writer.release()
        codec_tag = "H.264 yuv420p" if saved_h264 else "mp4v"
        print(f"[Project A Demo] Saved demo video ({len(frames)} frames, {len(frames)/fps:.1f}s, {codec_tag}) -> {out_path}")

    print("[Project A Demo] Result Summary:")
    print(f"  Overall Success     : {metrics.overall_success}")
    print(f"  Recovery Triggered  : attempts={metrics.recovery_attempts}, succeeded={metrics.recovery_succeeded}")
    print(f"  Perception Error    : {metrics.perception_pos_err_mm:.2f} mm, {metrics.perception_yaw_err_deg:.2f} deg")
    print(f"  Visual Place Check  : ok={metrics.visual_place_check_ok}, vis_xy_err={metrics.visual_place_xy_err_mm:.2f} mm")
    print(f"  GT Place Accuracy   : xy_err={metrics.place_xy_err_mm:.2f} mm, yaw_err={metrics.place_yaw_err_deg:.2f} deg, tilt={metrics.place_tilt_deg:.2f} deg")
    print(f"  Max Carry Tilt      : {metrics.max_carry_tilt_deg:.2f} deg")
    print(f"  Sim / Wall Time     : {metrics.sim_time_s:.2f} s / {metrics.wall_time_s:.2f} s")
    if not metrics.overall_success:
        print(f"  Failure Stage    : {metrics.failure_stage} ({metrics.failure_reason})")

    detector.close()
    if main_renderer is not None:
        main_renderer.close()
    if pip_renderer is not None:
        pip_renderer.close()


if __name__ == "__main__":
    main()
