#!/usr/bin/env python3
"""Controlled Head-to-Head Ablation Study for Frontier Upgrades:
  Ablation A: Direction 3 — S^63 Spherical Test-Time Latent Adaptation (TTLA OFF vs ON)
  Ablation B: World-IMU Gimbal Carry + Palm Contact Impedance (Gimbal OFF vs ON)

Generates:
  - experiments/results/plots/fig6_ttla_and_gimbal_ablation.png
  - experiments/results/frontier_ablation_summary.md
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import cv2
import mujoco
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from control import DualArmIK, WholeBodyController
from control.kinematics import LEFT_ARM_READY, RIGHT_ARM_READY, rot_z


def _smoothstep(u: float) -> float:
    u = float(np.clip(u, 0.0, 1.0))
    return u * u * (3.0 - 2.0 * u)


def run_ttla_ablation(cfg: Dict, enable_ttla: bool) -> Dict:
    """Compare closed-loop velocity tracking under hand payload drag: TTLA OFF vs ON."""
    scene_path = str(PROJECT_ROOT / cfg["scene"]["xml_path"])
    model = mujoco.MjModel.from_xml_path(scene_path)
    data = mujoco.MjData(model)

    ctrl = WholeBodyController(model, data, cfg, enable_ttla=enable_ttla, enable_gimbal=False)
    ctrl.reset_robot_state(np.array([0.0, 0.0, 0.0], dtype=float))

    l_hand_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "l_hand_roll")
    r_hand_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "r_hand_roll")
    tote_jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "tote_freejoint")
    tote_qadr = int(model.jnt_qposadr[tote_jnt_id])
    # Move tote away from start corridor
    data.qpos[tote_qadr : tote_qadr + 3] = [1.56, 0.0, 0.90]
    mujoco.mj_forward(model, data)

    dt = 0.01
    substeps = 5
    # 10.0s mixed locomotion + disturbed carry profile
    profile = [
        (0.0, 2.5, 0.38, 0.0, 0.0, False),
        (2.5, 5.0, 0.00, 0.0, 0.55, False),
        (5.0, 7.5, 0.28, 0.0, 0.00, True),
        (7.5, 10.0, 0.12, 0.0, -0.42, True),
    ]

    logs: List[Dict] = []
    n_steps = int(round(10.0 / dt))
    for k in range(n_steps):
        t = k * dt
        vx_c, vy_c, wz_c, carrying = 0.0, 0.0, 0.0, False
        for t0, t1, vx, vy, wz, car in profile:
            if t0 <= t < t1:
                vx_c, vy_c, wz_c, carrying = vx, vy, wz, car
                break

        # Simulate inertial hand payload & lateral drag while carrying
        data.xfrc_applied[l_hand_bid, :] = 0.0
        data.xfrc_applied[r_hand_bid, :] = 0.0
        if carrying:
            pose_now = ctrl.get_base_pose()
            yaw = float(pose_now[2])
            c, s = float(np.cos(yaw)), float(np.sin(yaw))
            # World force corresponding to -1.6 N body-x drag and -5.886 N gravity per hand
            fx_w = -1.6 * c
            fy_w = -1.6 * s
            data.xfrc_applied[l_hand_bid, 0:3] = [fx_w, fy_w, -5.886]
            data.xfrc_applied[r_hand_bid, 0:3] = [fx_w, fy_w, -5.886]

        ctrl.apply_cmd_vel(vx_c, vy_c, wz_c, dt, carrying=carrying)
        for _ in range(substeps):
            ctrl.apply_controls()
            mujoco.mj_step(model, data)

        vel_b = ctrl.get_base_velocity_body()
        lstate = ctrl.get_locomotion_state()
        logs.append({
            "t": t,
            "vx_cmd": vx_c,
            "wz_cmd": wz_c,
            "vx_act": float(vel_b[0]),
            "wz_act": float(vel_b[2]),
            "carrying": int(carrying),
            "ttla_deg": float(lstate.ttla_angle_deg),
            "fallen": int(ctrl.is_fallen()),
        })
        if ctrl.is_fallen():
            break

    data.xfrc_applied[l_hand_bid, :] = 0.0
    data.xfrc_applied[r_hand_bid, :] = 0.0

    vx_err = np.array([r["vx_cmd"] - r["vx_act"] for r in logs], dtype=float)
    wz_err = np.array([r["wz_cmd"] - r["wz_act"] for r in logs], dtype=float)
    carry_vx_err = np.array([r["vx_cmd"] - r["vx_act"] for r in logs if r["carrying"]], dtype=float)
    carry_wz_err = np.array([r["wz_cmd"] - r["wz_act"] for r in logs if r["carrying"]], dtype=float)
    ttla_ang = np.array([r["ttla_deg"] for r in logs], dtype=float)

    return {
        "enabled": enable_ttla,
        "logs": logs,
        "vx_rmse": float(np.sqrt(np.mean(vx_err ** 2))),
        "wz_rmse": float(np.sqrt(np.mean(wz_err ** 2))),
        "carry_vx_rmse": float(np.sqrt(np.mean(carry_vx_err ** 2))) if len(carry_vx_err) else 0.0,
        "carry_wz_rmse": float(np.sqrt(np.mean(carry_wz_err ** 2))) if len(carry_wz_err) else 0.0,
        "mean_ttla_deg": float(np.mean(ttla_ang)),
        "max_ttla_deg": float(np.max(ttla_ang)),
        "fallen": any(r["fallen"] for r in logs),
    }


def run_gimbal_ablation(cfg: Dict, enable_gimbal: bool) -> Dict:
    """Compare real 1.2 kg tote box carry stability over retreat + 90-deg turn: Gimbal OFF vs ON."""
    scene_path = str(PROJECT_ROOT / cfg["scene"]["xml_path"])
    model = mujoco.MjModel.from_xml_path(scene_path)
    data = mujoco.MjData(model)

    ctrl = WholeBodyController(model, data, cfg, enable_ttla=True, enable_gimbal=enable_gimbal)
    ik = DualArmIK(model)
    box_size = np.array(cfg["tote"]["size_xyz"], dtype=float)

    # Start at pre-rack clearance, raise arms, then step in identically to task_fsm
    pre_rack = np.array([0.86, 0.0, 0.0], dtype=float)
    stand_pose = np.array([1.14, 0.0, 0.0], dtype=float)
    ctrl.reset_robot_state(pre_rack)

    tote_jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "tote_freejoint")
    tote_qadr = int(model.jnt_qposadr[tote_jnt_id])
    tote_dadr = int(model.jnt_dofadr[tote_jnt_id])
    tote_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tote_box")

    box_init = np.array([1.56, 0.0, 0.90], dtype=float)
    data.qpos[tote_qadr : tote_qadr + 3] = box_init
    data.qpos[tote_qadr + 3 : tote_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
    data.qvel[tote_dadr : tote_dadr + 6] = 0.0
    mujoco.mj_forward(model, data)

    dt = 0.01
    substeps = 5

    def step_physics_only() -> None:
        for _ in range(substeps):
            ctrl.apply_controls()
            mujoco.mj_step(model, data)

    def step_once(vx: float = 0.0, vy: float = 0.0, wz: float = 0.0, carrying: bool = False) -> None:
        ctrl.apply_cmd_vel(vx, vy, wz, dt, carrying=carrying)
        step_physics_only()

    def move_to(target: np.ndarray, carrying: bool = False, max_s: float = 4.5, tol: float = 0.09) -> None:
        n_max = int(round(max_s / dt))
        for _ in range(n_max):
            reached = ctrl.step_base_toward(target, dt, carrying=carrying, pos_tol=tol, yaw_tol=0.11, settle_feet=True)
            step_physics_only()
            if reached or ctrl.is_fallen():
                break

    def interp_arms(ql_t: np.ndarray, qr_t: np.ndarray, dur: float, carrying: bool = False) -> None:
        ql0, qr0 = ctrl.q_larm_cmd.copy(), ctrl.q_rarm_cmd.copy()
        n = max(1, int(round(dur / dt)))
        for i in range(1, n + 1):
            s = _smoothstep(i / n)
            ctrl.set_arm_targets((1.0 - s) * ql0 + s * ql_t, (1.0 - s) * qr0 + s * qr_t)
            step_once(carrying=carrying)

    def interp_bimanual(b0: np.ndarray, lat0: float, b1: np.ndarray, lat1: float, dur: float, carrying: bool) -> None:
        n = max(1, int(round(dur / dt)))
        qlp, qrp = ctrl.q_larm_cmd.copy(), ctrl.q_rarm_cmd.copy()
        for i in range(1, n + 1):
            s = _smoothstep(i / n)
            bp = (1.0 - s) * b0 + s * b1
            lat = (1.0 - s) * lat0 + s * lat1
            pose_now = ctrl.get_base_pose()
            ql, qr, _ = ik.solve_bimanual_box(
                pose_now, bp, 0.0, float(box_size[1]),
                lateral_clearance=lat, q_init_left=qlp, q_init_right=qrp,
            )
            qlp, qrp = ql, qr
            ctrl.set_arm_targets(ql, qr)
            step_once(carrying=carrying)

    # Identical approach, grasp + lift preparation
    interp_arms(LEFT_ARM_READY, RIGHT_ARM_READY, 0.65, carrying=False)
    move_to(stand_pose, carrying=False, max_s=4.0, tol=0.08)
    for _ in range(20):
        step_once(carrying=False)

    pre_clr = float(cfg["planning"]["pre_grasp_clearance"])
    squeeze_pen = float(cfg["planning"]["squeeze_penetration"])
    grasp_ref = box_init + np.array([0.0, 0.0, 0.012])
    ql_pre, qr_pre, _ = ik.solve_bimanual_box(
        ctrl.get_base_pose(), box_init, 0.0, float(box_size[1]),
        lateral_clearance=pre_clr, palm_z_offset=0.012,
        q_init_left=ctrl.q_larm_cmd, q_init_right=ctrl.q_rarm_cmd,
    )
    interp_arms(ql_pre, qr_pre, 0.70, carrying=False)
    interp_bimanual(grasp_ref, pre_clr, grasp_ref, -squeeze_pen, 0.75, carrying=True)
    for _ in range(25):
        step_once(carrying=True)
    lifted = grasp_ref + np.array([0.0, 0.0, float(cfg["planning"]["lift_height"])])
    interp_bimanual(grasp_ref, -squeeze_pen, lifted, -squeeze_pen, 0.95, carrying=True)
    for _ in range(25):
        step_once(carrying=True)

    # Closed-loop retreat clear of rack then normalize carry pose
    move_to(np.array([0.82, 0.0, 0.0], dtype=float), carrying=True, max_s=5.0, tol=0.14)

    pose_after = ctrl.get_base_pose()
    target_rel = np.array([0.39, 0.0, float(lifted[2])])
    carry_tgt = np.array([pose_after[0], pose_after[1], 0.0]) + rot_z(pose_after[2]) @ target_rel
    ql_c, qr_c, _ = ik.solve_bimanual_box(
        pose_after, carry_tgt, float(pose_after[2]), float(box_size[1]),
        lateral_clearance=-squeeze_pen, q_init_left=ctrl.q_larm_cmd, q_init_right=ctrl.q_rarm_cmd,
    )
    interp_arms(ql_c, qr_c, 0.50, carrying=True)

    # Activate (or leave OFF) World-IMU Gimbal + Palm Contact Impedance
    ctrl.set_carry_gimbal(
        enable_gimbal,
        ik=ik,
        box_rel_pos=target_rel,
        box_width_y=float(box_size[1]),
        base_squeeze=squeeze_pen,
    )

    # 10.0 s loaded carry corridor test: forward -> 90-deg right turn -> forward
    logs: List[Dict] = []
    n_test = int(round(10.0 / dt))
    dropped = False
    for k in range(n_test):
        t = k * dt
        if t < 2.5:
            vx, wz = 0.22, 0.0
        elif t < 6.5:
            vx, wz = 0.14, -0.38
        else:
            vx, wz = 0.22, 0.0

        step_once(vx=vx, vy=0.0, wz=wz, carrying=True)

        R_box = data.xmat[tote_bid].reshape(3, 3)
        tilt_deg = float(np.rad2deg(np.arccos(np.clip(R_box[2, 2], -1.0, 1.0))))
        bz = float(data.xpos[tote_bid][2])
        fl, fr = ctrl.get_palm_touch()
        if tilt_deg > 35.0 or bz < 0.72:
            dropped = True
        logs.append({
            "t": t,
            "tilt_deg": tilt_deg,
            "box_z": bz,
            "fl": fl,
            "fr": fr,
            "f_min": min(fl, fr),
            "fallen": int(ctrl.is_fallen()),
        })
        if ctrl.is_fallen() or bz < 0.50:
            break

    ctrl.set_carry_gimbal(False)
    tilts = np.array([r["tilt_deg"] for r in logs], dtype=float)
    fmins = np.array([r["f_min"] for r in logs], dtype=float)
    return {
        "enabled": enable_gimbal,
        "logs": logs,
        "mean_tilt_deg": float(np.mean(tilts)),
        "max_tilt_deg": float(np.max(tilts)),
        "final_tilt_deg": float(tilts[-1]),
        "min_palm_touch_n": float(np.min(fmins)),
        "mean_palm_touch_n": float(np.mean(fmins)),
        "dropped": bool(dropped),
        "fallen": bool(any(r["fallen"] for r in logs)),
        "survival_s": float(logs[-1]["t"]) if logs else 0.0,
    }


def plot_fig6(ttla_off: Dict, ttla_on: Dict, gim_off: Dict, gim_on: Dict, out_path: Path) -> None:
    W, H = 1360, 680
    img = np.full((H, W, 3), 255, dtype=np.uint8)

    def put(txt, xy, scale=0.52, color=(30, 35, 45), thick=1):
        cv2.putText(img, txt, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)

    put("Project A Frontier Ablations: S^63 Spherical TTLA & World-IMU Gimbal Carry", (30, 36), 0.72, (20, 25, 40), 2)
    put("MuJoCo Free-Base Sim2Sim Verification (Pure Onboard IMU/Vel + Palm Impedance)", (30, 60), 0.46, (85, 95, 110), 1)

    # Panel 1 (Top-Left): TTLA OFF vs ON forward velocity tracking
    p1 = (60, 95, 650, 330)
    cv2.rectangle(img, (p1[0], p1[1]), (p1[2], p1[3]), (220, 224, 232), 1)
    put("A1. Direction 3 (S^63 TTLA): Vx Tracking under Carry Drag", (p1[0] + 10, p1[1] + 22), 0.50, (25, 35, 55), 1)
    gx0, gy0, gx1, gy1 = p1[0] + 46, p1[1] + 34, p1[2] - 18, p1[3] - 32
    cv2.rectangle(img, (gx0, gy0), (gx1, gy1), (248, 250, 252), -1)

    def to_px_vx(t, v):
        x = int(gx0 + (t / 10.0) * (gx1 - gx0))
        y = int(gy1 - ((v + 0.15) / 0.65) * (gy1 - gy0))
        return (x, int(np.clip(y, gy0, gy1)))

    # Shaded carry region t in [5, 10]
    cv2.rectangle(img, (to_px_vx(5.0, 0.5)[0], gy0), (gx1, gy1), (238, 244, 252), -1)
    put("Carry + 1.6N Drag", (to_px_vx(5.2, 0.45)[0], gy0 + 18), 0.40, (60, 95, 150), 1)

    for vref in [0.0, 0.2, 0.4]:
        pL, pR = to_px_vx(0.0, vref), to_px_vx(10.0, vref)
        cv2.line(img, pL, pR, (225, 228, 234), 1)
        put(f"{vref:.1f}", (gx0 - 34, pL[1] + 4), 0.36, (95, 105, 120), 1)

    for res, col, thick in [(ttla_off, (45, 75, 220), 2), (ttla_on, (40, 155, 65), 2)]:
        pts = [to_px_vx(r["t"], r["vx_act"]) for r in res["logs"]]
        for i in range(1, len(pts)):
            cv2.line(img, pts[i - 1], pts[i], col, thick, cv2.LINE_AA)
    pts_cmd = [to_px_vx(r["t"], r["vx_cmd"]) for r in ttla_on["logs"]]
    for i in range(1, len(pts_cmd), 4):
        cv2.line(img, pts_cmd[i - 1], pts_cmd[i], (30, 30, 35), 2, cv2.LINE_AA)

    put("cmd", (gx0 + 12, gy1 - 12), 0.38, (30, 30, 35), 1)
    put("TTLA OFF", (gx0 + 62, gy1 - 12), 0.38, (45, 75, 220), 2)
    put("TTLA ON", (gx0 + 150, gy1 - 12), 0.38, (40, 155, 65), 2)

    # Panel 2 (Top-Right): TTLA Summary Table & Metric Bars
    p2 = (680, 95, 1320, 330)
    cv2.rectangle(img, (p2[0], p2[1]), (p2[2], p2[3]), (220, 224, 232), 1)
    put("A2. S^63 TTLA Quantitative Summary", (p2[0] + 14, p2[1] + 24), 0.50, (25, 35, 55), 1)
    put(f"Vx RMSE (Full 10s):     OFF={ttla_off['vx_rmse']:.3f} m/s   ON={ttla_on['vx_rmse']:.3f} m/s", (p2[0] + 22, p2[1] + 68), 0.48, (35, 45, 60), 1)
    put(f"Carry Vx RMSE (Drag):   OFF={ttla_off['carry_vx_rmse']:.3f} m/s   ON={ttla_on['carry_vx_rmse']:.3f} m/s", (p2[0] + 22, p2[1] + 102), 0.48, (35, 45, 60), 1)
    put(f"Wz RMSE (Full 10s):     OFF={ttla_off['wz_rmse']:.3f} r/s   ON={ttla_on['wz_rmse']:.3f} r/s", (p2[0] + 22, p2[1] + 136), 0.48, (35, 45, 60), 1)
    put(f"Mean / Max S^63 Angle:  {ttla_on['mean_ttla_deg']:.2f} deg / {ttla_on['max_ttla_deg']:.2f} deg", (p2[0] + 22, p2[1] + 170), 0.48, (20, 110, 175), 1)
    dvx = (ttla_off["carry_vx_rmse"] - ttla_on["carry_vx_rmse"]) / max(ttla_off["carry_vx_rmse"], 1e-6) * 100.0
    put(f"Carry Tracking Gain:    {dvx:+.1f}% RMSE reduction (Falls: {int(ttla_on['fallen'])})", (p2[0] + 22, p2[1] + 206), 0.48, (30, 130, 50), 2)

    # Panel 3 (Bottom-Left): Gimbal OFF vs ON Box Tilt during 10s Carry + 90-deg Turn
    p3 = (60, 365, 650, 640)
    cv2.rectangle(img, (p3[0], p3[1]), (p3[2], p3[3]), (220, 224, 232), 1)
    put("B1. World-IMU Gimbal Carry: 1.2kg Tote Tilt During 90-deg Turn", (p3[0] + 10, p3[1] + 22), 0.50, (25, 35, 55), 1)
    gx2, gy2, gx3, gy3 = p3[0] + 46, p3[1] + 34, p3[2] - 18, p3[3] - 32
    cv2.rectangle(img, (gx2, gy2), (gx3, gy3), (248, 250, 252), -1)

    def to_px_tilt(t, deg):
        x = int(gx2 + (t / 10.0) * (gx3 - gx2))
        y = int(gy3 - (deg / 45.0) * (gy3 - gy2))
        return (x, int(np.clip(y, gy2, gy3)))

    cv2.rectangle(img, (to_px_tilt(2.5, 0)[0], gy2), (to_px_tilt(6.5, 0)[0], gy3), (245, 240, 232), -1)
    put("90-deg Turn", (to_px_tilt(2.7, 40)[0], gy2 + 18), 0.40, (140, 85, 25), 1)

    for dref in [10.0, 20.0, 30.0, 40.0]:
        pL, pR = to_px_tilt(0.0, dref), to_px_tilt(10.0, dref)
        col_g = (180, 185, 195) if dref != 30.0 else (70, 70, 210)
        cv2.line(img, pL, pR, col_g, 1)
        put(f"{int(dref)}d", (gx2 - 34, pL[1] + 4), 0.36, (95, 105, 120), 1)

    for res, col in [(gim_off, (45, 75, 220)), (gim_on, (40, 155, 65))]:
        pts = [to_px_tilt(r["t"], r["tilt_deg"]) for r in res["logs"]]
        for i in range(1, len(pts)):
            cv2.line(img, pts[i - 1], pts[i], col, 2, cv2.LINE_AA)

    put("Gimbal OFF", (gx2 + 16, gy2 + 18), 0.40, (45, 75, 220), 2)
    put("Gimbal ON", (gx2 + 16, gy2 + 40), 0.40, (40, 155, 65), 2)

    # Panel 4 (Bottom-Right): Gimbal Quantitative Summary
    p4 = (680, 365, 1320, 640)
    cv2.rectangle(img, (p4[0], p4[1]), (p4[2], p4[3]), (220, 224, 232), 1)
    put("B2. World-IMU Gimbal + Palm Impedance Summary", (p4[0] + 14, p4[1] + 24), 0.50, (25, 35, 55), 1)
    put(f"Mean Tote Tilt:     OFF={gim_off['mean_tilt_deg']:.2f} deg    ON={gim_on['mean_tilt_deg']:.2f} deg", (p4[0] + 22, p4[1] + 72), 0.48, (35, 45, 60), 1)
    put(f"Max Tote Tilt:      OFF={gim_off['max_tilt_deg']:.2f} deg    ON={gim_on['max_tilt_deg']:.2f} deg", (p4[0] + 22, p4[1] + 108), 0.48, (35, 45, 60), 1)
    put(f"Min Palm Touch:     OFF={gim_off['min_palm_touch_n']:.1f} N      ON={gim_on['min_palm_touch_n']:.1f} N", (p4[0] + 22, p4[1] + 144), 0.48, (35, 45, 60), 1)
    put(f"Carry Survival:     OFF={gim_off['survival_s']:.1f}s ({'DROP' if gim_off['dropped'] else 'OK'})   ON={gim_on['survival_s']:.1f}s ({'DROP' if gim_on['dropped'] else 'OK'})", (p4[0] + 22, p4[1] + 180), 0.48, (20, 110, 175), 1)
    dtilt = (gim_off["max_tilt_deg"] - gim_on["max_tilt_deg"]) / max(gim_off["max_tilt_deg"], 1e-6) * 100.0
    put(f"Max Tilt Reduction: {dtilt:+.1f}%  (1.2kg Real MuJoCo Box)", (p4[0] + 22, p4[1] + 216), 0.48, (30, 130, 50), 2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)


def main() -> None:
    cfg = yaml.safe_load((PROJECT_ROOT / "config" / "project_a.yaml").read_text(encoding="utf-8"))

    print("[Ablation A] Running S^63 Spherical TTLA OFF vs ON...", flush=True)
    ttla_off = run_ttla_ablation(cfg, enable_ttla=False)
    ttla_on = run_ttla_ablation(cfg, enable_ttla=True)
    print(f"  TTLA OFF: vx_rmse={ttla_off['vx_rmse']:.4f}, carry_vx_rmse={ttla_off['carry_vx_rmse']:.4f}, wz_rmse={ttla_off['wz_rmse']:.4f}, fallen={ttla_off['fallen']}")
    print(f"  TTLA ON : vx_rmse={ttla_on['vx_rmse']:.4f}, carry_vx_rmse={ttla_on['carry_vx_rmse']:.4f}, wz_rmse={ttla_on['wz_rmse']:.4f}, angle={ttla_on['mean_ttla_deg']:.2f}/{ttla_on['max_ttla_deg']:.2f} deg, fallen={ttla_on['fallen']}")

    print("[Ablation B] Running World-IMU Gimbal Carry OFF vs ON...", flush=True)
    gim_off = run_gimbal_ablation(cfg, enable_gimbal=False)
    gim_on = run_gimbal_ablation(cfg, enable_gimbal=True)
    print(f"  Gimbal OFF: mean_tilt={gim_off['mean_tilt_deg']:.2f} deg, max_tilt={gim_off['max_tilt_deg']:.2f} deg, min_touch={gim_off['min_palm_touch_n']:.1f} N, dropped={gim_off['dropped']}, survival={gim_off['survival_s']:.1f}s")
    print(f"  Gimbal ON : mean_tilt={gim_on['mean_tilt_deg']:.2f} deg, max_tilt={gim_on['max_tilt_deg']:.2f} deg, min_touch={gim_on['min_palm_touch_n']:.1f} N, dropped={gim_on['dropped']}, survival={gim_on['survival_s']:.1f}s")

    plot_path = PROJECT_ROOT / "experiments" / "results" / "plots" / "fig6_ttla_and_gimbal_ablation.png"
    plot_fig6(ttla_off, ttla_on, gim_off, gim_on, plot_path)

    dvx_all = (ttla_off["vx_rmse"] - ttla_on["vx_rmse"]) / max(ttla_off["vx_rmse"], 1e-6) * 100.0
    dvx_car = (ttla_off["carry_vx_rmse"] - ttla_on["carry_vx_rmse"]) / max(ttla_off["carry_vx_rmse"], 1e-6) * 100.0
    dwz_all = (ttla_off["wz_rmse"] - ttla_on["wz_rmse"]) / max(ttla_off["wz_rmse"], 1e-6) * 100.0
    dtilt_max = (gim_off["max_tilt_deg"] - gim_on["max_tilt_deg"]) / max(gim_off["max_tilt_deg"], 1e-6) * 100.0
    dtilt_mean = (gim_off["mean_tilt_deg"] - gim_on["mean_tilt_deg"]) / max(gim_off["mean_tilt_deg"], 1e-6) * 100.0

    summary_md = f"""# Frontier Upgrades Ablation Summary (`fig6`)

## Ablation A: Direction 3 — $\\mathbb{{S}}^{{63}}$ Spherical TTLA (10s Mixed Walk + Turn + Carry w/ 1.6N Drag)

| Variant | Full `vx` RMSE (m/s) | Carry `vx` RMSE (m/s) | Full `wz` RMSE (rad/s) | Mean / Max $\\mathbb{{S}}^{{63}}$ Angle (deg) | Fallen |
|---|---:|---:|---:|---:|---|
| TTLA OFF (`enable_ttla=False`) | {ttla_off['vx_rmse']:.4f} | {ttla_off['carry_vx_rmse']:.4f} | {ttla_off['wz_rmse']:.4f} | 0.00 / 0.00 | {ttla_off['fallen']} |
| TTLA ON (`enable_ttla=True`) | {ttla_on['vx_rmse']:.4f} | {ttla_on['carry_vx_rmse']:.4f} | {ttla_on['wz_rmse']:.4f} | {ttla_on['mean_ttla_deg']:.2f} / {ttla_on['max_ttla_deg']:.2f} | {ttla_on['fallen']} |
| **Relative Change** | **{dvx_all:+.1f}%** | **{dvx_car:+.1f}%** | **{dwz_all:+.1f}%** | active trust-region | — |

## Ablation B: World-IMU Gimbal Carry + Palm Contact Impedance (10s 1.2kg Tote + 90° Turn)

| Variant | Mean Box Tilt (deg) | Max Box Tilt (deg) | Min Palm Touch (N) | Carry Survival (s) | Dropped | Fallen |
|---|---:|---:|---:|---:|---|---|
| Gimbal OFF (`enable_gimbal=False`) | {gim_off['mean_tilt_deg']:.2f} | {gim_off['max_tilt_deg']:.2f} | {gim_off['min_palm_touch_n']:.1f} | {gim_off['survival_s']:.1f} | {gim_off['dropped']} | {gim_off['fallen']} |
| Gimbal ON (`enable_gimbal=True`) | {gim_on['mean_tilt_deg']:.2f} | {gim_on['max_tilt_deg']:.2f} | {gim_on['min_palm_touch_n']:.1f} | {gim_on['survival_s']:.1f} | {gim_on['dropped']} | {gim_on['fallen']} |
| **Relative Change** | **{dtilt_mean:+.1f}%** | **{dtilt_max:+.1f}%** | impedance active | — | — | — |

- Plot: `experiments/results/plots/fig6_ttla_and_gimbal_ablation.png`
"""
    md_path = PROJECT_ROOT / "experiments" / "results" / "frontier_ablation_summary.md"
    md_path.write_text(summary_md, encoding="utf-8")
    print(f"Saved {plot_path} and {md_path}")


if __name__ == "__main__":
    main()
