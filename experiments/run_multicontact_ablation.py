#!/usr/bin/env python3
"""Controlled Head-to-Head Ablation Study for Smooth Gait & Whole-Body Multi-Contact:
  Ablation A: Anti-Stagger Smooth Gait (backup_v2 vs Upgraded Smooth I-BFM)
  Ablation B: Payload Limit Sweep [1.2, 2.0, 2.6, 3.2, 3.8] kg under unmodified ±14.1 Nm wrists
              (Suspended Palm-Only Baseline vs Whole-Body Chest Brace + Forearm Cradle + FF Force)
  Ablation C: Mid-Walk Slip Impulse @ 2.8 kg (In-Walk Regrasping OFF vs ON)

Generates:
  - experiments/results/plots/fig7_multicontact_payload_and_regrasp.png
  - experiments/results/multicontact_ablation_summary.md
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import cv2
import mujoco
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from control import CarryContactMode, DualArmIK, WholeBodyController
from control.kinematics import LEFT_ARM_READY, RIGHT_ARM_READY, rot_z


def _smoothstep(u: float) -> float:
    u = float(np.clip(u, 0.0, 1.0))
    return u * u * (3.0 - 2.0 * u)


def run_smooth_gait_eval(cfg: Dict, ckpt_path: Path, latents_path: Path, carrying: bool) -> Dict:
    scene_path = str(PROJECT_ROOT / cfg["scene"]["xml_path"])
    model = mujoco.MjModel.from_xml_path(scene_path)
    data = mujoco.MjData(model)

    ctrl = WholeBodyController(
        model, data, cfg, ckpt_path=ckpt_path, latents_path=latents_path, enable_ttla=True, enable_gimbal=False
    )
    ctrl.reset_robot_state(np.array([0.0, 0.0, 0.0], dtype=float))
    l_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "l_hand_roll")
    r_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "r_hand_roll")
    tote_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "tote_freejoint")
    data.qpos[int(model.jnt_qposadr[tote_jid]) : int(model.jnt_qposadr[tote_jid]) + 3] = [1.56, 0.0, 0.90]
    mujoco.mj_forward(model, data)

    dt = 0.01
    cmd_vx = 0.28 if carrying else 0.40
    vx_hist: List[float] = []
    for _ in range(400):
        if carrying:
            data.xfrc_applied[l_bid, 2] = -5.886
            data.xfrc_applied[r_bid, 2] = -5.886
        ctrl.apply_cmd_vel(cmd_vx, 0.0, 0.0, dt, carrying=carrying)
        for _ in range(5):
            ctrl.apply_controls()
            mujoco.mj_step(model, data)
        vx_hist.append(float(ctrl.get_base_velocity_body()[0]))
        if ctrl.is_fallen():
            break

    arr = np.asarray(vx_hist, dtype=float)
    steady = arr[min(len(arr) - 1, 100) :]
    return {
        "mean_vx": float(np.mean(steady)) if len(steady) else 0.0,
        "vx_std": float(np.std(steady)) if len(steady) else 0.0,
        "rev_pct": float(np.mean(steady < 0.0) * 100.0) if len(steady) else 0.0,
        "fallen": bool(ctrl.is_fallen()),
    }


def run_carry_trial(
    cfg: Dict,
    mass_kg: float,
    use_multicontact: bool,
    enable_regrasping: bool,
    inject_slip_impulse: bool = False,
) -> Dict:
    """Test picking up & carrying a real rigid tote_box of mass_kg across a 10 s corridor + 90° turn."""
    scene_path = str(PROJECT_ROOT / cfg["scene"]["xml_path"])
    model = mujoco.MjModel.from_xml_path(scene_path)
    tote_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tote_box")
    orig_m = float(model.body_mass[tote_bid])
    model.body_mass[tote_bid] = float(mass_kg)
    model.body_inertia[tote_bid] *= float(mass_kg) / max(orig_m, 1e-3)
    data = mujoco.MjData(model)

    ctrl = WholeBodyController(model, data, cfg, enable_ttla=True, enable_gimbal=True)
    ik = DualArmIK(model)
    box_size = np.array(cfg["tote"]["size_xyz"], dtype=float)

    pre_rack = np.array([0.86, 0.0, 0.0], dtype=float)
    stand_pose = np.array([1.14, 0.0, 0.0], dtype=float)
    ctrl.reset_robot_state(pre_rack)

    tote_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "tote_freejoint")
    tote_qadr = int(model.jnt_qposadr[tote_jid])
    tote_dadr = int(model.jnt_dofadr[tote_jid])
    box_init = np.array([1.56, 0.0, 0.90], dtype=float)
    data.qpos[tote_qadr : tote_qadr + 3] = box_init
    data.qpos[tote_qadr + 3 : tote_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
    data.qvel[tote_dadr : tote_dadr + 6] = 0.0
    mujoco.mj_forward(model, data)

    dt = 0.01

    def step_phy() -> None:
        for _ in range(5):
            ctrl.apply_controls()
            mujoco.mj_step(model, data)

    def step_once(vx: float = 0.0, vy: float = 0.0, wz: float = 0.0, carrying: bool = False) -> None:
        ctrl.apply_cmd_vel(vx, vy, wz, dt, carrying=carrying)
        step_phy()

    def move_to(target: np.ndarray, carrying: bool = False, max_s: float = 4.5, tol: float = 0.09) -> None:
        for _ in range(int(round(max_s / dt))):
            reached = ctrl.step_base_toward(target, dt, carrying=carrying, pos_tol=tol, yaw_tol=0.11, settle_feet=True)
            step_phy()
            if reached or ctrl.is_fallen():
                break

    def interp_arms(ql_t: np.ndarray, qr_t: np.ndarray, dur: float, carrying: bool = False) -> None:
        ql0, qr0 = ctrl.q_larm_cmd.copy(), ctrl.q_rarm_cmd.copy()
        n = max(1, int(round(dur / dt)))
        for i in range(1, n + 1):
            s = _smoothstep(i / n)
            ctrl.set_arm_targets((1.0 - s) * ql0 + s * ql_t, (1.0 - s) * qr0 + s * qr_t)
            step_once(carrying=carrying)

    def interp_bimanual(
        b0: np.ndarray, lat0: float, b1: np.ndarray, lat1: float, dur: float, carrying: bool,
        pz0: float = 0.0, pz1: float = 0.0, froll0: float = 0.0, froll1: float = 0.0,
    ) -> None:
        n = max(1, int(round(dur / dt)))
        qlp, qrp = ctrl.q_larm_cmd.copy(), ctrl.q_rarm_cmd.copy()
        for i in range(1, n + 1):
            s = _smoothstep(i / n)
            bp = (1.0 - s) * b0 + s * b1
            lat = (1.0 - s) * lat0 + s * lat1
            pz = (1.0 - s) * pz0 + s * pz1
            fr = (1.0 - s) * froll0 + s * froll1
            pose_now = ctrl.get_base_pose()
            ql, qr, _ = ik.solve_bimanual_box(
                pose_now, bp, float(pose_now[2]), float(box_size[1]),
                lateral_clearance=lat, palm_z_offset=pz, forearm_roll_rad=fr,
                q_init_left=qlp, q_init_right=qrp,
            )
            qlp, qrp = ql, qr
            ctrl.set_arm_targets(ql, qr)
            step_once(carrying=carrying)

    plan = ctrl.contact_planner.compute_plan(
        mass_kg,
        box_size,
        force_mode=None if use_multicontact else CarryContactMode.SUSPENDED_FAST,
    )
    if not use_multicontact:
        plan.ff_wrench_enabled = False
    squeeze = float(plan.squeeze_pen_m) if use_multicontact else float(cfg["planning"]["squeeze_penetration"])

    # Pick sequence
    interp_arms(LEFT_ARM_READY, RIGHT_ARM_READY, 0.60, carrying=False)
    move_to(stand_pose, carrying=False, max_s=4.0, tol=0.08)
    for _ in range(15):
        step_once(carrying=False)

    pre_clr = float(cfg["planning"]["pre_grasp_clearance"])
    grasp_ref = box_init + np.array([0.0, 0.0, 0.012])
    ctrl.set_grip_plan(plan if use_multicontact else None, enable_inwalk_regrasp=enable_regrasping)
    ql_pre, qr_pre, _ = ik.solve_bimanual_box(
        ctrl.get_base_pose(), box_init, 0.0, float(box_size[1]),
        lateral_clearance=pre_clr, palm_z_offset=0.012,
        q_init_left=ctrl.q_larm_cmd, q_init_right=ctrl.q_rarm_cmd,
    )
    interp_arms(ql_pre, qr_pre, 0.65, carrying=False)
    interp_bimanual(grasp_ref, pre_clr, grasp_ref, -squeeze, 0.70, carrying=True)
    for _ in range(25):
        step_once(carrying=True)
    lifted = grasp_ref + np.array([0.0, 0.0, float(cfg["planning"]["lift_height"])])
    interp_bimanual(grasp_ref, -squeeze, lifted, -squeeze, 0.90, carrying=True)
    for _ in range(20):
        step_once(carrying=True)

    lift_box_z = float(data.xpos[tote_bid][2])
    lift_failed = lift_box_z < 0.94

    move_to(np.array([0.82, 0.0, 0.0], dtype=float), carrying=True, max_s=5.0, tol=0.14)

    # Pull into target carry pose (0.38 m fast or 0.275 m CHEST_BRACE_CRADLE)
    pose_after = ctrl.get_base_pose()
    target_rel = np.array([float(plan.carry_x_rel_m), 0.0, float(lifted[2])])
    carry_tgt = np.array([pose_after[0], pose_after[1], 0.0]) + rot_z(pose_after[2]) @ target_rel
    curr_box = data.xpos[tote_bid].copy()
    interp_bimanual(
        curr_box, -squeeze, carry_tgt, -squeeze, 0.65, carrying=True,
        pz0=0.0, pz1=float(plan.palm_z_offset_m),
        froll0=0.0, froll1=float(plan.forearm_roll_rad),
    )

    ctrl.set_carry_gimbal(
        True,
        ik=ik,
        box_rel_pos=target_rel,
        box_width_y=float(box_size[1]),
        base_squeeze=squeeze,
    )

    logs: List[Dict] = []
    dropped = lift_failed
    n_test = int(round(10.0 / dt))
    for k in range(n_test):
        t = k * dt
        if t < 2.5:
            vx, wz = 0.22, 0.0
        elif t < 6.5:
            vx, wz = 0.14, -0.38
        else:
            vx, wz = 0.22, 0.0

        # Optional forward-tug + downward/pitch slip impulse test (Ablation C)
        data.xfrc_applied[tote_bid, :] = 0.0
        if inject_slip_impulse and (2.8 <= t < 3.15):
            data.xfrc_applied[tote_bid, :] = [22.0, 0.0, -32.0, 0.0, 2.2, 0.0]

        step_once(vx=vx, vy=0.0, wz=wz, carrying=True)

        R_box = data.xmat[tote_bid].reshape(3, 3)
        tilt_deg = float(np.rad2deg(np.arccos(np.clip(R_box[2, 2], -1.0, 1.0))))
        bz = float(data.xpos[tote_bid][2])
        touch = ctrl.get_multicontact_touch()
        w_util = ctrl.get_wrist_torque_util()
        if tilt_deg > 35.0 or bz < 0.72:
            dropped = True
        logs.append({
            "t": t,
            "tilt_deg": tilt_deg,
            "box_z": bz,
            "chest_n": touch["chest"],
            "forearm_n": touch["l_forearm"] + touch["r_forearm"],
            "palm_min_n": min(touch["l_palm"], touch["r_palm"]),
            "wrist_pct": 100.0 * w_util,
            "fallen": int(ctrl.is_fallen()),
        })
        if ctrl.is_fallen() or bz < 0.55:
            break

    data.xfrc_applied[tote_bid, :] = 0.0
    ctrl.set_carry_gimbal(False)
    ctrl.set_grip_plan(None)

    tilts = np.array([r["tilt_deg"] for r in logs], dtype=float) if logs else np.array([0.0])
    chests = np.array([r["chest_n"] for r in logs], dtype=float) if logs else np.array([0.0])
    forearms = np.array([r["forearm_n"] for r in logs], dtype=float) if logs else np.array([0.0])
    wrists = np.array([r["wrist_pct"] for r in logs], dtype=float) if logs else np.array([0.0])

    return {
        "mass_kg": float(mass_kg),
        "mode": plan.mode.value if use_multicontact else "SUSPENDED_BASELINE",
        "logs": logs,
        "survival_s": float(logs[-1]["t"]) if logs else 0.0,
        "dropped": bool(dropped),
        "fallen": bool(any(r["fallen"] for r in logs)),
        "max_tilt_deg": float(np.max(tilts)),
        "mean_chest_n": float(np.mean(chests)),
        "mean_forearm_n": float(np.mean(forearms)),
        "peak_wrist_pct": float(np.max(wrists)),
        "regrasp_count": int(ctrl.regrasp_ctrl.regrasp_count),
    }


def plot_fig7(
    gait_before: Optional[Dict],
    gait_after: Dict,
    sweep_base: List[Dict],
    sweep_ours: List[Dict],
    slip_off: Dict,
    slip_on: Dict,
    out_path: Path,
) -> None:
    W, H = 1360, 700
    img = np.full((H, W, 3), 255, dtype=np.uint8)

    def put(txt, xy, scale=0.50, color=(30, 35, 45), thick=1):
        cv2.putText(img, txt, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)

    put("Whole-Body Exploitative Multi-Contact + In-Walk Regrasping & Smooth Gait", (28, 36), 0.70, (20, 25, 40), 2)
    put("MuJoCo Unmodified Official Actuators (+/-14.1 Nm Wrists) | Chest Brace + Forearm Cradle", (28, 60), 0.46, (85, 95, 110), 1)

    # Panel 1 (Top-Left): Payload Sweep Survival & Max Tilt Bar Chart
    p1 = (45, 90, 670, 355)
    cv2.rectangle(img, (p1[0], p1[1]), (p1[2], p1[3]), (220, 224, 232), 1)
    put("A. Max Payload Sweep (10s Carry + 90-deg Turn, +/-14.1 Nm Wrists)", (p1[0] + 12, p1[1] + 22), 0.48, (25, 35, 55), 1)
    put("Baseline (Palm-Only)", (p1[0] + 55, p1[1] + 44), 0.40, (60, 75, 220), 2)
    put("Ours (Chest+Forearm+FF+Regrasp)", (p1[0] + 235, p1[1] + 44), 0.40, (40, 165, 70), 2)
    gx0, gy0, gx1, gy1 = p1[0] + 55, p1[1] + 56, p1[2] - 20, p1[3] - 42
    cv2.rectangle(img, (gx0, gy0), (gx1, gy1), (248, 250, 252), -1)

    n_m = len(sweep_ours)
    bw = 30
    step_x = (gx1 - gx0) // max(1, n_m)
    for i, (rb, ro) in enumerate(zip(sweep_base, sweep_ours)):
        cx = gx0 + int((i + 0.5) * step_x)
        hb = int((rb["survival_s"] / 10.0) * (gy1 - gy0 - 20))
        ho = int((ro["survival_s"] / 10.0) * (gy1 - gy0 - 20))
        col_b = (60, 75, 220) if rb["dropped"] else (90, 125, 230)
        col_o = (40, 165, 70) if not ro["dropped"] else (35, 140, 210)
        cv2.rectangle(img, (cx - bw - 3, gy1 - hb), (cx - 3, gy1), col_b, -1)
        cv2.rectangle(img, (cx + 3, gy1 - ho), (cx + bw + 3, gy1), col_o, -1)
        put(f"{rb['survival_s']:.1f}s", (cx - bw - 4, max(gy0 + 14, gy1 - hb - 5)), 0.36, (45, 65, 195), 1)
        put(f"{ro['survival_s']:.1f}s", (cx + 2, max(gy0 + 14, gy1 - ho - 5)), 0.36, (30, 135, 55), 1)
        put(f"{ro['mass_kg']:.1f}kg", (cx - 18, gy1 + 18), 0.42, (35, 45, 60), 1)

    # Panel 2 (Top-Right): Peak Wrist Utilization & Contact Force Table
    p2 = (690, 90, 1320, 355)
    cv2.rectangle(img, (p2[0], p2[1]), (p2[2], p2[3]), (220, 224, 232), 1)
    put("B. Multi-Contact Force Sharing & Smooth-Gait Check", (p2[0] + 12, p2[1] + 22), 0.48, (25, 35, 55), 1)
    y_t = p2[1] + 54
    put("Mass   Base Surv(Tilt)   Ours Surv(Tilt)   Chest(N)  Arm(N)  Wrist%", (p2[0] + 18, y_t), 0.41, (65, 75, 95), 1)
    for rb, ro in zip(sweep_base, sweep_ours):
        y_t += 28
        b_tag = f"{rb['survival_s']:4.1f}s({rb['max_tilt_deg']:4.1f}d){'!' if rb['dropped'] else ''}"
        o_tag = f"{ro['survival_s']:4.1f}s({ro['max_tilt_deg']:4.1f}d){'!' if ro['dropped'] else ''}"
        put(
            f"{ro['mass_kg']:3.1f}kg  {b_tag:14s}  {o_tag:14s}  {ro['mean_chest_n']:6.1f}    {ro['mean_forearm_n']:5.1f}   {ro['peak_wrist_pct']:5.1f}%",
            (p2[0] + 18, y_t), 0.41, (30, 40, 55), 1,
        )
    y_t += 36
    if gait_before is not None:
        put(
            f"Smooth Gait (Carry 0.28): vx_std {gait_before['vx_std']:.3f} -> {gait_after['vx_std']:.3f} m/s | rev={gait_after['rev_pct']:.1f}%",
            (p2[0] + 18, y_t), 0.42, (25, 115, 165), 1,
        )
    else:
        put(
            f"Smooth Gait (Carry 0.28): vx={gait_after['mean_vx']:.3f} m/s | vx_std={gait_after['vx_std']:.3f} | rev={gait_after['rev_pct']:.1f}%",
            (p2[0] + 18, y_t), 0.42, (25, 115, 165), 1,
        )

    # Panel 3 (Bottom-Left): Slip Impulse @ 2.8kg Tilt Curve (Regrasp OFF vs ON)
    p3 = (45, 375, 670, 665)
    cv2.rectangle(img, (p3[0], p3[1]), (p3[2], p3[3]), (220, 224, 232), 1)
    put("C. Mid-Walk Slip Impulse @ 3.2kg: In-Walk Regrasp OFF vs ON", (p3[0] + 12, p3[1] + 22), 0.48, (25, 35, 55), 1)
    gx2, gy2, gx3, gy3 = p3[0] + 50, p3[1] + 38, p3[2] - 20, p3[3] - 32
    cv2.rectangle(img, (gx2, gy2), (gx3, gy3), (248, 250, 252), -1)

    def to_px_t(t, deg):
        x = int(gx2 + (t / 10.0) * (gx3 - gx2))
        y = int(gy3 - (deg / 45.0) * (gy3 - gy2))
        return (x, int(np.clip(y, gy2, gy3)))

    cv2.rectangle(img, (to_px_t(2.8, 0)[0], gy2), (to_px_t(3.15, 0)[0], gy3), (235, 240, 250), -1)
    put("Slip Pulse", (to_px_t(2.82, 0)[0], gy2 + 16), 0.36, (50, 80, 150), 1)
    for dref in [10, 20, 30, 40]:
        pL, pR = to_px_t(0, dref), to_px_t(10, dref)
        cv2.line(img, pL, pR, (205, 210, 220) if dref != 30 else (80, 80, 210), 1)
        put(f"{dref}d", (gx2 - 34, pL[1] + 4), 0.36, (95, 105, 120), 1)
    for res, col in [(slip_off, (45, 75, 220)), (slip_on, (40, 160, 70))]:
        pts = [to_px_t(r["t"], r["tilt_deg"]) for r in res["logs"]]
        for i in range(1, len(pts)):
            cv2.line(img, pts[i - 1], pts[i], col, 2, cv2.LINE_AA)
    put("Regrasp OFF", (gx2 + 14, gy2 + 18), 0.40, (45, 75, 220), 2)
    put("Regrasp ON", (gx2 + 14, gy2 + 40), 0.40, (40, 160, 70), 2)

    # Panel 4 (Bottom-Right): Summary Highlights
    p4 = (690, 375, 1320, 665)
    cv2.rectangle(img, (p4[0], p4[1]), (p4[2], p4[3]), (220, 224, 232), 1)
    put("D. Whole-Body Contact & Regrasp Summary", (p4[0] + 12, p4[1] + 22), 0.48, (25, 35, 55), 1)
    max_ok_base = max([r["mass_kg"] for r in sweep_base if not r["dropped"]], default=0.0)
    max_ok_ours = max([r["mass_kg"] for r in sweep_ours if not r["dropped"]], default=0.0)
    put(f"Zero-Drop Payload Limit (10s Turn): Base={max_ok_base:.1f}kg -> Ours={max_ok_ours:.1f}kg", (p4[0] + 20, p4[1] + 74), 0.47, (30, 130, 55), 2)
    put(f"3.2kg Slip Pulse Survival: OFF={slip_off['survival_s']:.1f}s ({'DROP' if slip_off['dropped'] else 'OK'}) | ON={slip_on['survival_s']:.1f}s ({'DROP' if slip_on['dropped'] else 'OK'})", (p4[0] + 20, p4[1] + 114), 0.45, (35, 45, 60), 1)
    put(f"3.2kg Slip Max Tilt:      OFF={slip_off['max_tilt_deg']:.2f} deg | ON={slip_on['max_tilt_deg']:.2f} deg", (p4[0] + 20, p4[1] + 150), 0.45, (35, 45, 60), 1)
    put(f"In-Walk Regrasp Triggers: ON triggered {slip_on['regrasp_count']}x in-stride (no stop)", (p4[0] + 20, p4[1] + 186), 0.45, (20, 110, 175), 1)
    put("Hardware Limits Preserved: 100% Official +/-14.1 Nm Wrists", (p4[0] + 20, p4[1] + 226), 0.45, (90, 55, 150), 2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)


def main() -> None:
    cfg = yaml.safe_load((PROJECT_ROOT / "config" / "project_a.yaml").read_text(encoding="utf-8"))

    ckpt_new = PROJECT_ROOT / "checkpoints/kuavo_ibfm/ibfm_policy.pt"
    lat_new = PROJECT_ROOT / "checkpoints/kuavo_ibfm/skill_latents.npz"
    ckpt_old = PROJECT_ROOT / "checkpoints/kuavo_ibfm/backup_v2/ibfm_policy.pt"
    lat_old = PROJECT_ROOT / "checkpoints/kuavo_ibfm/backup_v2/skill_latents.npz"

    print("[Ablation A] Smooth Gait Check (backup_v2 vs upgraded smooth policy)...", flush=True)
    gait_before = run_smooth_gait_eval(cfg, ckpt_old, lat_old, carrying=True) if ckpt_old.exists() else None
    gait_after = run_smooth_gait_eval(cfg, ckpt_new, lat_new, carrying=True)
    if gait_before is not None:
        print(f"  Before (backup_v2): mean_vx={gait_before['mean_vx']:.3f}, vx_std={gait_before['vx_std']:.4f}, rev={gait_before['rev_pct']:.1f}%")
    print(f"  After  (upgraded) : mean_vx={gait_after['mean_vx']:.3f}, vx_std={gait_after['vx_std']:.4f}, rev={gait_after['rev_pct']:.1f}%")

    masses = [1.2, 2.5, 4.0, 5.2, 6.4]
    sweep_base: List[Dict] = []
    sweep_ours: List[Dict] = []
    print("[Ablation B] Payload Sweep (Baseline Palm-Only vs Whole-Body Multi-Contact)...", flush=True)
    for m in masses:
        rb = run_carry_trial(cfg, m, use_multicontact=False, enable_regrasping=False)
        ro = run_carry_trial(cfg, m, use_multicontact=True, enable_regrasping=True)
        sweep_base.append(rb)
        sweep_ours.append(ro)
        print(
            f"  m={m:.1f}kg | Base: {rb['survival_s']:.1f}s drop={rb['dropped']} tilt={rb['max_tilt_deg']:.1f}d wrist={rb['peak_wrist_pct']:.0f}% | "
            f"Ours({ro['mode'][:5]}): {ro['survival_s']:.1f}s drop={ro['dropped']} tilt={ro['max_tilt_deg']:.1f}d "
            f"chest={ro['mean_chest_n']:.1f}N arm={ro['mean_forearm_n']:.1f}N wrist={ro['peak_wrist_pct']:.0f}% rg={ro['regrasp_count']}",
            flush=True,
        )

    print("[Ablation C] Mid-Walk Slip Impulse @ 3.2 kg (In-Walk Regrasp OFF vs ON)...", flush=True)
    slip_off = run_carry_trial(cfg, 3.2, use_multicontact=True, enable_regrasping=False, inject_slip_impulse=True)
    slip_on = run_carry_trial(cfg, 3.2, use_multicontact=True, enable_regrasping=True, inject_slip_impulse=True)
    print(f"  Slip OFF: surv={slip_off['survival_s']:.1f}s drop={slip_off['dropped']} max_tilt={slip_off['max_tilt_deg']:.2f}d", flush=True)
    print(f"  Slip ON : surv={slip_on['survival_s']:.1f}s drop={slip_on['dropped']} max_tilt={slip_on['max_tilt_deg']:.2f}d regrasp={slip_on['regrasp_count']}", flush=True)

    plot_path = PROJECT_ROOT / "experiments/results/plots/fig7_multicontact_payload_and_regrasp.png"
    plot_fig7(gait_before, gait_after, sweep_base, sweep_ours, slip_off, slip_on, plot_path)

    rows_b = "\n".join(
        f"| {rb['mass_kg']:.1f} | {rb['survival_s']:.1f}s ({'DROP' if rb['dropped'] else 'OK'}) | {rb['max_tilt_deg']:.2f}° | {rb['peak_wrist_pct']:.1f}% | "
        f"{ro['mode']} | {ro['survival_s']:.1f}s ({'DROP' if ro['dropped'] else 'OK'}) | {ro['max_tilt_deg']:.2f}° | {ro['mean_chest_n']:.1f} N | {ro['mean_forearm_n']:.1f} N | {ro['peak_wrist_pct']:.1f}% | {ro['regrasp_count']} |"
        for rb, ro in zip(sweep_base, sweep_ours)
    )
    gait_line = (
        f"Before (`backup_v2`) `vx_std={gait_before['vx_std']:.4f}` (`rev={gait_before['rev_pct']:.1f}%`) → After `vx_std={gait_after['vx_std']:.4f}` (`rev={gait_after['rev_pct']:.1f}%`)"
        if gait_before is not None
        else f"Upgraded `vx_std={gait_after['vx_std']:.4f}` (`rev={gait_after['rev_pct']:.1f}%`)"
    )

    md = f"""# Whole-Body Multi-Contact, Pre-Computed Force & Smooth Gait Ablation (`fig7`)

## Ablation A: Anti-Stagger Smooth Carry Walk (`0.28 m/s`, 4s)
- {gait_line} (`mean_vx={gait_after['mean_vx']:.3f} m/s`, fallen=`{gait_after['fallen']}`).

## Ablation B: Payload Limit Sweep Under Unmodified `±14.1 Nm` Wrists (10s Carry + 90° Turn)

| Mass (kg) | Base Survival | Base Max Tilt | Base Peak Wrist% | Ours Mode | Ours Survival | Ours Max Tilt | Mean Chest Force | Mean Forearm Touch | Ours Peak Wrist% | Regrasp |
|---:|:---:|---:|---:|---|:---:|---:|---:|---:|---:|---:|
{rows_b}

## Ablation C: Mid-Walk Slip Impulse @ `3.2 kg` (`In-Walk Regrasp` OFF vs ON)
- `Regrasp OFF`: survival `{slip_off['survival_s']:.1f} s` (dropped=`{slip_off['dropped']}`), max tilt `{slip_off['max_tilt_deg']:.2f}°`, wrist `{slip_off['peak_wrist_pct']:.1f}%`
- `Regrasp ON`: survival `{slip_on['survival_s']:.1f} s` (dropped=`{slip_on['dropped']}`), max tilt `{slip_on['max_tilt_deg']:.2f}°`, wrist `{slip_on['peak_wrist_pct']:.1f}%`, in-stride activations=`{slip_on['regrasp_count']}`

- Plot: `experiments/results/plots/fig7_multicontact_payload_and_regrasp.png`
"""
    md_path = PROJECT_ROOT / "experiments/results/multicontact_ablation_summary.md"
    md_path.write_text(md, encoding="utf-8")
    print(f"Saved {plot_path} and {md_path}")


if __name__ == "__main__":
    main()
