#!/usr/bin/env python3
"""Run 10 independent perturbed trials for Project A and export Appendix B logs & summary."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import List

import mujoco
import numpy as np
import yaml
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from control import DualArmIK, WholeBodyController
from perception import ToteDetector
from planning import ProjectATaskFSM, StancePlanner, TrialMetrics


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


def write_csv(results: List[TrialMetrics], out_csv: Path) -> None:
    fieldnames = [
        "trial_id",
        "seed",
        "init_x_m",
        "init_y_m",
        "init_z_m",
        "init_yaw_deg",
        "perceived_x_m",
        "perceived_y_m",
        "perceived_z_m",
        "perceived_yaw_deg",
        "perception_pos_err_mm",
        "perception_yaw_err_deg",
        "perception_ok",
        "grasp_ok",
        "carry_ok",
        "place_ok",
        "visual_place_check_ok",
        "return_home_ok",
        "overall_success",
        "place_xy_err_mm",
        "visual_place_xy_err_mm",
        "place_yaw_err_deg",
        "place_tilt_deg",
        "max_carry_tilt_deg",
        "sim_time_s",
        "wall_time_s",
        "manual_intervention",
        "failure_stage",
        "failure_reason",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            ppos = r.perceived_box_pos if len(r.perceived_box_pos) == 3 else [None, None, None]
            writer.writerow({
                "trial_id": r.trial_id,
                "seed": r.seed,
                "init_x_m": r.init_box_pos[0],
                "init_y_m": r.init_box_pos[1],
                "init_z_m": r.init_box_pos[2],
                "init_yaw_deg": r.init_box_yaw_deg,
                "perceived_x_m": ppos[0],
                "perceived_y_m": ppos[1],
                "perceived_z_m": ppos[2],
                "perceived_yaw_deg": r.perceived_box_yaw_deg,
                "perception_pos_err_mm": r.perception_pos_err_mm,
                "perception_yaw_err_deg": r.perception_yaw_err_deg,
                "perception_ok": int(r.perception_ok),
                "grasp_ok": int(r.grasp_ok),
                "carry_ok": int(r.carry_ok),
                "place_ok": int(r.place_ok),
                "visual_place_check_ok": int(r.visual_place_check_ok),
                "return_home_ok": int(r.return_home_ok),
                "overall_success": int(r.overall_success),
                "place_xy_err_mm": r.place_xy_err_mm,
                "visual_place_xy_err_mm": r.visual_place_xy_err_mm,
                "place_yaw_err_deg": r.place_yaw_err_deg,
                "place_tilt_deg": r.place_tilt_deg,
                "max_carry_tilt_deg": round(r.max_carry_tilt_deg, 2),
                "sim_time_s": r.sim_time_s,
                "wall_time_s": r.wall_time_s,
                "manual_intervention": r.manual_intervention,
                "failure_stage": r.failure_stage,
                "failure_reason": r.failure_reason,
            })


def write_summary_md(results: List[TrialMetrics], out_md: Path, cfg: dict) -> None:
    n = len(results)
    p_ok = sum(r.perception_ok for r in results)
    g_ok = sum(r.grasp_ok for r in results)
    c_ok = sum(r.carry_ok for r in results)
    pl_ok = sum(r.place_ok for r in results)
    vpl_ok = sum(r.visual_place_check_ok for r in results)
    ov_ok = sum(r.overall_success for r in results)
    interventions = sum(r.manual_intervention for r in results)

    valid_perc = [r for r in results if r.perception_ok]
    valid_place = [r for r in results if r.place_ok]
    mean_p_err = float(np.mean([r.perception_pos_err_mm for r in valid_perc])) if valid_perc else -1.0
    mean_pyaw_err = float(np.mean([r.perception_yaw_err_deg for r in valid_perc])) if valid_perc else -1.0
    mean_pl_xy = float(np.mean([r.place_xy_err_mm for r in valid_place])) if valid_place else -1.0
    mean_pl_yaw = float(np.mean([r.place_yaw_err_deg for r in valid_place])) if valid_place else -1.0
    mean_sim_t = float(np.mean([r.sim_time_s for r in results]))
    max_tilt = float(np.max([r.max_carry_tilt_deg for r in results]))

    grasp_mode = "抓取辅助 (MuJoCo Weld)" if cfg["robot"]["use_grasp_assist"] else "纯物理双掌摩擦抱取 (无抓取辅助)"

    lines = [
        "# A项目仿真重复试验汇总（附录 B 表 B.1）",
        "",
        f"- **试验次数**：{n} 次独立随机扰动试验",
        f"- **抓取模式**：{grasp_mode}",
        f"- **扰动范围**：X ∈ {cfg['trials']['perturb_x']} m，Y ∈ {cfg['trials']['perturb_y']} m，Yaw ∈ {cfg['trials']['perturb_yaw_deg']}°",
        "",
        "## 1. 关键指标汇总",
        "",
        "| 指标 | 结果 |",
        "| --- | --- |",
        f"| 识别成功率 | {p_ok}/{n} ({100.0*p_ok/n:.1f}%) |",
        f"| 抓取与抬起成功率 | {g_ok}/{n} ({100.0*g_ok/n:.1f}%) |",
        f"| 搬运成功率 | {c_ok}/{n} ({100.0*c_ok/n:.1f}%) |",
        f"| 放置成功率（真值核验） | {pl_ok}/{n} ({100.0*pl_ok/n:.1f}%) |",
        f"| 放置后头部视觉核查通过率 | {vpl_ok}/{n} ({100.0*vpl_ok/n:.1f}%) |",
        f"| 完整任务成功率（含回起点） | **{ov_ok}/{n} ({100.0*ov_ok/n:.1f}%)** |",
        f"| 平均视觉定位误差 | {mean_p_err:.2f} mm / {mean_pyaw_err:.2f}° |",
        f"| 平均放置误差（CHECK_POSITION） | {mean_pl_xy:.2f} mm / {mean_pl_yaw:.2f}° |",
        f"| 搬运过程最大倾角 | {max_tilt:.2f}° (阈值 ≤ {cfg['verification']['max_tilt_deg']}°) |",
        f"| 平均仿真耗时 | {mean_sim_t:.2f} s |",
        f"| 人工干预次数 | {interventions} |",
        "",
        "## 2. 逐次独立试验记录（表 B.1）",
        "",
        "| 编号 | 种子 | 目标初始位置/姿态 (x, y, z, yaw) | 视觉误差 | 识别 | 抓取 | 搬运 | 放置 | 放置误差 | 仿真耗时(s) | 失败阶段与说明 |",
        "| :---: | :---: | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |",
    ]
    for r in results:
        init_str = f"({r.init_box_pos[0]:.3f}, {r.init_box_pos[1]:+.3f}, {r.init_box_pos[2]:.2f}, {r.init_box_yaw_deg:+.1f}°)"
        perr = f"{r.perception_pos_err_mm:.1f}mm / {r.perception_yaw_err_deg:.2f}°" if r.perception_ok else "-"
        plerr = f"{r.place_xy_err_mm:.1f}mm / {r.place_yaw_err_deg:.1f}°" if r.place_ok else "-"
        ok_s = lambda b: "✅" if b else "❌"
        fail_note = "无" if r.overall_success else f"{r.failure_stage}: {r.failure_reason}"
        lines.append(
            f"| {r.trial_id} | {r.seed} | `{init_str}` | {perr} | {ok_s(r.perception_ok)} | "
            f"{ok_s(r.grasp_ok)} | {ok_s(r.carry_ok)} | {ok_s(r.place_ok)} | {plerr} | {r.sim_time_s:.2f} | {fail_note} |"
        )

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 10 perturbed trials for Project A.")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "config" / "project_a.yaml"))
    parser.add_argument("--out-dir", type=str, default=str(PROJECT_ROOT / "experiments" / "results"))
    parser.add_argument("--grasp-assist", action="store_true", help="Enable optional weld grasp assist.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.grasp_assist:
        cfg["robot"]["use_grasp_assist"] = True

    out_dir = Path(args.out_dir)
    perc_dir = out_dir / "perception_samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    perc_dir.mkdir(parents=True, exist_ok=True)

    scene_path = str(PROJECT_ROOT / cfg["scene"]["xml_path"])
    model = mujoco.MjModel.from_xml_path(scene_path)
    data = mujoco.MjData(model)

    detector = ToteDetector(model, cfg)
    controller = WholeBodyController(model, data, cfg)
    ik = DualArmIK(model)
    planner = StancePlanner(cfg)
    fsm = ProjectATaskFSM(model, data, cfg, detector, controller, ik, planner)

    seeds = cfg["trials"]["seeds"][: int(cfg["trials"]["num_trials"])]
    results: List[TrialMetrics] = []

    print(f"Running {len(seeds)} perturbed trials (grasp_assist={cfg['robot']['use_grasp_assist']})...")
    for idx, seed in enumerate(seeds, start=1):
        pos, yaw = sample_perturbed_pose(cfg, int(seed))
        m = fsm.run_episode(pos, yaw, trial_id=idx, seed=int(seed))
        results.append(m)

        # Save close-range perception debug overlay for every trial
        if fsm.last_close_detection is not None and fsm.last_close_detection.debug_rgb is not None:
            Image.fromarray(fsm.last_close_detection.debug_rgb).save(
                perc_dir / f"trial_{idx:02d}_seed{seed}_close.png"
            )
        if idx == 1 and fsm.last_far_detection is not None and fsm.last_far_detection.debug_rgb is not None:
            Image.fromarray(fsm.last_far_detection.debug_rgb).save(
                perc_dir / f"trial_{idx:02d}_seed{seed}_far.png"
            )

        status = "PASS" if m.overall_success else f"FAIL ({m.failure_stage})"
        print(
            f"  Trial {idx:02d} (seed={seed}): init=({pos[0]:.3f},{pos[1]:+.3f},{np.rad2deg(yaw):+.1f}deg) | "
            f"perc_err={m.perception_pos_err_mm:.1f}mm/{m.perception_yaw_err_deg:.2f}deg | "
            f"place_err={m.place_xy_err_mm:.1f}mm/{m.place_yaw_err_deg:.1f}deg | "
            f"t={m.sim_time_s:.1f}s -> {status}"
        )

    write_csv(results, out_dir / "trials_log.csv")
    with open(out_dir / "trials_log.json", "w", encoding="utf-8") as f:
        json.dump([r.__dict__ for r in results], f, indent=2, ensure_ascii=False)
    write_summary_md(results, out_dir / "summary.md", cfg)

    passed = sum(r.overall_success for r in results)
    print(f"\nCompleted {len(results)} trials: {passed}/{len(results)} passed ({100.0*passed/len(results):.1f}%).")
    print(f"Outputs written to: {out_dir}")
    detector.close()


if __name__ == "__main__":
    main()
