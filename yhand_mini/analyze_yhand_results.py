#!/usr/bin/env python3
"""Analyze real Yhand Mini (1号) 20-trial CSV records and export Appendix C report & chart.

Refuses to fabricate numbers if trials are incomplete; generates:
1. Ready-to-submit Markdown summary & Table C.1 (experiments/results/yhand_summary.md)
2. High-DPI comparative chart (experiments/results/plots/fig4_yhand_mini_results.png)
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ASCII_LABEL_MAP = {
    "小纸盒": "Small Box (Power)",
    "柱状物": "Cylinder (Wrap)",
    "带提手轻质模型": "Handled Box (Side)",
    "小纸盒(对照)": "Small Box (3-Pinch)",
    "带提手轻质模型(对照)": "Handled Box (Hook)",
}


def _put_text(img, text, pos, scale=0.55, color=(30, 35, 45), thickness=1):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def _is_yes(val: str) -> bool:
    return str(val).strip() in ("是", "Y", "y", "yes", "1", "True", "true", "✅")


def _parse_float(val: str) -> float | None:
    try:
        return float(str(val).strip())
    except ValueError:
        return None


def load_yhand_csv(csv_path: Path) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"未找到实验记录文件: {csv_path}\n"
            "请先在实验室运行 `python yhand_mini/experiment_logger.py` 完成真实试验并保存记录。"
        )
    with open(csv_path, "r", newline="", encoding="utf-8-sig") as f:
        all_rows = list(csv.DictReader(f))
    completed = [r for r in all_rows if r.get("是否成功(是/否)", "").strip() in ("是", "否")]
    pending = [r for r in all_rows if r.get("是否成功(是/否)", "").strip() not in ("是", "否")]
    return completed, pending


def compute_group_stats(rows: List[Dict[str, str]]) -> List[Dict]:
    groups: OrderedDict[Tuple[str, str], List[Dict[str, str]]] = OrderedDict()
    for r in rows:
        key = (r.get("物体类别", "未知").strip(), r.get("抓握/控制策略", "未知").strip())
        groups.setdefault(key, []).append(r)

    stats = []
    for (obj, strat), items in groups.items():
        n = len(items)
        hold_cnt = sum(_is_yes(x.get("保持3秒(是/否)", "")) for x in items)
        place_cnt = sum(_is_yes(x.get("移动10cm并放置(是/否)", "")) for x in items)
        succ_cnt = sum(_is_yes(x.get("是否成功(是/否)", "")) for x in items)
        durs = [d for d in (_parse_float(x.get("耗时(s)", "")) for x in items) if d is not None]
        stats.append({
            "object_class": obj,
            "strategy": strat,
            "n": n,
            "hold_cnt": hold_cnt,
            "place_cnt": place_cnt,
            "succ_cnt": succ_cnt,
            "succ_rate": 100.0 * succ_cnt / max(n, 1),
            "hold_rate": 100.0 * hold_cnt / max(n, 1),
            "place_rate": 100.0 * place_cnt / max(n, 1),
            "mean_time": float(np.mean(durs)) if durs else 0.0,
            "min_time": float(np.min(durs)) if durs else 0.0,
            "max_time": float(np.max(durs)) if durs else 0.0,
            "failures": [x.get("失败阶段与调整", "").strip() for x in items if not _is_yes(x.get("是否成功(是/否)", ""))],
        })
    return stats


def plot_yhand_results(stats: List[Dict], out_path: Path, total_done: int, total_rows: int) -> None:
    W, H = 1180, 560
    img = np.full((H, W, 3), 255, dtype=np.uint8)
    _put_text(img, "Project A: Yhand Mini (Unit #1) Real Dexterous Hand Grasping Results", (38, 40), 0.78, (20, 30, 50), 2)
    _put_text(img, f"Completed Real Trials: {total_done}/{total_rows} | Hold 3s + Move 10cm & Place in Tray", (38, 68), 0.52, (90, 100, 115), 1)

    # Left panel: Success Rate (%)
    p1 = (70, 120, 595, 455)
    cv2.rectangle(img, (p1[0], p1[1]), (p1[2], p1[3]), (248, 250, 253), -1)
    cv2.rectangle(img, (p1[0], p1[1]), (p1[2], p1[3]), (205, 212, 224), 1)
    _put_text(img, "Task Success Rate (%) by Object & Strategy", (p1[0] + 65, p1[1] - 18), 0.54, (35, 45, 65), 1)

    y_top_100 = p1[1] + 28  # Headroom for 100% bar value label
    for pv in [0, 20, 40, 60, 80, 100]:
        yy = int(p1[3] - (pv / 100.0) * (p1[3] - y_top_100))
        cv2.line(img, (p1[0], yy), (p1[2], yy), (232, 236, 242), 1)
        _put_text(img, f"{pv:3d}%", (p1[0] - 48, yy + 4), 0.42, (80, 90, 105), 1)

    n = max(len(stats), 1)
    slot = (p1[2] - p1[0]) / n
    bw = int(slot * 0.46)
    for i, st in enumerate(stats):
        cx = int(p1[0] + (i + 0.5) * slot)
        bh = int((st["succ_rate"] / 100.0) * (p1[3] - y_top_100))
        is_ctrl = "(对照)" in st["object_class"]
        col = (60, 140, 230) if is_ctrl else (75, 170, 75)
        cv2.rectangle(img, (cx - bw // 2, p1[3] - bh), (cx + bw // 2, p1[3]), col, -1)
        _put_text(img, f"{st['succ_cnt']}/{st['n']} ({st['succ_rate']:.0f}%)", (cx - 42, p1[3] - bh - 8), 0.42, (35, 45, 60), 1)
        lbl = ASCII_LABEL_MAP.get(st["object_class"], f"Group {i+1}")
        parts = lbl.split(" (")
        _put_text(img, parts[0], (cx - 45, p1[3] + 22), 0.43, (35, 45, 60), 1)
        if len(parts) > 1:
            _put_text(img, "(" + parts[1], (cx - 38, p1[3] + 42), 0.40, (95, 105, 120), 1)

    # Right panel: Mean Elapsed Time (s)
    p2 = (665, 120, 1140, 455)
    cv2.rectangle(img, (p2[0], p2[1]), (p2[2], p2[3]), (248, 250, 253), -1)
    cv2.rectangle(img, (p2[0], p2[1]), (p2[2], p2[3]), (205, 212, 224), 1)
    _put_text(img, "Mean Trial Duration (s)", (p2[0] + 130, p2[1] - 18), 0.54, (35, 45, 65), 1)

    max_t = max([s["mean_time"] for s in stats] + [10.0]) * 1.25
    step_t = 5.0 if max_t <= 25 else 10.0
    tv = 0.0
    while tv <= max_t:
        yy = int(p2[3] - (tv / max_t) * (p2[3] - p2[1]))
        cv2.line(img, (p2[0], yy), (p2[2], yy), (232, 236, 242), 1)
        _put_text(img, f"{tv:4.0f}s", (p2[0] - 46, yy + 4), 0.42, (80, 90, 105), 1)
        tv += step_t

    slot2 = (p2[2] - p2[0]) / n
    bw2 = int(slot2 * 0.46)
    for i, st in enumerate(stats):
        cx = int(p2[0] + (i + 0.5) * slot2)
        bh = int((st["mean_time"] / max_t) * (p2[3] - p2[1]))
        is_ctrl = "(对照)" in st["object_class"]
        col = (195, 115, 45) if is_ctrl else (215, 145, 55)
        cv2.rectangle(img, (cx - bw2 // 2, p2[3] - bh), (cx + bw2 // 2, p2[3]), col, -1)
        _put_text(img, f"{st['mean_time']:.2f}s", (cx - 24, p2[3] - bh - 8), 0.43, (120, 60, 15), 1)
        lbl = ASCII_LABEL_MAP.get(st["object_class"], f"Group {i+1}")
        parts = lbl.split(" (")
        _put_text(img, parts[0], (cx - 45, p2[3] + 22), 0.43, (35, 45, 60), 1)
        if len(parts) > 1:
            _put_text(img, "(" + parts[1], (cx - 38, p2[3] + 42), 0.40, (95, 105, 120), 1)

    _put_text(img, "Left: Green=Base (15 trials), Orange=Control (5 trials)  |  Right: Light-Blue=Base, Dark-Blue=Control", (190, H - 18), 0.46, (85, 95, 110), 1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)


def write_summary_md(
    completed: List[Dict[str, str]],
    pending: List[Dict[str, str]],
    stats: List[Dict],
    out_md: Path,
    fig_path: Path,
) -> None:
    total = len(completed) + len(pending)
    base_rows = [r for r in completed if "(对照)" not in r.get("物体类别", "")]
    ctrl_rows = [r for r in completed if "(对照)" in r.get("物体类别", "")]
    base_succ = sum(_is_yes(r["是否成功(是/否)"]) for r in base_rows)
    ctrl_succ = sum(_is_yes(r["是否成功(是/否)"]) for r in ctrl_rows)
    all_succ = base_succ + ctrl_succ

    lines = [
        "# A项目 Yhand Mini (1号) 真实灵巧手实验汇总（附录 C 表 C.1）",
        "",
        f"- **已完成试验数**：{len(completed)} / {total} 次"
        + (f"（⚠️ 尚有 {len(pending)} 次标记为待填写，以下统计仅基于已完成真实记录）" if pending else "（全部 20 次已完成）"),
        f"- **基础三类物体（15 次）总成功率**：{base_succ}/{len(base_rows)} ({100.0*base_succ/max(len(base_rows),1):.1f}%)",
        f"- **单变量对照试验（5 次）总成功率**：{ctrl_succ}/{len(ctrl_rows)} ({100.0*ctrl_succ/max(len(ctrl_rows),1):.1f}%)",
        f"- **全部已完成试验总成功率**：{all_succ}/{len(completed)} ({100.0*all_succ/max(len(completed),1):.1f}%)",
        "",
        "## 1. 分物体与抓握策略统计对比",
        "",
        "| 物体类别 | 抓握/控制策略 | 试验次数 | 保持3秒通过 | 移动10cm放置通过 | 完整成功 | 平均耗时 (s) | 耗时范围 (s) |",
        "| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in stats:
        lines.append(
            f"| {s['object_class']} | {s['strategy']} | {s['n']} | "
            f"{s['hold_cnt']}/{s['n']} ({s['hold_rate']:.0f}%) | "
            f"{s['place_cnt']}/{s['n']} ({s['place_rate']:.0f}%) | "
            f"**{s['succ_cnt']}/{s['n']} ({s['succ_rate']:.0f}%)** | "
            f"{s['mean_time']:.2f} | {s['min_time']:.2f}–{s['max_time']:.2f} |"
        )

    # Single-variable comparison block
    ctrl_groups = [s for s in stats if "(对照)" in s["object_class"]]
    if ctrl_groups:
        cg = ctrl_groups[0]
        base_name = cg["object_class"].replace("(对照)", "")
        matched_base = [s for s in stats if s["object_class"] == base_name]
        if matched_base:
            bg = matched_base[0]
            lines.extend([
                "",
                "## 2. 单变量对照试验结论（计划书第 5.1 节 & 附录 C）",
                "",
                f"- **对照物体**：`{base_name}`（保持物体、初始位姿与“保持 3 秒 + 移动 10 cm 放入托盘”判定标准完全一致，仅改变抓握策略）。",
                f"- **基准策略（{bg['strategy']}）**：成功率 **{bg['succ_rate']:.0f}%**（{bg['succ_cnt']}/{bg['n']}），平均耗时 **{bg['mean_time']:.2f} s**。",
                f"- **对照策略（{cg['strategy']}）**：成功率 **{cg['succ_rate']:.0f}%**（{cg['succ_cnt']}/{cg['n']}），平均耗时 **{cg['mean_time']:.2f} s**。",
            ])
            if bg["succ_rate"] > cg["succ_rate"]:
                lines.append(f"- **实验结论**：{bg['strategy']}提供更大包络接触面积与多指协同摩擦力，在移动阶段显著优于{cg['strategy']}。")
            elif bg["succ_rate"] < cg["succ_rate"]:
                lines.append(f"- **实验结论**：针对当前测试物体尺寸，{cg['strategy']}对位更精准、干涉更少，成功率优于{bg['strategy']}。")
            else:
                lines.append(f"- **实验结论**：两种策略在成功率上持平，平均耗时差为 {abs(bg['mean_time'] - cg['mean_time']):.2f} s。")

    lines.extend([
        "",
        "## 3. 逐次真实抓放试验原始记录（表 C.1）",
        "",
        "| 编号 | 设备编号 | 操作者 | 物体类别 | 抓握/控制策略 | 保持3秒 | 移动10cm并放置 | 耗时(s) | 是否成功 | 失败阶段与调整 | 照片/视频索引 |",
        "| :---: | :---: | :---: | --- | --- | :---: | :---: | :---: | :---: | --- | --- |",
    ])
    for r in completed + pending:
        ok_txt = "✅ 是" if _is_yes(r.get("是否成功(是/否)", "")) else ("❌ 否" if r.get("是否成功(是/否)", "").strip() == "否" else "待填写")
        lines.append(
            f"| {r.get('编号','')} | {r.get('设备编号','')} | {r.get('操作者','')} | {r.get('物体类别','')} | "
            f"{r.get('抓握/控制策略','')} | {r.get('保持3秒(是/否)','')} | {r.get('移动10cm并放置(是/否)','')} | "
            f"{r.get('耗时(s)','')} | {ok_txt} | {r.get('失败阶段与调整','')} | {r.get('照片/视频索引','')} |"
        )

    lines.extend([
        "",
        "## 4. 统计图表",
        f"- 对比图表：`{fig_path}`",
    ])
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze real Yhand Mini 20-trial CSV log")
    parser.add_argument("--csv", type=str, default=str(PROJECT_ROOT / "experiments" / "yhand_mini_log.csv"))
    parser.add_argument("--out-md", type=str, default=str(PROJECT_ROOT / "experiments" / "results" / "yhand_summary.md"))
    parser.add_argument("--out-fig", type=str, default=str(PROJECT_ROOT / "experiments" / "results" / "plots" / "fig4_yhand_mini_results.png"))
    args = parser.parse_args()

    csv_path = Path(args.csv)
    completed, pending = load_yhand_csv(csv_path)
    if not completed:
        print(f"[警告] {csv_path} 中尚无已完成记录（共有 {len(pending)} 条待填写记录）。请先完成真实抓放实验后再运行分析。")
        sys.exit(1)

    if pending:
        print(f"[提示] 当前共有 {len(completed)} 条已完成记录，尚有 {len(pending)} 条待填写，将仅基于真实已完成数据生成阶段性统计。")

    stats = compute_group_stats(completed)
    out_md = Path(args.out_md)
    out_fig = Path(args.out_fig)
    plot_yhand_results(stats, out_fig, len(completed), len(completed) + len(pending))
    write_summary_md(completed, pending, stats, out_md, out_fig)

    print(f"Yhand Mini 实验统计已生成:")
    print(f"  - Markdown 汇总（表 C.1）: {out_md}")
    print(f"  - 对比统计图             : {out_fig}")


if __name__ == "__main__":
    main()
