#!/usr/bin/env python3
"""Interactive bench experiment runner & Appendix C logger for Yhand Mini (1号).

Strictly implements Section 5 & Appendix C (Table C.1) of the course specification:
- 3 object classes x 5 repeats = 15 trials + 5 single-variable control trials = 20 trials
- Pre-run Section 5.2 safety checklist confirmation
- Live 3.0-second hold countdown timer + move-and-place elapsed timer
- Optional automatic serial actuation via YhandMiniDriver (--port) or --manual mode
- Immediate CSV flush after every trial with --resume support (never overwrites real rows)
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from yhand_mini.yhand_driver import DEFAULT_CONFIG_PATH, YhandMiniDriver

CSV_FIELDNAMES = [
    "编号",
    "设备编号",
    "操作者",
    "物体类别",
    "抓握/控制策略",
    "保持3秒(是/否)",
    "移动10cm并放置(是/否)",
    "耗时(s)",
    "是否成功(是/否)",
    "失败阶段与调整",
    "照片/视频索引",
]


def build_20_trial_plan(cfg: Dict, control_mode: str) -> List[Dict]:
    plan_cfg = cfg["experiment_plan"]
    trials: List[Dict] = []
    tid = 1
    for blk in plan_cfg["base_trials"]:
        for _ in range(int(blk["repeats"])):
            trials.append({
                "编号": tid,
                "物体类别": blk["object_class"],
                "抓握/控制策略": blk["strategy_name"],
                "preset": blk["preset"],
            })
            tid += 1

    ctrl_blk = plan_cfg["control_modes"][control_mode]
    for _ in range(int(ctrl_blk["repeats"])):
        trials.append({
            "编号": tid,
            "物体类别": ctrl_blk["object_class"],
            "抓握/控制策略": ctrl_blk["strategy_name"],
            "preset": ctrl_blk["preset"],
        })
        tid += 1
    return trials


def load_existing_rows(csv_path: Path) -> Dict[int, Dict[str, str]]:
    if not csv_path.exists():
        return {}
    rows: Dict[int, Dict[str, str]] = {}
    with open(csv_path, "r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for r in reader:
            try:
                idx = int(r["编号"])
                rows[idx] = r
            except (KeyError, ValueError):
                continue
    return rows


def flush_csv(csv_path: Path, rows_by_id: Dict[int, Dict[str, str]], device_id: str, plan: List[Dict]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        for item in plan:
            tid = item["编号"]
            if tid in rows_by_id:
                writer.writerow(rows_by_id[tid])
            else:
                writer.writerow({
                    "编号": tid,
                    "设备编号": device_id,
                    "操作者": "",
                    "物体类别": item["物体类别"],
                    "抓握/控制策略": item["抓握/控制策略"],
                    "保持3秒(是/否)": "",
                    "移动10cm并放置(是/否)": "",
                    "耗时(s)": "",
                    "是否成功(是/否)": "待填写",
                    "失败阶段与调整": "",
                    "照片/视频索引": "",
                })


def prompt_yes_no(prompt: str, default: bool = True) -> bool:
    hint = "[Y/n]" if default else "[y/N]"
    while True:
        ans = input(f"{prompt} {hint}: ").strip().lower()
        if not ans:
            return default
        if ans in ("y", "yes", "1", "是"):
            return True
        if ans in ("n", "no", "0", "否"):
            return False
        print("  请输入 y/是 或 n/否。")


def run_safety_checklist() -> bool:
    print("\n" + "=" * 64)
    print("  Yhand Mini (1号) 实验前安全自检（依据计划书 5.2 节）")
    print("=" * 64)
    checks = [
        "1. 仅使用随附电源和商家指定连接方式，未带电插拔舵机线。",
        "2. 待抓物体均为轻质教学道具（纸盒/柱状物/轻质模型），无重物、尖锐物或液体。",
        "3. 已在桌面贴好起点标志线、10 cm 移动标尺与目标托盘，实验全程有人看管。",
        "4. 若出现舵机堵转、异响、过热或线材异常，立即断电中止。",
    ]
    for c in checks:
        print("  " + c)
    return prompt_yes_no("\n确认以上安全规范均已落实，开始实验？", default=True)


def run_countdown(seconds: float) -> None:
    """Live 3.0s hold countdown display."""
    t0 = time.perf_counter()
    while True:
        elapsed = time.perf_counter() - t0
        rem = max(0.0, seconds - elapsed)
        sys.stdout.write(f"\r  [保持计时] 倒计时: {rem:4.1f} s / {seconds:.1f} s  (请保持悬空抓握，勿手扶) ")
        sys.stdout.flush()
        if rem <= 0.0:
            break
        time.sleep(0.1)
    print("\n  [保持计时] 3.0 秒保持结束！请移动约 10 cm 并准备放入托盘。")


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive 20-trial Yhand Mini bench experiment logger")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--csv", type=str, default=str(PROJECT_ROOT / "experiments" / "yhand_mini_log.csv"))
    parser.add_argument("--operator", type=str, default="", help="Operator name for Table C.1")
    parser.add_argument("--control-mode", type=str, default="box_pinch", choices=["box_pinch", "handle_hook"])
    parser.add_argument("--manual", action="store_true", help="Manual/vendor-GUI control mode (timer & logger only)")
    parser.add_argument("--port", type=str, default=None, help="Serial port (e.g. /dev/ttyUSB0) or 'auto'")
    parser.add_argument("--protocol", type=str, default=None, choices=["ascii_pwm", "hiwonder_hex", "dry_run"])
    parser.add_argument("--dry-run", action="store_true", help="Simulate serial frames without plugged hardware")
    parser.add_argument("--resume", action="store_true", help="Resume from first unfinished row in CSV")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device_id = str(cfg["hardware"]["device_id"])
    hold_sec = float(cfg["experiment_plan"]["hold_seconds"])
    plan = build_20_trial_plan(cfg, args.control_mode)
    csv_path = Path(args.csv)

    operator = args.operator.strip()
    if not operator:
        operator = input("请输入本次实验操作者姓名: ").strip() or "未填写"

    if not run_safety_checklist():
        print("已取消实验。")
        return

    rows_by_id = load_existing_rows(csv_path) if args.resume else {}
    if not csv_path.exists() or not args.resume:
        flush_csv(csv_path, rows_by_id, device_id, plan)

    driver: Optional[YhandMiniDriver] = None
    if not args.manual:
        driver = YhandMiniDriver(
            config=cfg,
            port=args.port,
            protocol=args.protocol,
            dry_run=args.dry_run,
        )
        print(driver.connect())
        driver.open_all(wait=True)
    else:
        print("[Manual Mode] 使用官方上位机/示教器控制灵巧手，本脚本负责流程提示、3 秒倒计时与表 C.1 记录。")

    try:
        for item in plan:
            tid = item["编号"]
            existing = rows_by_id.get(tid)
            if args.resume and existing and existing.get("是否成功(是/否)") in ("是", "否"):
                continue

            print("\n" + "-" * 64)
            print(f"  第 {tid:02d} / 20 次试验 | 物体: {item['物体类别']} | 策略: {item['抓握/控制策略']}")
            if tid == 16:
                print(f"  [对照试验提醒] {cfg['experiment_plan']['control_modes'][args.control_mode]['description']}")
                print("  请确保物体初始摆放位置与基准组严格一致，仅改变抓握姿态/策略！")
            print("-" * 64)

            if driver is not None:
                driver.open_all(wait=True)
            input("  步骤 1: 将物体摆放在起点位置，手掌就位（开始录像）后按 [Enter] 执行抓取...")

            t_start = time.perf_counter()
            if driver is not None:
                driver.apply_preset(item["preset"], wait=True)
            else:
                input("  步骤 2: 请在上位机触发【" + item["抓握/控制策略"] + "】闭合，抓稳抬起后按 [Enter] 开始 3 秒计时...")

            run_countdown(hold_sec)
            input("  步骤 3: 移动约 10 cm 并放入指定托盘后，按 [Enter] 张开复位并结束计时...")

            if driver is not None:
                driver.open_all(wait=True)
            elapsed_s = round(time.perf_counter() - t_start, 2)
            print(f"  [耗时统计] 本次试验总耗时: {elapsed_s:.2f} s")

            hold_ok = prompt_yes_no("  判定 1: 物体是否稳定保持 3 秒未掉落？", default=True)
            place_ok = prompt_yes_no("  判定 2: 是否成功移动约 10 cm 并放入指定托盘？", default=True)
            intervened = prompt_yes_no("  判定 3: 过程中是否发生【中途掉落】或【人工扶正】？", default=False)
            overall_ok = hold_ok and place_ok and (not intervened)

            fail_note = ""
            if not overall_ok:
                fail_note = input("  请如实记录失败阶段与原因（如 闭合滑脱/保持2s掉落/放置倾倒/策略微调）: ").strip() or "未填写原因"
            else:
                extra = input("  备注（可选，直接回车跳过）: ").strip()
                fail_note = extra if extra else "无"

            default_media = f"yhand_T{tid:02d}.mp4"
            media_idx = input(f"  照片/视频索引 [默认 {default_media}]: ").strip() or default_media

            rows_by_id[tid] = {
                "编号": str(tid),
                "设备编号": device_id,
                "操作者": operator,
                "物体类别": item["物体类别"],
                "抓握/控制策略": item["抓握/控制策略"],
                "保持3秒(是/否)": "是" if hold_ok else "否",
                "移动10cm并放置(是/否)": "是" if place_ok else "否",
                "耗时(s)": f"{elapsed_s:.2f}",
                "是否成功(是/否)": "是" if overall_ok else "否",
                "失败阶段与调整": fail_note,
                "照片/视频索引": media_idx,
            }
            flush_csv(csv_path, rows_by_id, device_id, plan)
            print(f"  [已保存] 第 {tid:02d} 次记录已实时写入 {csv_path} -> {'✅ 成功' if overall_ok else '❌ 失败'}")

        print(f"\n全部 20 次试验记录已保存至: {csv_path}")
        print(f"接下来可运行分析脚本生成报告与图表:\n  python yhand_mini/analyze_yhand_results.py --csv {csv_path}")
    except KeyboardInterrupt:
        print("\n[中断] 检测到 Ctrl+C，正在执行安全张开并保留已完成记录...")
        if driver is not None:
            driver.emergency_stop_and_release()
    finally:
        if driver is not None:
            driver.close()


if __name__ == "__main__":
    main()
