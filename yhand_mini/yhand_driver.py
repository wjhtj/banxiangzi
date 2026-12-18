#!/usr/bin/env python3
"""Hardware serial driver & calibration CLI for Yhand Mini (1号) dexterous hand.

Supports:
- Auto-detection of /dev/ttyUSB* and /dev/ttyACM* serial ports
- Pluggable protocols:
  - ascii_pwm   : #<id>P<val>T<ms>\r\n (common Arduino/STM32/Hiwonder text controllers)
  - hiwonder_hex: 0x55 0x55 <len> 0x03 <count> <t_lo> <t_hi> [<id> <p_lo> <p_hi>]...
  - dry_run     : Logs exact encoded ASCII/HEX frames without requiring physical USB hardware
- Per-channel safe PWM clamping to prevent mechanical stall / overheating (Sec 5.2)
"""

from __future__ import annotations

import argparse
import glob
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import serial
import serial.tools.list_ports
import yaml


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config_yhand.yaml"


def list_candidate_ports() -> List[str]:
    """Return available USB/ACM serial ports sorted deterministically."""
    ports = [p.device for p in serial.tools.list_ports.comports()]
    extra = glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*")
    merged = sorted(set(ports + extra))
    # Prioritize ttyUSB / ttyACM over generic ttyS* ports
    usb_first = [p for p in merged if ("ttyUSB" in p or "ttyACM" in p)]
    others = [p for p in merged if p not in usb_first]
    return usb_first + others


class YhandMiniDriver:
    """Safe multi-protocol serial controller for Yhand Mini 5-finger bionic hand."""

    def __init__(
        self,
        config: Optional[Dict] = None,
        config_path: Optional[Path] = None,
        port: Optional[str] = None,
        baudrate: Optional[int] = None,
        protocol: Optional[str] = None,
        dry_run: bool = False,
    ):
        if config is None:
            cfg_file = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
            with open(cfg_file, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f)

        self.cfg = config
        hcfg = config["hardware"]
        self.channels: Dict[str, Dict] = config["channels"]
        self.presets: Dict[str, Dict] = config["presets"]

        self.protocol = str(protocol or hcfg.get("protocol", "ascii_pwm")).lower()
        if dry_run:
            self.protocol = "dry_run"
        self.baudrate = int(baudrate or hcfg.get("baudrate", 9600))
        self.default_move_ms = int(hcfg.get("move_time_ms", 800))
        self.timeout_s = float(hcfg.get("timeout_s", 1.0))

        self.port_arg = str(port or hcfg.get("port", "auto"))
        self.resolved_port: Optional[str] = None
        self.ser: Optional[serial.Serial] = None
        self.last_positions: Dict[str, int] = {
            name: int(ch["open_pos"]) for name, ch in self.channels.items()
        }

    def connect(self) -> str:
        """Open serial port (or enter dry-run mode). Returns status message."""
        if self.protocol == "dry_run":
            self.resolved_port = "DRY_RUN"
            return "[YhandDriver] Running in DRY-RUN mode (no physical serial port opened)."

        target_port = self.port_arg
        if target_port == "auto":
            candidates = [p for p in list_candidate_ports() if ("ttyUSB" in p or "ttyACM" in p)]
            if not candidates:
                raise RuntimeError(
                    "未检测到 /dev/ttyUSB* 或 /dev/ttyACM* 串口设备。"
                    "请检查 Yhand Mini USB 数据线是否插紧（Linux 需确认当前用户在 dialout 组），"
                    "或加上 --dry-run 先进行离线指令预演。"
                )
            target_port = candidates[0]

        self.ser = serial.Serial(target_port, self.baudrate, timeout=self.timeout_s)
        time.sleep(1.2)  # Wait for MCU UART/USB-CDC reset settle
        self.resolved_port = target_port
        return f"[YhandDriver] Connected: {target_port} @ {self.baudrate} baud (protocol={self.protocol})"

    def close(self) -> None:
        if self.ser is not None and self.ser.is_open:
            self.ser.close()
        self.ser = None

    def __enter__(self) -> "YhandMiniDriver":
        self.connect()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def clamp_channel(self, finger: str, value: int) -> int:
        if finger not in self.channels:
            raise KeyError(f"Unknown finger channel '{finger}'. Expected one of {list(self.channels.keys())}")
        ch = self.channels[finger]
        lo, hi = int(ch["safe_min"]), int(ch["safe_max"])
        clamped = int(max(lo, min(hi, int(value))))
        if clamped != int(value):
            print(f"[Safety Clamp] {finger} target {value} clamped to [{lo}, {hi}] -> {clamped}")
        return clamped

    def build_ascii_frame(self, targets: Dict[str, int], move_time_ms: int) -> bytes:
        parts = []
        for finger, val in targets.items():
            sid = int(self.channels[finger]["id"])
            parts.append(f"#{sid}P{int(val)}")
        frame_str = "".join(parts) + f"T{int(move_time_ms)}\r\n"
        return frame_str.encode("ascii")

    def build_hiwonder_hex_frame(self, targets: Dict[str, int], move_time_ms: int) -> bytes:
        """Standard Hiwonder / LeArm multi-servo frame: 0x55 0x55 <len> 0x03 <cnt> <tL> <tH> (<id> <pL> <pH>)..."""
        count = len(targets)
        length = 5 + 3 * count
        t_lo = int(move_time_ms) & 0xFF
        t_hi = (int(move_time_ms) >> 8) & 0xFF
        payload = [0x55, 0x55, length, 0x03, count, t_lo, t_hi]
        for finger, val in targets.items():
            sid = int(self.channels[finger]["id"])
            p_lo = int(val) & 0xFF
            p_hi = (int(val) >> 8) & 0xFF
            payload.extend([sid, p_lo, p_hi])
        return bytes(payload)

    def send_positions(
        self,
        positions: Dict[str, int],
        move_time_ms: Optional[int] = None,
        wait: bool = True,
    ) -> Tuple[Dict[str, int], bytes]:
        """Safely clamp and transmit finger servo positions."""
        t_ms = int(move_time_ms if move_time_ms is not None else self.default_move_ms)
        t_ms = max(150, min(5000, t_ms))

        safe_targets: Dict[str, int] = {}
        for finger in self.channels:
            raw = positions.get(finger, self.last_positions[finger])
            safe_targets[finger] = self.clamp_channel(finger, int(raw))

        ascii_bytes = self.build_ascii_frame(safe_targets, t_ms)
        hex_bytes = self.build_hiwonder_hex_frame(safe_targets, t_ms)

        if self.protocol == "dry_run":
            hex_str = " ".join(f"{b:02X}" for b in hex_bytes)
            print(f"[DRY-RUN] targets={safe_targets} | ascii={ascii_bytes.decode().strip()} | hex=[{hex_str}]")
        elif self.protocol == "ascii_pwm":
            if self.ser is None or not self.ser.is_open:
                raise RuntimeError("Serial port is not open. Call connect() first.")
            self.ser.write(ascii_bytes)
            self.ser.flush()
        elif self.protocol == "hiwonder_hex":
            if self.ser is None or not self.ser.is_open:
                raise RuntimeError("Serial port is not open. Call connect() first.")
            self.ser.write(hex_bytes)
            self.ser.flush()
        else:
            raise ValueError(f"Unsupported protocol '{self.protocol}'")

        self.last_positions.update(safe_targets)
        if wait:
            time.sleep(t_ms / 1000.0 + 0.08)
        return safe_targets, (hex_bytes if self.protocol == "hiwonder_hex" else ascii_bytes)

    def set_finger(self, finger: str, value: int, move_time_ms: Optional[int] = None, wait: bool = True) -> None:
        self.send_positions({finger: int(value)}, move_time_ms=move_time_ms, wait=wait)

    def apply_preset(self, preset_name: str, wait: bool = True) -> Dict[str, int]:
        if preset_name not in self.presets:
            raise KeyError(f"Unknown preset '{preset_name}'. Available: {list(self.presets.keys())}")
        p = self.presets[preset_name]
        t_ms = int(p.get("move_time_ms", self.default_move_ms))
        print(f"[Preset] {preset_name}: {p.get('description', '')}")
        targets, _ = self.send_positions(p["positions"], move_time_ms=t_ms, wait=wait)
        return targets

    def open_all(self, wait: bool = True) -> None:
        """Reset all fingers smoothly to calibrated open position."""
        self.apply_preset("open", wait=wait)

    def emergency_stop_and_release(self) -> None:
        """Safety helper: command all fingers open immediately (do NOT hot-unplug powered servos)."""
        print("[EMERGENCY RELEASE] Opening all fingers to safe open_pos...")
        open_pos = {f: int(ch["open_pos"]) for f, ch in self.channels.items()}
        try:
            self.send_positions(open_pos, move_time_ms=500, wait=False)
        except Exception as exc:
            print(f"[EMERGENCY RELEASE WARNING] Failed sending open command: {exc}")

    def run_calibration_wizard(self) -> None:
        """Interactive per-channel calibration per Section 5.1 ('舵机校准、基础动作调用')."""
        print("\n=== Yhand Mini 舵机安全校准向导 ===")
        print("安全检查（5.2 节）：请确认使用随附电源、手指前方无障碍物、无尖锐物。")
        self.open_all(wait=True)

        for finger, ch in self.channels.items():
            label = ch["label"]
            sid = ch["id"]
            open_v = int(ch["open_pos"])
            mid_v = int(0.5 * (open_v + int(ch["safe_max"])))
            print(f"\n[测试通道 {sid}: {finger} ({label})] 张开={open_v} -> 轻屈={mid_v} -> 复位={open_v}")
            self.set_finger(finger, mid_v, move_time_ms=700, wait=True)
            self.set_finger(finger, open_v, move_time_ms=700, wait=True)
            ans = input(f"  通道 {sid} ({label}) 动作是否顺畅、无异响/顶死？[Y/n]: ").strip().lower()
            if ans == "n":
                self.emergency_stop_and_release()
                print("已执行安全张开复位！请立即断电检查机械连杆或舵机限位后再试。")
                return
        print("\n[校准完成] 全部 5 路通道自检正常，可开始基础动作调用与正式抓取试验。")


def main() -> None:
    parser = argparse.ArgumentParser(description="Yhand Mini (1号) Serial Driver & Calibration CLI")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--port", type=str, default=None, help="Serial port (e.g. /dev/ttyUSB0) or 'auto'")
    parser.add_argument("--baudrate", type=int, default=None)
    parser.add_argument("--protocol", type=str, default=None, choices=["ascii_pwm", "hiwonder_hex", "dry_run"])
    parser.add_argument("--dry-run", action="store_true", help="Simulate frames without physical serial port")
    parser.add_argument("--list-ports", action="store_true", help="List detected serial ports and exit")
    parser.add_argument("--calibrate", action="store_true", help="Run interactive 5-finger calibration check")
    parser.add_argument("--preset", type=str, default="", help="Send a single named preset from config_yhand.yaml")
    parser.add_argument("--test-sequence", action="store_true", help="Cycle through Project A presets safely")
    args = parser.parse_args()

    if args.list_ports:
        ports = list_candidate_ports()
        print("Detected serial ports:", ports if ports else "(none)")
        return

    with YhandMiniDriver(
        config_path=Path(args.config),
        port=args.port,
        baudrate=args.baudrate,
        protocol=args.protocol,
        dry_run=args.dry_run,
    ) as drv:
        print(f"Port status: {drv.resolved_port}")
        if args.calibrate:
            drv.run_calibration_wizard()
        elif args.preset:
            drv.apply_preset(args.preset)
        elif args.test_sequence:
            for p in ["open", "power_grasp", "open", "wrap_cylinder", "open", "box_side_grasp", "open", "pinch_3finger", "open"]:
                drv.apply_preset(p)
        else:
            print("Available presets:", list(drv.presets.keys()))
            drv.open_all()


if __name__ == "__main__":
    main()
