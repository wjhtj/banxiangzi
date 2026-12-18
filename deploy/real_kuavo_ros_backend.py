#!/usr/bin/env python3
"""Real-robot ROS 2 / ROS 1 HAL bridge for Leju Kuavo 4 Pro (kuavo-ros-opensource).

Publishes / subscribes to official Kuavo ROS topics:
  - Pub: /cmd_vel                 (geometry_msgs/Twist)
  - Pub: /kuavo_arm_traj          (sensor_msgs/JointState, 14 arm joints in degrees)
  - Pub: /robot_head_motion_data  (kuavo_msgs/robotHeadMotionData or Float64MultiArray)
  - Sub: /odom                    (nav_msgs/Odometry)
  - Sub: /camera/color/image_raw & /camera/aligned_depth_to_color/image_raw
  - Sub: /global_camera/color/image_raw

Supports `--dry-run` verification off-robot without ROS installed.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from deploy.robot_interface import KuavoRobotInterface, OdometryReading, SafetyGuard, SafetyLimits

DEFAULT_SIM2REAL_CFG = Path(__file__).resolve().parent / "sim2real_config.yaml"


def _quat_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return float(math.atan2(siny_cosp, cosy_cosp))


class RealKuavoROSBackend(KuavoRobotInterface):
    """Production ROS 2 (rclpy) / ROS 1 (rospy) bridge with SafetyGuard & dry-run verification."""

    def __init__(self, config_path: Path = DEFAULT_SIM2REAL_CFG, dry_run: bool = False):
        with open(config_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        rcfg = self.cfg["ros"]
        self.topics = rcfg["topics"]
        self.arm_in_deg = (str(rcfg.get("arm_angle_unit", "deg")).lower() == "deg")
        self.head_in_deg = (str(rcfg.get("head_angle_unit", "deg")).lower() == "deg")
        self.middleware = "dry_run" if dry_run else str(rcfg.get("middleware", "auto")).lower()

        scfg = self.cfg["safety"]
        self.guard = SafetyGuard(SafetyLimits(
            max_vx_mps=float(scfg["max_vx_mps"]),
            max_vy_mps=float(scfg["max_vy_mps"]),
            max_wz_rps=float(scfg["max_wz_rps"]),
            carry_max_vx_mps=float(scfg["carry_max_vx_mps"]),
            carry_max_vy_mps=float(scfg["carry_max_vy_mps"]),
            carry_max_wz_rps=float(scfg["carry_max_wz_rps"]),
            max_arm_joint_rate_rps=float(scfg["max_arm_joint_rate_rps"]),
            watchdog_timeout_s=float(scfg["watchdog_timeout_s"]),
            geofence_xy=tuple(float(x) for x in scfg["geofence_xy"]),
        ))

        self.backend_kind: str = "dry_run"
        self._node = None
        self._pub_cmd_vel = None
        self._pub_arm = None
        self._pub_head = None
        self._latest_odom = OdometryReading(0.0, np.zeros(3), np.zeros(3))
        self.last_est_pose: Optional[np.ndarray] = None
        self.dry_log: list[str] = []

    def connect(self) -> None:
        if self.middleware == "dry_run":
            self.backend_kind = "dry_run"
            print("[RealKuavoROSBackend] Connected in DRY-RUN mode (no ROS master required).")
            return

        # Try ROS 2 (rclpy) first, then ROS 1 (rospy)
        if self.middleware in ("auto", "ros2"):
            try:
                import rclpy
                from geometry_msgs.msg import Twist
                from nav_msgs.msg import Odometry
                from sensor_msgs.msg import JointState

                if not rclpy.ok():
                    rclpy.init()
                self._node = rclpy.create_node(self.cfg["ros"]["node_name"])
                self._pub_cmd_vel = self._node.create_publisher(Twist, self.topics["cmd_vel"], 10)
                self._pub_arm = self._node.create_publisher(JointState, self.topics["arm_traj"], 10)
                try:
                    from kuavo_msgs.msg import robotHeadMotionData
                    self._pub_head = self._node.create_publisher(robotHeadMotionData, self.topics["head_motion"], 10)
                    self._head_msg_cls = robotHeadMotionData
                except ImportError:
                    from std_msgs.msg import Float64MultiArray
                    self._pub_head = self._node.create_publisher(Float64MultiArray, self.topics["head_motion"], 10)
                    self._head_msg_cls = Float64MultiArray

                self._node.create_subscription(Odometry, self.topics["odom"], self._on_odom_ros, 10)
                self._twist_cls = Twist
                self._joint_state_cls = JointState
                self.backend_kind = "ros2"
                print(f"[RealKuavoROSBackend] Connected via ROS 2 (rclpy) to {self.topics}")
                return
            except ImportError:
                if self.middleware == "ros2":
                    raise RuntimeError("ROS 2 (rclpy) not found in current environment.")

        if self.middleware in ("auto", "ros1"):
            try:
                import rospy
                from geometry_msgs.msg import Twist
                from nav_msgs.msg import Odometry
                from sensor_msgs.msg import JointState

                rospy.init_node(self.cfg["ros"]["node_name"], anonymous=True)
                self._pub_cmd_vel = rospy.Publisher(self.topics["cmd_vel"], Twist, queue_size=10)
                self._pub_arm = rospy.Publisher(self.topics["arm_traj"], JointState, queue_size=10)
                try:
                    from kuavo_msgs.msg import robotHeadMotionData
                    self._pub_head = rospy.Publisher(self.topics["head_motion"], robotHeadMotionData, queue_size=10)
                    self._head_msg_cls = robotHeadMotionData
                except ImportError:
                    from std_msgs.msg import Float64MultiArray
                    self._pub_head = rospy.Publisher(self.topics["head_motion"], Float64MultiArray, queue_size=10)
                    self._head_msg_cls = Float64MultiArray

                rospy.Subscriber(self.topics["odom"], Odometry, self._on_odom_ros, queue_size=10)
                self._twist_cls = Twist
                self._joint_state_cls = JointState
                self.backend_kind = "ros1"
                print(f"[RealKuavoROSBackend] Connected via ROS 1 (rospy) to {self.topics}")
                return
            except ImportError:
                if self.middleware == "ros1":
                    raise RuntimeError("ROS 1 (rospy) not found in current environment.")

        raise RuntimeError(
            "未检测到 ROS 2 (rclpy) 或 ROS 1 (rospy)。请在真机 Kuavo 上位机 ROS 环境中运行，或传入 --dry-run 做离线联调检查。"
        )

    def _on_odom_ros(self, msg) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        v = msg.twist.twist.linear
        w = msg.twist.twist.angular
        yaw = _quat_to_yaw(q.x, q.y, q.z, q.w)
        self._latest_odom = OdometryReading(
            timestamp_s=time.monotonic(),
            pose_xy_yaw=np.array([p.x, p.y, yaw], dtype=float),
            vel_body=np.array([v.x, v.y, w.z], dtype=float),
        )

    def spin_once(self) -> None:
        if self.backend_kind == "ros2" and self._node is not None:
            import rclpy
            rclpy.spin_once(self._node, timeout_sec=0.002)

    def disconnect(self) -> None:
        self.emergency_stop()
        if self.backend_kind == "ros2" and self._node is not None:
            import rclpy
            self._node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()

    def get_odometry(self) -> OdometryReading:
        self.spin_once()
        return self._latest_odom

    def send_cmd_vel(self, vx: float, vy: float, wz: float, dt: float, carrying: bool = False) -> None:
        cvx, cvy, cwz = self.guard.filter_cmd_vel(vx, vy, wz, est_pose=self.last_est_pose, carrying=carrying)
        if self.backend_kind == "dry_run":
            line = f"[DRY-PUB {self.topics['cmd_vel']}] linear=({cvx:+.3f}, {cvy:+.3f}, 0.0) angular=(0.0, 0.0, {cwz:+.3f})"
            self.dry_log.append(line)
            return

        msg = self._twist_cls()
        msg.linear.x = cvx
        msg.linear.y = cvy
        msg.angular.z = cwz
        self._pub_cmd_vel.publish(msg)

    def send_arm_targets(self, q_left_rad: np.ndarray, q_right_rad: np.ndarray, dt: float) -> None:
        ql, qr = self.guard.filter_arm_targets(q_left_rad, q_right_rad, dt)
        joint14 = np.concatenate([ql, qr])
        vals = np.rad2deg(joint14) if self.arm_in_deg else joint14

        if self.backend_kind == "dry_run":
            line = f"[DRY-PUB {self.topics['arm_traj']}] unit={'deg' if self.arm_in_deg else 'rad'} vals={np.round(vals, 2).tolist()}"
            self.dry_log.append(line)
            return

        msg = self._joint_state_cls()
        msg.name = [f"zarm_l{i}_joint" for i in range(1, 8)] + [f"zarm_r{i}_joint" for i in range(1, 8)]
        msg.position = vals.tolist()
        self._pub_arm.publish(msg)

    def send_head_angles(self, yaw_rad: float, pitch_rad: float) -> None:
        vals = [float(np.rad2deg(yaw_rad)), float(np.rad2deg(pitch_rad))] if self.head_in_deg else [float(yaw_rad), float(pitch_rad)]
        if self.backend_kind == "dry_run":
            line = f"[DRY-PUB {self.topics['head_motion']}] joint_data={np.round(vals, 2).tolist()}"
            self.dry_log.append(line)
            return

        msg = self._head_msg_cls()
        if hasattr(msg, "joint_data"):
            msg.joint_data = vals
        else:
            msg.data = vals
        self._pub_head.publish(msg)

    def emergency_stop(self) -> None:
        self.send_cmd_vel(0.0, 0.0, 0.0, dt=0.01, carrying=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Real Kuavo 4 Pro ROS Bridge Self-Check")
    parser.add_argument("--config", type=str, default=str(DEFAULT_SIM2REAL_CFG))
    parser.add_argument("--dry-run", action="store_true", help="Verify SafetyGuard & ROS payload formatting off-robot")
    args = parser.parse_args()

    backend = RealKuavoROSBackend(config_path=Path(args.config), dry_run=args.dry_run)
    backend.connect()
    try:
        # 1. Verify SafetyGuard clamps excessive speed & geofence
        backend.last_est_pose = np.array([0.0, 0.0, 0.0])
        backend.send_cmd_vel(1.20, -0.80, 2.00, dt=0.01, carrying=True)
        # 2. Verify arm rate limiting (should clamp big jump to 0.85 rad/s * 0.02s = 0.017 rad)
        backend.send_arm_targets(np.zeros(7), np.zeros(7), dt=0.02)
        backend.send_arm_targets(np.full(7, 1.0), np.full(7, -1.0), dt=0.02)
        # 3. Verify head degree conversion
        backend.send_head_angles(np.deg2rad(15.0), np.deg2rad(20.0))
        backend.emergency_stop()
        for line in backend.dry_log:
            print(line)
        print(f"SafetyGuard clamp_events={backend.guard.clamp_events}")
    finally:
        backend.disconnect()


if __name__ == "__main__":
    main()
