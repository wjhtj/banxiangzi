# Kuavo 4 Pro 真机迁移与闭环定位控制部署手册（Sim2Real Field Manual）

本手册说明如何将本项目的 **MuJoCo 仿真闭环系统** 无缝迁移至 **乐聚 Kuavo 4 Pro 真机**（`kuavo-ros-opensource` / ROS 2 `rclpy` 或 ROS 1 `rospy`），实现“里程计 + 全局相机视觉 EKF 定位 → `/cmd_vel` 闭环行走 → RGB-D 识别 → 双臂 `/kuavo_arm_traj` 搬运”。

---

## 1. Sim2Real 统一架构映射

仿真与真机共用同一套上层算法（`localization/`、`perception/`、`planning/`、`control/pose_controller.py`、`control/kinematics.py`），仅切换底层 HAL 后端（`deploy/robot_interface.py`）：

| 模块 | MuJoCo 仿真后端 (`MujocoKuavoBackend`) | 真机 ROS 后端 (`RealKuavoROSBackend`) |
| --- | --- | --- |
| **定位输入** | 100 Hz 含漂移里程计 + 10 Hz `global_camera` 肩部信标 → `RobotEKFLocalizer` | `/odom` (MPC/IMU 里程计) + `global_camera` 顶视 ArUco (`DICT_4X4_50`) → `RobotEKFLocalizer` |
| **底盘行走控制** | `SE2VelocityController` → `apply_cmd_vel(vx, vy, wz)` → 50 Hz I-BFM 自由基座超球面策略 | `SE2VelocityController` → `/cmd_vel` (`geometry_msgs/Twist`) → Kuavo 官方 MPC/RL 步态 |
| **双臂运动控制** | `DualArmIK` → `SafetyGuard` → 重力补偿 PD 力矩控制 | `DualArmIK` → `SafetyGuard` (限速 `2.2 rad/s`) → `/kuavo_arm_traj` (`sensor_msgs/JointState`, 单位 **度**) |
| **头部凝视控制** | `send_head_angles` → `zhead_1/2` PD 控制 | `/robot_head_motion_data` (`kuavo_msgs/robotHeadMotionData`, 单位 **度**) |
| **安全保护层** | `SafetyGuard`：速度限幅 + 地面电子围栏 + 臂关节速率限幅 + 看门狗 | 同一套 `SafetyGuard` 强制生效 + 真机硬件急停开关 |

---

## 2. 上机前五步核查清单（Checklist）

### 步骤 1：打印与粘贴 ArUco 定位标签
真机场景无需给机器人涂色块，直接使用 `localization/aruco_localizer.py` 生成标准 ArUco `DICT_4X4_50` 标签：
```bash
/home/wjh/miniconda3/envs/robocasa/bin/python localization/aruco_localizer.py \
  --generate /home/wjh/桌面/机器人/deploy/aruco_tags
```
- **ID=0（边长 16 cm）**：水平贴在 Kuavo 背包顶部/肩部平台，供天花板全局相机（`global_camera`）实时定位。
- **ID=1（边长 10 cm）**：贴在周转箱内侧或前缘，作为强反光/复杂光照环境下的 RGB-D 备份特征。

### 步骤 2：网络、ROS 域与时间同步
1. 确保上位机与 Kuavo 机身工控机在同一局域网（推荐有线千兆或低延迟 5GHz Wi-Fi），两边执行 `chrony` 时间同步（误差 < 10 ms）。
2. ROS 2 设置相同的 `ROS_DOMAIN_ID`（ROS 1 设置 `ROS_MASTER_URI` 与 `ROS_IP`）。
3. 核对 [deploy/sim2real_config.yaml](file:///home/wjh/桌面/机器人/deploy/sim2real_config.yaml) 中的话题名是否与现场 `rostopic list` / `ros2 topic list` 一致。

### 步骤 3：相机标定（手眼 + 天花板外参）
1. **头部 RealSense D435i**：读取出厂内参 `/camera/color/camera_info`，测量并填入 `T_head_link_head_cam`（官方默认前偏 0.135 m、上偏 0.155 m、俯角 28°）。
2. **天花板全局相机**：将标定板放在地面 `HOME_POINT (0, 0, 0)` 处，解算并更新 `sim2real_config.yaml` 中的 `T_world_global_cam`。

### 步骤 4：离线干跑与无载荷安全联调
```bash
# 1. 在无 ROS 的开发机上先自检 SafetyGuard 限幅、电子围栏与单位转换（rad -> deg）
/home/wjh/miniconda3/envs/robocasa/bin/python deploy/real_kuavo_ros_backend.py --dry-run

# 2. 在真机旁（确认 ROS 已启动且机械臂周围无人员）：
#    先仅启动 EKF 定位节点与 ArUco 检测，人工推/遥控 Kuavo 走一圈，核对 EKF 输出与尺子实测误差 < 3 cm
```

### 步骤 5：挂保护绳低速闭环联调与双臂力控注意事项
1. **挂保护龙门架/保护绳**：启动真机底盘控制（`load_kuavo_real.launch`）进入 `stance` 平衡站立模式。
2. **先限低速测试**：在 `sim2real_config.yaml` 中将 `max_vx_mps` 临时调低至 `0.20 m/s`、`max_wz_rps` 调低至 `0.35 rad/s`，验证 `/cmd_vel` 闭环走近料架与电子围栏急停正常。
3. **双臂柔顺抱箱注意**：
   - 真机上 Kuavo 4 Pro 若配强脑灵巧手/夹爪，需提前确认掌心防滑硅胶垫厚度与 `squeeze_penetration`（建议真机初次从 `0.015 m` 逐步加压至箱体不滑脱，避免过流报警）；
   - 搬运全过程保持手持无线急停按钮，出现异常立即触发 `emergency_stop()` 并将机器人切回安全蹲姿/保护。

---

## 3. 仿真闭环验证结果（强里程计漂移测试，`<freejoint/>` + I-BFM）

在 MuJoCo 真自由基座物理场景中，使用 [run_closed_loop_localization_demo.py](file:///home/wjh/桌面/机器人/deploy/run_closed_loop_localization_demo.py) 注入了强里程计漂移（`+6%` 线速度比例误差 + `1.8°/s` 陀螺零偏 + 高斯噪声），全程通过 `GlobalCameraRobotTracker` + 步态光学窗协方差加权 `RobotEKFLocalizer` + EKF 速度闭环 `SphericalTTLA` + `SE2VelocityController`（`/cmd_vel`）运行 Seed 106（详情见 [localization_control_summary.md](file:///home/wjh/桌面/机器人/experiments/results/localization_control_summary.md)）：

- **原始漂移里程计误差**：位置 RMS **`856.86 mm`**，终态发散至 **`1010.44 mm`**，最大航向漂移 **`99.27°`**。
- **步态加权 EKF 融合定位精度**：位置 RMS 抑制至 **`29.61 mm`**，终态 **`37.24 mm`**，航向 RMS **`0.65°`**（590 次视觉更新，0 次野值误拒）。
- **闭环任务实测**：**完整全流程成功（`mission_success = True`）**，在强漂移里程计下稳定完成取箱、走廊搬运、光学窗绿垫核查放置（真实放置误差 **`13.61 mm / 0.47°`**，倾角 `0.00°`，头部视觉核查通过）及返航回起点（仿真耗时 `61.02 s`）。
