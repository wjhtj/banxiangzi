# A项目：人形机器人视觉识别与搬运周转箱（Kuavo 4 Pro / MuJoCo）

本项目面向“机器人真作业：智能产线”结课团队任务 **A项目（人形机器人搬运周转箱）**，基于 **MuJoCo 3.2.6** 与 **乐聚 Kuavo 4 Pro (`biped_s45`)** 官方开源人形机器人模型（真实 6-DOF `<freejoint/>` 自由浮动基座 + 基于 [`Roboparty/I-BFM-Code`](https://github.com/Roboparty/I-BFM-Code) 训练的 50 Hz 超球面强化学习全身步态策略），完整实现了“**场景与模型 → 纯 RGB-D 视觉感知 → 站位与轨迹规划 → 双臂 6-DOF 逆运动学与 I-BFM 全身控制 → EKF 闭环定位与 10 次随机扰动实测验证**”的端到端系统。

- **真自由基座 I-BFM 双足步态（零 LIPM / 零平面外挂导轨）**：彻底移除早期简化 `base_x/y/z/yaw` 平面滑步与解析 LIPM，改用 IsaacGym GPU 预训练的 Forward-Backward 超球面表征 + `sphere_log_map` 残差网络（`control/ibfm/` + `checkpoints/kuavo_ibfm/`），并在 3D 腕部惯性力（`Fz ∈ [-22, -4] N` 覆盖最高 `4.4 kg`、水平惯性 ±5.5 N）、抗踉跄平滑惩罚（`±0.22` 双脚支撑过渡、速度脉动抑制、零反步惩罚）及贴胸多接触臂姿下续训优化。独立 Sim2Sim 基准 9 项测试 **9/9 通过且 0 跌倒**，负重前行 `rev=0.0%`、躯干倾角降至 `5.1°–5.9°`、直行偏航漂移降至 `+0.6°`。
- **分重量预计算夹持力 + 全身多接触借力 + 行走中动态换手（不改官方电机上限）**：新增 [contact_planner.py](file:///home/wjh/桌面/机器人/control/contact_planner.py) 与前胸高摩擦垫（`chest_brace_pad`）+ 前臂托垫（`l/r_forearm_pad`，位于 `±14.1 Nm` 手腕上游由 `±75 Nm` 肘肩承载）及 3 路新接触传感器。`1.2 kg` 轻箱自动走 `SUSPENDED_FAST` 悬空快搬；`> 1.5 kg` 重箱自动切入 `CHEST_BRACE_CRADLE` 贴胸借力（4.0 kg 腕力占用由 `80.7%` 压低至 `62.2%`），零掉落极限由 `5.2 kg` 提至 **`6.4 kg`（5.3× 标称载荷）**，且支持行进间步态相控 `InWalkRegrasp` 不停车复位。
- **前沿增强（方向 3 / 方向 5 / IMU 腕部云台）**：保留并协同 **$\mathbb{S}^{63}$ TTLA**（降低拖拽转向 `wz` RMSE **11.7%**）、**50 Hz 世界系 IMU 腕部云台 + 掌触阻抗**（`fig6` 降峰值倾角 **4.7%**）、以及 **双脚支撑光学窗门控 + 对象中心 IK 包络视觉伺服**。
- **视觉感知与 10 次随机扰动实测**：全链路 100% 纯 RGB-D 感知（零真值读取），**10/10 识别（`2.41 mm / 0.04°`）**、**10/10 抓取抬起**、**10/10 通道搬运（最大倾角 `11.25°`，0 跌倒 0 掉落）**、完整端到端闭环（含回起点）由 1/10 跃升至 **9/10 (90.0%)**（平均放置 **`16.12 mm / 2.36°`**，Seed 108 仅 **`6.71 mm / 1.76°`**）；EKF 强漂移闭环（Seed 106）亦以 **29.61 mm / 0.65°** 定位精度 **完整成功（放置 13.61 mm）**，详见第 6 节。

---

## 1. 目录结构

严格遵循计划书第 3.2 节统一任务链与软件交付结构：

```text
.
├── README.md                              # 运行说明、依赖、模型来源、简化与限制披露
├── config/
│   └── project_a.yaml                     # 场景几何、视觉阈值、规划/控制参数与 10 组随机种子
├── robots/
│   ├── SOURCE.md                          # 官方 Kuavo biped_s45 来源、URDF 对齐与 I-BFM 自由基座改造说明
│   ├── biped_s45/                         # 官方原始 XML / URDF（biped_s45_ibfm.urdf）与 54 个 STL 网格文件
│   └── kuavo_s45_free.xml                 # A项目真自由基座 MJCF（<freejoint name="root_freejoint"/> + 足底碰撞盒 + 相机 + 高摩擦掌垫）
├── scene/
│   └── kuavo_tote_scene.xml               # MuJoCo 场景（两层原料架、蓝色周转箱、通道、工作台 CHECK_POSITION）
├── perception/
│   ├── __init__.py
│   ├── tote_detector.py                   # 纯 RGB-D 视觉感知（分割、反投影、OBB、双相机融合、绿垫识别与放置核查）
│   └── visual_servoing.py                 # 方向 5：双脚支撑光学窗门控（GaitPhaseOpticalGate）与对象中心视觉伺服
├── localization/                          # 闭环定位模块（为真机迁移提供零真值位姿估计）
│   ├── __init__.py
│   ├── ekf_localizer.py                   # 3 状态 SE(2) EKF（100Hz 里程计预测 + 步态加权 10Hz 视觉更新 + 马氏距离门控）
│   ├── global_visual_tracker.py           # 全局顶视相机纯 RGB-D 肩部信标追踪器
│   └── aruco_localizer.py                 # 真机 ArUco (DICT_4X4_50) PnP 定位与可打印标签生成器
├── planning/
│   ├── __init__.py
│   ├── stance_planner.py                  # 料架前无碰站位、搬运通道航点、工作台站位与返航规划
│   └── task_fsm.py                        # 16 状态闭环状态机 + 掉落监控 + RECOVER_REGRASP + 光学窗/IK包络伺服
├── control/
│   ├── __init__.py
│   ├── contact_planner.py                 # 分重量预计算夹紧力规划 + 贴胸多接触模式分配 + 步态相控 InWalkRegrasp
│   ├── ibfm/                              # 基于 Roboparty/I-BFM-Code 的 Kuavo 超球面强化学习 + S^63 Spherical TTLA
│   ├── ibfm_locomotion.py                 # 50 Hz 纯本体感觉自由基座双足运控器、技能混合与 TTLA 切空间在线自适应
│   ├── kinematics.py                      # Kuavo 双臂 7-DOF 阻尼最小二乘 6-DOF IK（含实时 7D 躯干倾角与热启动求解）
│   ├── pose_controller.py                 # 闭环 SE(2) /cmd_vel 速度控制器（防死区卡滞 + 平滑 cos^2 转弯降速）
│   └── whole_body_controller.py           # 12 腿 I-BFM + 50 Hz IMU 云台 + J^T 肘肩前馈卸力 + 行进间动态换手
├── training/
│   ├── train_kuavo_ibfm.py                # IsaacGym GPU 1536–4096 并行 I-BFM（含 3D 腕部力课程与连续臂姿微调）
│   └── verify_ibfm_mujoco.py              # MuJoCo Sim2Sim 9 项独立运动/负重转弯后退验证脚本
├── checkpoints/kuavo_ibfm/                # ibfm_policy.pt（15 MB）与 12 项 skill_latents.npz
├── deploy/                                # Sim2Real 硬件抽象层（HAL）与 Kuavo 真机 ROS 桥接
│   ├── __init__.py
│   ├── sim2real_config.yaml               # Kuavo 官方 ROS 话题、安全围栏/限速、EKF 参数与标定外参配置
│   ├── robot_interface.py                 # KuavoRobotInterface 抽象基类 + SafetyGuard（限速/围栏/速率限制/看门狗）
│   ├── mujoco_backend.py                  # MuJoCo 后端（支持注入真实感里程计漂移用于验证 EKF）
│   ├── real_kuavo_ros_backend.py          # ROS 2 (rclpy) / ROS 1 (rospy) 真机桥接（含 --dry-run 离线自检）
│   └── run_closed_loop_localization_demo.py # 强漂移里程计下 EKF + /cmd_vel 闭环搬运基准与绘图脚本
├── experiments/
│   ├── run_single_demo.py                 # 单次演示入口（支持 --box-mass / --force-brace / --demo-recovery / HUD 录屏）
│   ├── run_trials.py                      # 10 次随机扰动独立试验脚本（自动导出表 B.1 CSV/JSON/MD 与识别图）
│   ├── run_ablation_and_plots.py          # 对比消融（纯物理 vs Weld）、负载/偏角压力测试与 3 张分析图表
│   ├── run_frontier_ablation.py           # 前沿消融脚本：S^63 TTLA OFF/ON 与世界系 IMU 云台 OFF/ON（fig6）
│   ├── run_multicontact_ablation.py       # 多接触载荷扫频（1.2–6.4 kg）与滑移冲击 In-Walk Regrasp 消融（fig7）
│   ├── yhand_mini_log_template.csv        # 附录 C 表 C.1：Yhand Mini 实物灵巧手 20 次试验记录模板
│   └── results/
│       ├── demo_project_a.mp4             # 主任务 H.264 演示视频（Seed 108，64.9s，1622 帧，6.71mm 放置精度 + 平滑步态）
│       ├── demo_heavy_multicontact.mp4    # 重载多接触 H.264 演示视频（3.0 kg 2.5×载荷，Seed 105，76.5s，贴胸借力+换手 PASS）
│       ├── demo_recovery.mp4              # 22 cm 撞移扰动 + RECOVER_REGRASP H.264 完整恢复视频（Seed 109，60.2s）
│       ├── summary.md                     # 10 次独立试验统计汇总（对应附录 B 表 B.1，9/10 通过，0 跌倒）
│       ├── localization_control_summary.md # 强漂移里程计 vs EKF 融合基准报告（Seed 106，mission_success=True，29.61 mm）
│       ├── frontier_ablation_summary.md   # TTLA 与世界系 IMU 云台定量消融汇总报告（fig6）
│       ├── multicontact_ablation_summary.md # 多接触极限载荷扫频与行进间换手消融报告（fig7）
│       ├── ablation_summary.md            # 历史对比消融与负载/偏角测试档案
│       ├── trials_log.csv / .json         # 10 次独立试验原始数据与结构化日志
│       ├── plots/                         # 含 fig1–fig7 高清实验分析、前沿与多接触消融对比图
│       ├── perception_samples/            # 各次试验头部相机 RGB-D 3D OBB 与左右抓取点可视化图
│       ├── keyframes/                     # 主任务 9 阶段高清截图
│       └── recovery_keyframes/            # 失败恢复与放置后视觉核查 11 阶段截图
├── docs/
│   ├── project_a_report.md                # A项目结课技术报告（含架构、算法、调试分析与简化披露）
│   ├── sim2real_deployment_guide.md       # Kuavo 4 Pro 真机迁移部署手册（EKF + /cmd_vel + ArUco + ROS 桥接）
│   ├── demo_day_slides.md                 # Demo Day 14 页答辩展示 PPT（Marp Markdown，可直接导出/演示）
│   ├── team_division.md                   # 组内五角色个人分工与可核查交付表（对应计划书表 2 & 表 9）
│   └── qa_cheat_sheet.md                  # 课堂检查与 Demo Day 高频提问应答指南（对应第 6.2 节）
└── yhand_mini/                            # 1号 Yhand Mini 实物灵巧手实验套件（串口驱动+校准+记录+分析）
    ├── README_SOP.md                      # 实验室安全规范、桌面布置与 20 次试验标准 SOP
    ├── config_yhand.yaml                  # 5 路舵机安全限位、表 4 抓握预设与 20 次实验编排
    ├── yhand_driver.py                    # 多协议串口驱动（ascii_pwm / hiwonder_hex / dry_run）与校准向导
    ├── experiment_logger.py               # 交互式 20 次实验记录助手（含 3 秒倒计时与断点续传）
    └── analyze_yhand_results.py           # 真实 CSV 汇总分析、附录 C 表 C.1 与图表生成器
```

---

## 2. 依赖环境

本机已验证环境为 Conda `robocasa`（Python 3.10.22，Ubuntu Linux，RTX 4060）：

| 依赖包 | 已验证版本 | 用途 |
| --- | --- | --- |
| `mujoco` | `3.2.6` | 物理仿真引擎与离屏/实时渲染 |
| `torch` | `2.14+` | I-BFM 神经网络加载与 50 Hz 策略推理（`torch.set_num_threads(1)`） |
| `numpy` | `1.26.4` | 运动学、坐标变换与数值计算 |
| `opencv-python` (`cv2`) | `4.11.0` | HSV 分割、形态学滤波、2D OBB 拟合、HUD 绘制 |
| `imageio-ffmpeg` | `latest` | H.264 (`libx264`, `yuv420p`, `+faststart`) 通用 MP4 编码导出 |
| `PyYAML` (`yaml`) | `6.0.4` | 配置文件读取 |
| `Pillow` (`PIL`) | `12.3.0` | 感知可视化与关键帧图像保存 |

若在新机器上复现，可执行：

```bash
conda create -n kuavo_a python=3.10 -y
conda activate kuavo_a
pip install mujoco==3.2.6 torch numpy opencv-python imageio-ffmpeg pyyaml pillow
```

---

## 3. 快速启动与复现命令

以下命令均在项目根目录 `/home/wjh/桌面/机器人` 下执行（使用本机 `robocasa` 环境）：

### 3.1 启动实时 3D 交互仿真演示（现场验收推荐）

```bash
# 默认标称位置演示（实时打开 MuJoCo 3D 交互窗口，可自由旋转缩放视角）
/home/wjh/miniconda3/envs/robocasa/bin/python experiments/run_single_demo.py --viewer

# 指定表现最佳的随机种子（如 seed=108，放置误差 6.71 mm，最大搬运倾角 9.48°）
OMP_NUM_THREADS=1 /home/wjh/miniconda3/envs/robocasa/bin/python experiments/run_single_demo.py --viewer --seed 108

# 演示 3.0 kg（2.5×倍标称载荷）全身多接触贴胸借力 + 行走中动态换手
OMP_NUM_THREADS=1 /home/wjh/miniconda3/envs/robocasa/bin/python experiments/run_single_demo.py --viewer --seed 105 --box-mass 3.0

# 验证 I-BFM 自由基座独立 MuJoCo Sim2Sim 9 项步态（含防踉跄实测）
OMP_NUM_THREADS=1 /home/wjh/miniconda3/envs/robocasa/bin/python training/verify_ibfm_mujoco.py

# 运行多接触载荷扫频 (1.2–6.4 kg) 与滑移冲击动态换手消融（fig7）
OMP_NUM_THREADS=1 /home/wjh/miniconda3/envs/robocasa/bin/python experiments/run_multicontact_ablation.py

# 运行 S^63 TTLA 与世界系 IMU 云台前沿对照消融（生成 fig6 与 frontier_ablation_summary.md）
OMP_NUM_THREADS=1 /home/wjh/miniconda3/envs/robocasa/bin/python experiments/run_frontier_ablation.py
```

### 3.2 一键运行 10 次随机扰动独立试验（导出表 B.1）

```bash
/home/wjh/miniconda3/envs/robocasa/bin/python experiments/run_trials.py
```

运行约 35–40 秒后，自动输出并刷新：
- `experiments/results/trials_log.csv`（原始试验表）
- `experiments/results/trials_log.json`（完整状态轨迹与误差记录）
- `experiments/results/summary.md`（汇总表）
- `experiments/results/perception_samples/*.png`（10 次试验头部 RGB-D 检测可视化）

### 3.3 闭环失败恢复演示与压力测试（拓展加分项）

```bash
# 现场注入 22 cm 侧向撞移 + 16° 偏转，演示 RECOVER_REGRASP 视觉重定位与二次重抓（推荐 seed=109）
OMP_NUM_THREADS=1 /home/wjh/miniconda3/envs/robocasa/bin/python experiments/run_single_demo.py --viewer --seed 109 --demo-recovery

# 运行纯物理 vs Weld 辅助对比消融、负载质量 (0.8-3.2kg) / 大偏航角 (±42°) 压力测试并重绘 3 张图表
/home/wjh/miniconda3/envs/robocasa/bin/python experiments/run_ablation_and_plots.py
```

### 3.5 1号 Yhand Mini 真实灵巧手实验套件（对应计划书第 5 节 & 附录 C）

完整实验流程与安全规范见 [yhand_mini/README_SOP.md](file:///home/wjh/桌面/机器人/yhand_mini/README_SOP.md)：

```bash
# 1. 离线测试协议帧与表 4 抓握预设（无硬件时即可预演）
/home/wjh/miniconda3/envs/robocasa/bin/python yhand_mini/yhand_driver.py --dry-run --test-sequence

# 2. 接上 1号 Yhand Mini 与随附电源后校准 5 路手指舵机
/home/wjh/miniconda3/envs/robocasa/bin/python yhand_mini/yhand_driver.py --calibrate

# 3. 交互式运行 20 次真实抓放试验（含 3 秒倒计时与实时 CSV 写入；配合官方上位机可加 --manual）
/home/wjh/miniconda3/envs/robocasa/bin/python yhand_mini/experiment_logger.py --operator 你的姓名 --port auto

# 4. 完成 20 次真实试验后一键生成附录 C 汇总与统计图
/home/wjh/miniconda3/envs/robocasa/bin/python yhand_mini/analyze_yhand_results.py --csv experiments/yhand_mini_log.csv
```

### 3.6 闭环定位控制与 Kuavo 真机迁移验证（Sim2Real）

完整部署手册见 [docs/sim2real_deployment_guide.md](file:///home/wjh/桌面/机器人/docs/sim2real_deployment_guide.md)：

```bash
# 1. 在强漂移里程计下运行 EKF + 光学窗协方差加权 + /cmd_vel 闭环搬运基准，生成 fig5 对比图
OMP_NUM_THREADS=1 /home/wjh/miniconda3/envs/robocasa/bin/python deploy/run_closed_loop_localization_demo.py --seed 106

# 2. 离线自检 Kuavo 真机 ROS 桥接与 SafetyGuard（限速、围栏、角速度/关节速率限幅）
/home/wjh/miniconda3/envs/robocasa/bin/python deploy/real_kuavo_ros_backend.py --dry-run

# 3. 生成真机背包与周转箱用的可打印 ArUco 4x4 标签（ID 0–3）
/home/wjh/miniconda3/envs/robocasa/bin/python localization/aruco_localizer.py --generate deploy/aruco_tags
```

### 3.7 录制连续 H.264 演示视频与关键帧

```bash
OMP_NUM_THREADS=1 /home/wjh/miniconda3/envs/robocasa/bin/python experiments/run_single_demo.py \
  --seed 108 \
  --record experiments/results/demo_project_a.mp4 \
  --keyframes-dir experiments/results/keyframes
```

### 3.4 复位方法

每次启动 `run_single_demo.py` 或 `run_trials.py` 时，状态机 `INIT` 阶段都会自动调用 `mujoco.mj_resetData()`、`controller.reset_robot_state()` 与 `_set_tote_pose_gt()`，将机器人复位至 `HOME_POINT (0.0, 0.0, 0.0)`、恢复安全双臂与双腿站姿、清空速度与接触状态，并按指定种子重新摆放周转箱，无需手动重置场景。

---

## 4. 坐标系、单位与场景命名规范

- **单位规范**：长度统一使用米（m），内部角度统一使用弧度（rad），时间使用秒（s），质量使用千克（kg）；日志展示角度转为度（deg）并明确标注。
- **坐标系定义**：
  - `world`：右手系，`+X` 指向原料架，`+Y` 指向左侧，`+Z` 竖直向上，地面为 `z = 0`。
  - `base_link`：Kuavo 躯干基座系，`+X` 为机身正前方，`+Y` 为左肩方向，`+Z` 竖直向上；站立高度 `z = 0.865 m`。
  - `l_hand_palm` / `r_hand_palm`：左右掌心接触中心 site；前伸抱箱时手指（`-Z`）朝前、大拇指（`+X`）朝上、左右掌面（`∓Y`）相对朝内。
  - `head_camera`：安装在 `zhead_2_link` 的官方相机位姿处（内置 28° 俯角），遵循 MuJoCo 相机系（`+X` 图像右、`+Y` 图像上、`-Z` 光轴前向）。
- **场景命名**：
  - 起点：`HOME_POINT` `(0.0, 0.0, 0.0)`
  - 两层原料架：`material_rack`（上层台面 `z = 0.82 m`，下层台面 `z = 0.36 m`）
  - 蓝色周转箱：`tote_box`（`0.24 m × 0.32 m × 0.16 m`，`1.2 kg`，两侧预留浅蓝色双手接触区）
  - 目标工作台放置区：`CHECK_POSITION` `(0.0, -1.55, 0.802)`（便于与 B/C 产线项目衔接）

---

## 5. 模型来源、简化条件与真值/辅助机制如实披露

### 5.1 第三方模型来源
- **Kuavo 4 Pro (`biped_s45`)**：直接复用自乐聚官方开源仓库 [`LejuRobotics/kuavo-ros-opensource`](https://github.com/LejuRobotics/kuavo-ros-opensource) 的 `src/kuavo_assets/models/biped_s45/`（保留全部原始连杆惯量、54 个 STL 网格、关节限位与 28 路官方电机力矩上限），原始文件保存于 `robots/biped_s45/`。
- **I-BFM 全身步态控制架构**：参考 [`Roboparty/I-BFM-Code`](https://github.com/Roboparty/I-BFM-Code) 自主实现于 `control/ibfm/` 与 `training/train_kuavo_ibfm.py`（64 维超球面 Forward-Backward 表征、$B_{\text{obs}}$ 蒸馏编码、`sphere_log_map` 残差 Actor 与 12 项零样本技能隐向量）。
- **本组修改与实现**：构建真自由浮动基座模型 `robots/kuavo_s45_free.xml`（`<freejoint name="root_freejoint"/>`、平底足底碰撞盒、`head_camera`/`chest_camera` 与高摩擦橡胶掌垫）；独立编写全部场景 XML、RGB-D 感知、EKF 全局定位、实时 7D 补偿双臂 6-DOF IK、站位规划、15 状态任务状态机与自动化评测框架。

### 5.2 简化条件与如实披露（依计划书第 3.3 节 & 4.1 节）
1. **完整真实自由基座底座（零滑步 / 零 LIPM 简化）**：当前版本彻底移除了早期 `base_x/y/z/yaw` 平面滑步关节与解析 LIPM，完全基于官方 `<freejoint/>` + `Roboparty/I-BFM-Code` 50 Hz 强化学习双足步态 + 14 臂 2 头全动力学力矩控制运行。
2. **闭环无真值定位与感知**：验收链路中周转箱 3D 中心、偏航角、左右抓取点与工作台 `CHECK_POSITION` 绿垫定位 **100% 来自 RGB-D 视觉感知**（含 `shelf_aux_camera` 与 `global_camera`）；`deploy/run_closed_loop_localization_demo.py` 中底盘位姿亦 **100% 来自 100 Hz 漂移里程计 + 步态加权 `global_camera` EKF**。`_get_tote_pose_gt()` 仅用于试验初始扰动生成与事后精度统计。
4. **抓取物理（默认关闭抓取辅助）**：本系统默认 `use_grasp_assist: false`，全部 10 次试验均通过 **MuJoCo 椭圆摩擦锥 + 高摩擦橡胶掌垫 + 对称内夹虚拟渗透量（3.2 cm）** 实现纯物理刚体摩擦抱取与搬运。为方便教学对比，代码中保留了 `--grasp-assist` 可选开关（仅在双掌闭合到位后激活 Weld，默认关闭）。

### 5.3 已知限制
- **视觉颜色与无严重遮挡假设**：当前分割基于蓝色周转箱在 HSV 空间的显著性，若场景中出现其他大面积同色蓝色物体或强反光过曝，需引入 AprilTag 或深度分割模型（如 SAM/YOLO）替代颜色分割。
- **固定箱体几何先验**：通过顶面 OBB 长短边（0.32 m vs 0.24 m）区分抱取轴与接近轴；若更换为正方形周转箱，需结合侧壁提手特征或视觉关键点消除 90° 朝向歧义。
- **单箱搬运与静态通道**：搬运通道假设无动态障碍物，且未实现真实双足动力学足底零力矩点（ZMP）抗推倒控制。

---

## 6. 10 次随机扰动试验核心结果

完整表格见 [experiments/results/summary.md](experiments/results/summary.md)、[frontier_ablation_summary.md](experiments/results/frontier_ablation_summary.md) 与 [multicontact_ablation_summary.md](experiments/results/multicontact_ablation_summary.md)：

- **完整任务成功率**：**9 / 10 (90.0%)**（`<freejoint/>` + 纯物理摩擦抱取，**10/10 视觉识别、10/10 抓取抬起、10/10 通道搬运、10/10 视觉放置核查、10/10 零跌倒 0 掉落**，仅 Trial 10 放置 XY 偏差 104.9 mm 超容差 4.9 mm；I-BFM 独立 Sim2Sim 9 项测试 **9/9 零跌倒**，负重前行 `rev=0.0%`、倾角降至 `5.8°`）
- **视觉定位精度**：平均位置误差 **2.41 mm**，平均偏航角误差 **0.04°**
- **放置与搬运精度（`CHECK_POSITION`）**：9 次成功均值 XY **16.12 mm / 2.36°**（Seed 108 仅 **6.71 mm / 1.76°**，Seed 105 仅 **7.16 mm / 1.85°**），10 次全程最大搬运倾角仅 **11.25°**（远低于 30° 红线）
- **全身多接触与行进间换手消融（`fig7`，不改 `±14.1 Nm` 手腕上限）**：
  - **2.5×–4.3× 重载倾角减半与手腕卸力**：`2.5 kg` 倾角由 `17.00° → 8.26°`（前臂承载 `42.6 N`）；`4.0 kg` 腕力峰值占用由 `80.7% → 62.2%`（胸臂联合分担 `15.5 N + 38.4 N`）；
  - **极限载荷抬升至 6.4 kg（5.3×）**：`6.4 kg` 下悬空纯掌模式因腕力饱和发生掉落（`36.32°` / `94.8%`），而 `CHEST_BRACE_CRADLE` 借助前胸（`27.8 N`）与前臂（`42.7 N`）稳态完成 10 s 搬运转弯（`26.41°`）；
  - **3.0 kg 端到端全流程真实视频**（[demo_heavy_multicontact.mp4](file:///home/wjh/桌面/机器人/experiments/results/demo_heavy_multicontact.mp4)，Seed 105）：**`Overall Success = True`**，搬运最大倾角仅 `14.98°`。
- **前沿消融指标（`fig6`）**：**$\mathbb{S}^{63}$ Spherical TTLA** 降 `wz` RMSE **11.7%**；**世界系 IMU 云台** 降 90° 转弯最大倾角 **4.7%**（`12.10° → 11.52°`）。
- **EKF 强漂移里程计闭环（Seed 106）**：**`mission_success = True`**，里程计 RMS **856.86 mm**（终态 **1010.44 mm**）→ 步态光学窗加权 EKF **29.61 mm / 0.65°**（终态 **37.24 mm**，590 次更新，0 次拒绝，真实放置误差 **13.61 mm / 0.47°**）。

---

## 7. 组内五角色可核查交付对照（对应计划书表 2）

| 角色 | 对应核心代码与文件 |
| --- | --- |
| 场景与模型负责人 | `robots/kuavo_s45_free.xml`, `robots/biped_s45/urdf/biped_s45_ibfm.urdf`, `robots/SOURCE.md`, `scene/kuavo_tote_scene.xml`, `config/project_a.yaml` |
| 视觉感知与定位负责人 | `perception/tote_detector.py`, `localization/`, `experiments/results/perception_samples/*.png` |
| 任务规划负责人 | `planning/stance_planner.py`, `planning/task_fsm.py` |
| 运动与控制负责人 | `control/ibfm/`, `control/ibfm_locomotion.py`, `control/kinematics.py`, `control/pose_controller.py`, `control/whole_body_controller.py`, `training/` |
| 集成与实验负责人 | `experiments/run_single_demo.py`, `experiments/run_trials.py`, `deploy/`, `experiments/yhand_mini_log_template.csv`, `docs/project_a_report.md` |
