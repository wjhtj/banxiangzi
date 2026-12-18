# A项目组内个人分工与可核查交付表（对应计划书表 2 & 表 9）

> 请小组按实际成员姓名填入“成员姓名”与“联调记录”列；每名成员均须熟悉本角色对应代码并在答辩时能现场解释与操作。

| 角色 | 成员姓名 | 核心职责 | 对应代码与交付物位置 | 个人可核查验证命令 / 演示环节 |
| --- | --- | --- | --- | --- |
| 场景与模型负责人 | （待填） | 引入乐聚 Kuavo 4 Pro 官方 `biped_s45` 模型；重构真 `<freejoint/>` `kuavo_s45_free.xml`、平底足底碰撞盒与 `kuavo_tote_scene.xml` | `robots/biped_s45/`, `robots/kuavo_s45_free.xml`, `robots/SOURCE.md`, `scene/kuavo_tote_scene.xml`, `config/project_a.yaml` | 讲解 Kuavo 真自由基座、足底防穿模与掌垫摩擦配置；展示复位流程 |
| 视觉感知负责人 | （待填） | 实现纯 RGB-D 视觉定位（HSV 分割、针孔反投影、顶面 2D OBB、双相机融合、绿垫检测、光学窗门控 `GaitPhaseOpticalGate`、对象中心视觉伺服及肩部信标 EKF 定位） | `perception/tote_detector.py`, `perception/visual_servoing.py`, `localization/`, `experiments/results/perception_samples/*.png` | 讲解相机内外参变换与 `2.41 mm` 精度来源；展示 `fig5` EKF（`29.61 mm`）结果 |
| 任务规划负责人 | （待填） | 设计料架无碰站位规划、两段式高位避障接近、通道航点及 16 状态 FSM（含分重多接触调度、掉落监控、放置核查与 `RECOVER_REGRASP` 闭环重抓） | `planning/stance_planner.py`, `planning/task_fsm.py` | 现场演示 `--seed 109 --demo-recovery` 完整恢复流程并解释状态转移 |
| 运动与控制负责人 | （待填） | 基于 `Roboparty/I-BFM-Code` 实现抗踉跄自由基座步态、$\mathbb{S}^{63}$ TTLA、分重预计算力与多接触（前胸/前臂借力+肘肩 `J^T` 卸力）及行进间 `InWalkRegrasp` | `control/contact_planner.py`, `control/ibfm/`, `control/kinematics.py`, `control/pose_controller.py`, `control/whole_body_controller.py`, `training/` | 运行 `verify_ibfm_mujoco.py` 展示 9/9 零跌倒及 `fig6`/`fig7` 消融对比 |
| 集成与实验负责人 | （待填） | 组织全链路联调、运行 10 次扰动（`9/10` 0 跌倒）、重载/前沿消融与 EKF 闭环测试、录制 3 段 H.264 视频、整理 Yhand Mini 与结课报告/PPT | `experiments/run_single_demo.py`, `experiments/run_trials.py`, `experiments/run_multicontact_ablation.py`, `deploy/`, `experiments/results/*`, `docs/*` | 一键运行 `run_trials.py` 复现 9/10 表 B.1；展示 `demo_project_a.mp4` 与 `demo_heavy_multicontact.mp4` |

---

## 复用来源与原创界定（学术规范声明）

- **直接复用**：`robots/biped_s45/` 中的 Kuavo 4 Pro 原始 XML/URDF 与 54 个 STL 网格（来源：`LejuRobotics/kuavo-ros-opensource`）。
- **参考并重写实现**：参考 [`Roboparty/I-BFM-Code`](https://github.com/Roboparty/I-BFM-Code) 的超球面 Implicit/Inherent Behavior Foundation Model 思想，自主实现面向 Kuavo 4 Pro 的 `control/ibfm/` 模型与 `training/train_kuavo_ibfm.py` GPU 训练脚本。
- **修改与原创实现**：`robots/kuavo_s45_free.xml`（`<freejoint/>` + 相机 + 高摩擦掌垫 + 平底碰撞盒）、场景 XML (`scene/`)、纯 RGB-D 视觉感知 (`perception/`)、EKF 全局视觉定位与 HAL (`localization/`, `deploy/`)、7D 补偿双臂 IK (`control/`)、站位规划与 15 状态 FSM (`planning/`)、H.264 评测脚本 (`experiments/`) 及全部文档 (`docs/`, `README.md`)。
