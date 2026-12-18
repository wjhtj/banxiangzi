---
marp: true
theme: default
paginate: true
---

# A项目：人形机器人视觉识别与搬运周转箱
### 基于乐聚 Kuavo 4 Pro 与 MuJoCo 的智能产线真作业复现

- **课程主题**：机器人真作业——智能产线（A–B–C 串联首环节）
- **仿真基线**：MuJoCo 3.2.6 / Python 3.10
- **硬件平台**：乐聚 Kuavo 4 Pro (`biped_s45`) + Yhand Mini（1 号灵巧手）
- **演示时长**：8 分钟仿真技术展示 + 2 分钟现场答辩

---

## 1. 真实产线作业视频要素拆解

从智能产线真实作业视频中提取四类核心要素并在 MuJoCo 中 1:1 复现：

| 要素类别 | 视频观察要素 | 本项目仿真映射 |
| --- | --- | --- |
| 机器人本体 | 双臂双手人形机器人 | 乐聚 Kuavo 4 Pro (`biped_s45`) 28 关节官方模型 |
| 作业环境 | 两层原料架 + 搬运通道 + 工作台 | `material_rack` + 黄色标线通道 + `workbench` (`CHECK_POSITION`) |
| 作业对象 | 带双侧抓取位的蓝色周转箱 | `tote_box` (`0.24×0.32×0.16 m`, `1.2 kg`, 两侧抓持标识) |
| 关键动作链 | 识别 → 走近 → 抱箱 → 抬起 → 搬运 → 放置 → 回起点 | 15 状态闭环 FSM（含失败重抓与放置后视觉核查） |

---

## 2. 系统总体软件架构

严格遵循统一任务链：**场景与模型 → 视觉感知 → 任务规划 → 运动控制 → 实验验证**

- `robots/`：官方 `biped_s45`（`biped_s45_ibfm.urdf`）与 54 个 STL + `kuavo_s45_free.xml` 真自由基座模型
- `scene/`：`kuavo_tote_scene.xml`（双层料架、自由刚体周转箱、通道、工作台、28 路官方力矩电机）
- `perception/`：`tote_detector.py` + `visual_servoing.py`（纯 RGB-D 分割、顶面 OBB、光学窗门控与对象中心视觉伺服）
- `localization/`：`ekf_localizer.py` + `global_visual_tracker.py` + `aruco_localizer.py`（100 Hz 里程计 + 光学窗加权 EKF）
- `planning/`：`stance_planner.py` + `task_fsm.py`（避障站位、通道航点、16 状态闭环与重抓恢复）
- `control/`：`contact_planner.py`（分重预计算力 + 多接触模式 + `InWalkRegrasp`）+ `ibfm/`（含 $\mathbb{S}^{63}$ TTLA）+ `whole_body_controller.py`（50 Hz IMU 云台 + 肘肩前馈卸力）
- `experiments/`：3 段 H.264 演示（标准/3.0 kg 重载/恢复）、10 次扰动测试（9/10）与 `fig1`/`fig5`/`fig6`/`fig7` 图表

---

## 3. 场景搭建与 Kuavo 模型配置

![width:780px](../experiments/results/keyframes/01_INIT.png)

- 复用官方 `LejuRobotics/kuavo-ros-opensource` 全部连杆质量/惯量/STL/电机力矩上限
- 头部 `head_camera` 沿用官方 28° 俯角安装位，增设料架斜上方辅助相机 `shelf_aux_camera`
- 掌心增设高摩擦橡胶掌垫（$\mu=2.8$），支持 **100% 纯物理摩擦抱取**（默认关闭 Weld 辅助）

---

## 4. 纯 RGB-D 视觉感知（零真值读取）

![width:620px](../experiments/results/perception_samples/trial_05_seed105_close.png)

1. **HSV 蓝色分割** + 形态学去噪 + 最大连通域提取
2. **精确针孔反投影**（由 `cam_fovy` 推导焦距）→ 相机外参变换至 `world` 系
3. **去前壁遮挡偏置创新**：仅取顶面 4.5 cm 点云拟合 2D 最小外接旋转矩形（`minAreaRect`）
4. **双相机融合 + 方向 5 光学窗精定位**：`GaitPhaseOpticalGate` 锁定双脚支撑低晃动窗口采样，10 组试验 **10/10 识别成功**，平均误差 **2.41 mm / 0.04°**
5. **放置视觉伺服与核查**（`ALIGN_AND_PLACE` / `VISUAL_PLACE_CHECK`）：工作台绿垫视觉验证 IK 包络 + 放置后头部亲眼核查

---

## 5. 站位规划与 15 状态任务状态机

```text
INIT → PERCEIVE_RACK → PLAN_STANCE → APPROACH_RACK → RE_PERCEIVE_CLOSE
     → PRE_GRASP → GRASP_CLOSE → LIFT_BOX ──(滑落/空抓)──▶ RECOVER_REGRASP ↺
                                    │ (抬起 ≥ 7.5cm)
                                    ▼
     RETREAT_FROM_RACK → CARRY_TO_TABLE → ALIGN_AND_PLACE
     → RELEASE_AND_RETREAT → VISUAL_PLACE_CHECK → RETURN_HOME → DONE
```

- **两段式高位避障接近**：先距料架 0.28 m 抬臂至高位紧凑预备姿（`z ≈ 1.02 m`），再步入取箱站位，彻底消除料架层板与立柱干涉
- **自动闭环恢复**：`LIFT_BOX` 检出失败时，自动抬臂、视觉重定位偏移后的箱体、重规划站位并增大内夹量完成二次重抓

---

## 6. I-BFM 自由基座双足运控与双臂 6-DOF IK

- **抗踉跄平滑 I-BFM 与 $\mathbb{S}^{63}$ Spherical TTLA**：
  - 引入 `±0.22` 双脚过渡、速度平滑与防反步惩罚 + 4.4 kg 3D 腕力与贴胸臂姿微调（MuJoCo Sim2Sim **9/9 零跌倒**，负重 `rev=0.0%`，倾角 `5.1°–5.9°`）；
- **分重量预计算力 + 全身多接触借力 + 行进间动态换手**：
  - `≤ 1.5 kg` 轻箱悬空快搬；`> 1.5 kg` 自动贴靠胸腹高摩擦垫并用前臂托底，`J^T` 前馈全数落于 `±75 Nm` 肩肘，**4.0 kg 腕力占用降至 62.2%（比纯掌基线低 18.5%），极限承载拉升至 6.4 kg（5.3×）**，支持行进中不停车 `InWalkRegrasp` 复位

---

## 7. 关键作业阶段实景展示（Seed 108 标准 + Seed 105 3.0 kg 重载 H.264）

![width:450px](../experiments/results/keyframes/03_PRE_GRASP.png) ![width:450px](../experiments/results/keyframes/07_ALIGN_AND_PLACE.png)

- 主任务视频 `experiments/results/demo_project_a.mp4`（Seed 108，64.9 s，H.264 `yuv420p`，放置误差 **6.71 mm / 1.76°**，最大搬运倾角 **9.48°**，完整通过）
- 重载多接触视频 `experiments/results/demo_heavy_multicontact.mp4`（Seed 105，**3.0 kg 2.5×载荷**，76.5 s，胸垫承力 + 行进间换手 `REGRASP:8`，最大倾角 **14.98°**，完整通过）

---

## 8. 10 次随机扰动实测（9/10）与多接触/前沿消融（`fig1`, `fig6`, `fig7`）

![width:450px](../experiments/results/plots/fig1_trials_accuracy.png) ![width:450px](../experiments/results/plots/fig7_multicontact_payload_and_regrasp.png)

- **10 次独立试验**：**10/10 识别（`2.41 mm`）· 10/10 抓取 · 10/10 搬运（最大倾角 `11.25°`，0 跌倒 0 掉落）· 9/10 (90.0%) 完整闭环**（平均放置 **16.12 mm / 2.36°**）
- **全身多接触扫频（`fig7`，不改 `±14.1 Nm` 手腕）**：`2.5 kg` 倾角减半（`17.00° → 8.26°`），零掉落极限由 `5.2 kg` 提升至 **`6.4 kg`**，`3.2 kg` 滑移冲击下 `InWalkRegrasp` 触发 **5 次行进间换手**
- **闭环 EKF 定位基准（Seed 106，`fig5`）**：**`mission_success = True`**，里程计 RMS **856.86 mm** 压至 **29.61 mm / 0.65°**，放置误差 **13.61 mm / 0.47°**

---

## 9. 运动轨迹与物理搬运遥测曲线

![width:860px](../experiments/results/plots/fig2_trajectory_and_telemetry.png)

- **左图**：无遮挡 L 型通道完整路径（空载步行 → 抱箱搬运 → 精准入位 → 回起点）
- **右上**：周转箱高度曲线 `0.90 m → 1.04 m`（实测稳定抬高 ~14 cm）`→ 0.88 m` 轻柔落台
- **右下**：搬运全过程箱体倾角平稳维持在 8° 以内，远低于 25° 失稳红线

---

## 10. 拓展实验：纯物理极限边界与对比消融

![width:840px](../experiments/results/plots/fig3_ablation_and_stress.png)

- **纯物理摩擦 vs. Weld 抓取辅助（种子 101–105）**：均 5/5 (100%) 通过；纯物理最大倾角 `7.9°` / 误差 `12.5 mm`，Weld 辅助最大倾角 `3.4°` / 误差 `3.3 mm`
- **负载质量边界**：纯物理模式可稳定搬运至 **1.8 kg（+50% 超载）**；达到 **2.4 kg** 时官方腕部力矩（`±14.1 Nm`）饱和导致倾角超过 25°
- **大偏航角边界**：超越标称 ±22° 至 **+35° / -42°** 仍全部成功

---

## 11. 拓展亮点：外部扰动与闭环失败恢复演示

![width:450px](../experiments/results/recovery_keyframes/06_RECOVER_REGRASP.png) ![width:450px](../experiments/results/recovery_keyframes/08_ALIGN_AND_PLACE.png)

- 现场注入 **22 cm 侧向撞移 + 16° 偏转扰动**（`--demo-recovery`，Seed 109）使首次尝试未成功抬起
- FSM 自动检出失败 → 进入 `RECOVER_REGRASP`（**`attempts=1, succeeded=True`**）→ 光学窗内 RGB-D 重定位 → 重对站位 → 成功重抓并平稳搬运（最大倾角 **11.38°**）、准确放置（**11.27 mm / 0.86°**）且完整返回起点（`Overall Success: True`）
- 演示视频：`experiments/results/demo_recovery.mp4`（H.264 `yuv420p`，60.2 s，1504 帧）

---

## 12. 架构迁移与迭代解决的核心物理问题

| 阶段 | 实际遇到的问题 | 根因定位 | 工程解决方案 |
| --- | --- | --- | --- |
| 底座升级 | 旧版平面滑步/LIPM 脚底打滑 | 平面导轨与手写步态脱节 | 改用官方 `biped_s45` `<freejoint/>` + `Roboparty/I-BFM-Code` GPU 训练策略 |
| 足底与力学 | 原始 URDF 站姿前倾/碰撞边缘卡死 | 足底三角网格凹凸与髋滚转限值不对称 | 统一 `0.19×0.10 m` 平底碰撞盒并对称 `±127 Nm`，Sim2Sim 7/7 零跌倒 |
| 放台与后退 | 自由基座落台反冲后仰 / 落臂甩倒 | 桌面硬接触冲击 + `carrying` 状态切换突变 | 离台 `3.2 cm` 软释放 + `carrying=True` 举臂后退后再缓缓落臂 |
| 负重稳定与步态 | 走路前后踉跄、重载 `±14.1 Nm` 手腕饱和 | 死区卡滞 + 悬空单手腕硬扛力臂 | 平滑步态奖励（0% 反步）+ 死区防卡滞 + 贴胸/前臂多接触卸力，10 次全流程升至 **9/10 (0 跌倒)**，重载极限扩至 **6.4 kg** |
| 定位控制 | 强漂移里程计累积发散至 1.01 m | 纯积分速度漂移 + 晃动期视觉噪声 | 引入光学窗协方差加权 EKF，将定位 RMS 压至 **29.61 mm / 0.65°** 并完整闭环成功（13.61 mm） |

---

## 13. 真实物理限制、局限性与 Yhand Mini 实物衔接

- **如实披露**：
  - 当前完全基于真 `<freejoint/>` 动力学、原版官方电机力矩上限与纯物理双掌/多接触摩擦（0 Weld 辅助、0 视觉真值）；
  - 全部升级完成后 10 次随机扰动实测 **10/10 识别（2.41 mm）· 10/10 抓取 · 10/10 搬运（0 跌倒 0 掉落）· 9/10 完整端到端成功**；EKF 强漂移闭环测试完整成功（29.61 mm / 放置 13.61 mm），且 3.0 kg 2.5×重载全流程视频一次通过。
- **Yhand Mini（1 号）实物实验**：
  - 已备好 20 次实验记录表（`experiments/yhand_mini_log_template.csv`），覆盖小纸盒、柱状物、带提手轻质模型及“整手握持 vs. 三指捏取”对照试验。

---

## 14. 感谢观看 · 欢迎现场测试与提问！

现场一键交互演示命令：
- I-BFM 9 项步态 Sim2Sim 验证：`OMP_NUM_THREADS=1 python training/verify_ibfm_mujoco.py`
- 主任务 / 3.0 kg 重载交互演示：`OMP_NUM_THREADS=1 python experiments/run_single_demo.py --viewer --seed 105 --box-mass 3.0`
- 多接触载荷扫频消融：`OMP_NUM_THREADS=1 python experiments/run_multicontact_ablation.py`
- EKF 闭环定位对比：`OMP_NUM_THREADS=1 python deploy/run_closed_loop_localization_demo.py --seed 106`
