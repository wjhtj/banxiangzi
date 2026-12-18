# A项目 Yhand Mini（1号）真实灵巧手实验标准操作指南（SOP）

> 严格依据《三周结课团队项目完整安排计划书》第 5 节、表 4、表 9 及附录 C（表 C.1）编写。  
> **设备分配**：A1 组与 A2 组合用 **1 号 Yhand Mini**（两组成员分开操作、独立记录数据，不得共享实验数据）。

---

## 1. 安全要求与红线（计划书 5.2 节）

实验前**必须**逐条确认：
1. **供电与接线**：仅使用随附电源和商家指定连接方式，**严禁带电插拔舵机线或主控板线**。
2. **抓握物体限制**：不抓取人体、重物、尖锐物、液体、真实药品或贵重物品；建议均用轻质纸盒、空塑料瓶/泡沫柱、轻质带提手小模型（≤ 150 g）。
3. **异常处置**：通电期间**不得无人看管**；一旦出现舵机**堵转嗡鸣、异响、发烫过热或线材松脱**，立即拔断总电源！
4. **参数以实物为准**：具体负载、传感器与通信协议以实际到货版本及随附官方资料为准，不得仅凭商品图推断负载能力。

---

## 2. 实验台布置与机位要求

1. **桌面分区**：在平坦实验桌上用美纹纸胶带贴出两处固定区域：
   - **起点区**：标出周转物每次实验的固定初始位置线；
   - **目标托盘**：中心距离起点区中心约 **10 cm**（用直尺实测确认 `10.0 cm`）。
2. **手机/相机机位**：三脚架固定斜前方 45° 机位，画面中需同时清晰拍到 **灵巧手五指动作、被抓物体、10 cm 移动标尺与目标托盘**（避免无对照的纯手势挥舞视频）。
3. **文件命名规范**：建议每组视频与照片按编号命名，如 `yhand_T01.mp4` ~ `yhand_T20.mp4`，失败典型案例额外截清晰近照 `yhand_fail_T17.jpg`。

---

## 3. 硬件接线与自检流程（第 1 周闸门 1 前完成）

```bash
cd /home/wjh/桌面/机器人

# 0. 先做离线指令预演（无需接硬件即可检查协议帧与预设）
/home/wjh/miniconda3/envs/robocasa/bin/python yhand_mini/yhand_driver.py --dry-run --test-sequence

# 1. 插上 Yhand Mini USB 数据线与随附电源后，扫描串口
/home/wjh/miniconda3/envs/robocasa/bin/python yhand_mini/yhand_driver.py --list-ports

# 2. 若需确认串口权限（Linux）
# sudo usermod -aG dialout $USER  （重新登录后生效）

# 3. 运行 5 路手指逐通道安全校准（先张开 -> 轻屈 -> 复位）
#    注意：请先核对 yhand_mini/config_yhand.yaml 中的 baudrate（9600/115200）和 protocol（ascii_pwm/hiwonder_hex）
/home/wjh/miniconda3/envs/robocasa/bin/python yhand_mini/yhand_driver.py --calibrate
```

> **提示**：如果实际到货的 Yhand Mini 使用商家配套图形上位机软件（而非直连串口），实验时同样可以使用本套件的 `--manual` 模式提供 **3 秒倒计时、总耗时统计与表 C.1 自动记录**。

---

## 4. 20 次正式抓放试验流程（第 2–3 周完成）

严格按计划书 5.1 节与表 4 执行 **15 次基础试验 + 5 次单变量对照试验 = 20 次**：

| 序号 | 物体类别 | 抓握/控制策略 | 次数 | 关键控制要求 |
| :---: | --- | --- | :---: | --- |
| 1–5 | 小纸盒 | 整手握持 (`power_grasp`) | 5 | 观察五指包覆稳定性与盒壁受压变形 |
| 6–10 | 柱状物 | 整手包络握持 (`wrap_cylinder`) | 5 | 观察圆柱曲面贴合与防滑效果 |
| 11–15 | 带提手轻质模型 | 抓箱体侧壁 (`box_side_grasp`) | 5 | 避开提手，对比侧壁刚性夹持表现 |
| 16–20 | 小纸盒（单变量对照） | 三指捏取 (`pinch_3finger`) | 5 | **严格保持物体、初始位姿与成功判定不变**，仅改变抓握策略 |

### 成功判定标准（计划书 5.1 节，缺一不可）
- 物体被灵巧手稳定抓住；
- 悬空 **保持 3.0 秒** 不滑脱；
- 移动约 **10 cm** 并平稳放入指定托盘；
- 任一阶段出现 **掉落或人工扶正**，必须如实记为 **否** 并写明失败阶段与调整原因（**不得只录单纯挥手、手套跟随或语音播放充当完整抓取成果**）。

### 一键启动交互式实验记录助手

```bash
# 方式 A：串口自动驱动 Yhand Mini + 3秒倒计时 + 自动写入 CSV（推荐）
/home/wjh/miniconda3/envs/robocasa/bin/python yhand_mini/experiment_logger.py \
  --operator 张三 \
  --port auto

# 方式 B：使用商家官方上位机软件/示教器控制，本脚本负责 3秒倒计时与表 C.1 录入
/home/wjh/miniconda3/envs/robocasa/bin/python yhand_mini/experiment_logger.py \
  --operator 张三 \
  --manual

# 方式 C：若中途暂停，下次加 --resume 从断点继续，不会覆盖已完成真实记录
/home/wjh/miniconda3/envs/robocasa/bin/python yhand_mini/experiment_logger.py \
  --operator 张三 \
  --manual --resume
```

---

## 5. 数据汇总与统计图表生成（全部 20 次完成后运行）

```bash
/home/wjh/miniconda3/envs/robocasa/bin/python yhand_mini/analyze_yhand_results.py \
  --csv experiments/yhand_mini_log.csv
```

运行后将自动生成：
- [yhand_summary.md](file:///home/wjh/桌面/机器人/experiments/results/yhand_summary.md)：完整附录 C 表 C.1、三类物体及对照试验统计结论（可直接复制进 `docs/project_a_report.md` 第 7 节）；
- `experiments/results/plots/fig4_yhand_mini_results.png`：分物体与策略的成功率/平均耗时对比柱状图（可直接放进 Demo Day PPT）。

---

## 6. Demo Day 灵巧手开放工位展示要点（100–140 分钟环节）

1. **现场展示**：轮流演示至少 1 类物体的完整“抓住 → 保持 3 秒 → 移动 10 cm 入托盘”流程，以及“整手握持 vs 三指捏取”的直观对比。
2. **失败案例讲解**：主动指明 1–2 个典型失败案例（如三指捏取接触面积小导致移动旋转滑脱、舵机闭合速度过快撞偏轻量纸盒等），说明原因与改进措施（比单纯展示 100% 成功更有说服力）。
