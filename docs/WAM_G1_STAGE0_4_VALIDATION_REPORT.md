# WAM / G1 / Isaac Sim 阶段 0–4 验证报告

验证位置：`ssh yihao@4090` 的 `lyh-wam` 容器  
代码目录：`/data/yihao/codes/MobileManiBench`  
Conda 环境：`internutopia`  
验证日期：2026-08-17

## 1. 总结

| 阶段 | 结论 | 说明 |
|---|---|---|
| 阶段 0：环境与版本预检 | 部分通过 | Isaac Sim/Lab、PyTorch、正式 G1、RGB-D 和 60/30 Hz 均通过；torchvision 与 PyTorch 不兼容 |
| 阶段 1：计划解码单测 | 契约单测通过 | 当前没有 WAM 权重与真实训练统计，使用明确标记的合成 WAM 输出 fixture |
| 阶段 2：Base-only | 跟踪通过 | 无 root teleport；正式 RoomModel 中确认碰撞 schema，但未做故意撞击测试 |
| 阶段 3：EEF-only | 通过 | Base 锁定、arm-only 差分 IK、SO(3)、关节限位和单维 hand 均通过 |
| 阶段 4：Base + EEF | 通过 | 使用不可变共同 anchor；Base 运动时世界系 EEF 目标保持稳定 |

现阶段已经证明人工计划能够通过 G1 的 Base/Arm/Hand 控制链在 Isaac Sim 中执行。尚未证明真实 WAM 推理可以接入，因为服务器当前没有 WAM 运行环境、checkpoint 和训练时的真实 `q01/q99` 统计。

## 2. 阶段 0：环境与版本预检

### 2.1 版本

| 组件 | 版本/结果 |
|---|---|
| Python | 3.10.15 |
| PyTorch | 2.2.2+cu121 |
| torchvision distribution | 0.20.1+cu118 |
| Isaac Sim | 4.5.0.0 |
| Isaac Lab | 0.40.6 |
| Gymnasium | 0.29.0 |
| NumPy | 1.26.0 |
| GPU | NVIDIA GeForce RTX 4090 |

`torchvision` 实际导入失败：

```text
AttributeError: module 'torch.library' has no attribute 'register_fake'
```

原因是 Torch 2.2.2 与 torchvision 0.20.1 的 API/ABI 组合不兼容，而且容器优先加载 Isaac Sim 自带的 torchvision。当前 G1 direct task 不依赖 torchvision，预检脚本通过 `ISAACLAB_TASKS_EXTRA_BLACKLIST` 排除会间接导入 torchvision 的无关任务，因此 Isaac Sim 控制与相机验证可以运行。接入 WAM 前应为 DreamZero 单独建立环境，或明确隔离 Isaac Sim 的 prebundle Python 路径。

### 2.2 正式 G1 资产与控制配置

正式任务运行时最终使用：

```text
/data/yihao/codes/MobileManiBench/Assets/g1_robot_rotate/g1_robot.usd
```

训练配置中的 `rotate_base: true` 会把默认 `g1_robot/g1_robot.usd` 切换为上述 rotate 版本；静态可视化脚本默认值也是同一资产。

运行时枚举结果：

- 48 个 rigid bodies；
- 36 个 joints；
- `slider_basex`：revolute，运行时限位约 `[-π, π]`，作为 Base yaw；
- `slider_basey`：prismatic，限位 `[-5, 5] m`，作为单轴平移；
- 右臂 7 个 IK joints；
- G1 hand 实际只控制 `idx81_gripper_r_outer_joint1` 这一维；
- 运行时报告 20/36 joints 配置了 actuator，其余关节并非本闭环控制接口的一部分。

### 2.3 相机与频率

使用本地 GenieSim room 0 完成相机验证。默认 SimpleRoom 依赖的远程纹理出现损坏 PNG，因此没有继续将其作为稳定性基准。

Head 和 wrist 的初始/最终 RGB-D 均成功输出：

```text
RGB:   [1, 176, 320, 3], uint8
Depth: [1, 176, 320, 1], float32, metres
```

两台相机每帧均有 `56320/56320` 个有效深度像素。初始深度范围：

- Head：`0.4761–5.8152 m`；
- Wrist：`0.0339–6.0434 m`。

频率确认：

```text
physics_dt = 1/60 s
decimation = 2
control_dt = 1/30 s
control_hz = 30 Hz
```

## 3. 阶段 1：离线计划解码单元测试

新增脚本：

```text
unimanip/rsl_ppo/validate_wam_plan_decode.py
```

由于没有 WAM checkpoint 和真实训练统计，本阶段保存的是 `synthetic_contract_fixture_no_wam_checkpoint`，不是模型真实推理结果。它用于验证 `[6,4]` Base、`[6,21]` manipulator、packed `[12,21]` 的接口和解码逻辑。

结果：

- NaN/Inf：无；
- yaw 单位圆最大误差：`1.11e-16`；
- `R R^T - I` 最大绝对误差：`2.22e-16`；
- `det(R)`：`[0.9999999999999999, 1.0000000000000002]`；
- 物理范围检查：通过；
- G1 manipulator 有效维：`0..9`；
- G1 hand mask：只启用 index 9，共 1 维。

脚本输出：

- `synthetic_wam_output.npz`；
- `stage1_report.json`；
- `decoded_plan_axes.png`，包含 6 个 Base waypoint 和 6 个 EEF pose axes。

真实 WAM 接入后必须用训练 metadata 中的 `q01/q99` 替换 fixture 统计，并保存一次真实 `action_pred` 重跑同一测试。

## 4. 阶段 2：Base-only 跟踪

新增统一控制验证脚本：

```text
unimanip/rsl_ppo/validate_g1_control_stages.py
```

控制方式：

- 每 30 Hz 产生一次 rate-limited joint position target；
- 每个控制周期执行 2 个 60 Hz PhysX substeps；
- 机械臂保持初始关节目标；
- 不调用任何 root pose 写入，不使用 root teleport；
- 正式房间验证使用 `--load_room --room_index 0`。

结果：

- `slider_basex` 最终误差：`0.00974 rad`；
- `slider_basey` 最终误差：`0.01697 m`；
- Arm 最大漂移：`0.000324 rad`；
- Robot root 平移：`0 m`；
- Base joint 最大速度：`0.0953`；
- NaN/Inf：无；
- Robot CollisionAPI prim：94；
- Room CollisionAPI prim：4。

本轮只在启用正式房间碰撞的场景中执行了安全小幅轨迹，没有故意撞击障碍物，因此“碰撞 schema 已启用”已确认，“撞墙后的阻挡/恢复行为”仍需专门的 impact case。

### 4.1 重要结构限制

当前 rotate G1 的 Base 只有两个自由度：

```text
[yaw revolute, single-axis prismatic]
```

WAM Base waypoint 是三自由度 `[x, y, yaw]`。因此当前硬件模型不能独立精确跟踪任意三自由度 Base pose。本阶段验证的是现有两自由度可实现子空间。闭环接入前必须二选一：

1. 把 WAM `[x,y,yaw]` 投影为当前 yaw+单轴位移的可行轨迹；
2. 修改 G1 USD/control interface，提供独立的 planar `x/y/yaw` 三自由度底盘。

## 5. 阶段 3：EEF-only 跟踪

控制方式：

- 固定两个 Base joints；
- Jacobian 只取 7 个右臂关节列；
- 世界系 EEF 目标转换到 robot root frame 后执行差分 IK；
- rotation error 使用 SO(3)；
- 每步 clamp 到 joint limits；
- hand 只下发一维物理关节目标，并在轨迹最后 20% 保持稳态目标。

结果：

- EEF 最终位置误差：`0.000761 m`；
- EEF 最终 SO(3) 误差：`0.00170 rad`；
- Base joint 最大漂移：`0.000356`；
- world→base→world roundtrip 误差：`0`；
- Arm 最小关节限位余量：`0.2419 rad`；
- Hand 最终跟踪误差：`0.000710`；
- Hand 最大实际运动：`0.4747`；
- NaN/Inf：无。

## 6. 阶段 4：Base + EEF 同步跟踪

计划开始时保存不可变：

```text
T_W_B_anchor
T_B_anchor_E_initial
```

Base 和 EEF 目标始终从同一个 anchor 解码。Base 由两个底盘执行器跟踪，EEF 由 arm-only IK 跟踪世界目标，防止 IK 再次任意分配 Base 运动。

结果：

- Base 两关节最终误差：`[0.00476, 0.00343]`；
- EEF 世界位置最终误差：`0.00325 m`；
- EEF SO(3) 最终误差：`0.00160 rad`；
- Base body 实际最大平移：`0.1034 m`；
- 若错误地用当前 Base 重解释计划，目标最大漂移：`0.1705 m`；
- 使用不可变 anchor 时无该漂移；
- NaN/Inf：无。

这验证了文档中“同一计划必须保存同一个 Base anchor”的设计必要性。

## 7. 产物路径

```text
outputs/wam_g1_closed_loop_validation/
├── stage0_physics/
├── stage0_cameras_local_room/
├── stage1_plan_decode/
├── stage2_formal_room_final/
├── stage3_hand_final/
└── control_stages_final/
```

关键报告：

```text
stage0_physics/runtime_summary.json
stage0_cameras_local_room/runtime_summary.json
stage1_plan_decode/stage1_report.json
stage2_formal_room_final/control_validation_report.json
stage3_hand_final/control_validation_report.json
control_stages_final/control_validation_report.json
```

## 8. 尚未完成的闭环前置项

1. 建立 DreamZero/WAM 推理环境并获取 checkpoint；
2. 获取训练时真实 MobilePlanTransform 统计，替换阶段 1 的合成 `q01/q99`；
3. 用真实 RGB 输入执行一次 WAM inference smoke test；
4. 决定 WAM 三自由度 Base 计划如何适配当前两自由度 G1 Base；
5. 增加明确的障碍物 impact case、contact sensor 和碰撞恢复策略；
6. 隔离或修复 Torch 2.2.2 / torchvision 0.20.1 的环境冲突；
7. 在后续闭环中加入异步推理时间对齐、计划替换、安全停止和任务成功判定。

