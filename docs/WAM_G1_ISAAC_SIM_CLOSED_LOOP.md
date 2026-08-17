# WAM 在 G1 / Isaac Sim 中进行闭环仿真验证的实现流程

## 1. 目标与结论

目标是在 MobileManiBench 的 G1 Isaac Lab 任务中形成如下闭环：

```text
Isaac Sim 相机 RGB
        ↓
按训练格式组成 RGB 视频条件
        ↓
DreamZero WAM 推理
        ↓
Base 稀疏 waypoint + EEF 稀疏 pose + hand
        ↓
计划解码、坐标变换、时间插值与安全约束
        ↓
Base 跟踪控制器 + EEF 差分 IK + 夹爪控制器
        ↓
G1 关节/底盘控制信号
        ↓
Isaac Sim 推进一步并重新观测
```

最重要的实现结论是：**WAM 的输出不能直接作为当前环境的 7 维 `action` 传入 `env.step()`。**

当前 G1 环境的 7 维动作在接口层表示：

```text
[EEF Δx, Δy, Δz, EEF Δroll, Δpitch, Δyaw, hand]
```

但这不表示底盘完全不动。当前 G1 配置把 `slider_basex`、`slider_basey` 和右臂 7 个关节一起放进差分 IK 的求解变量。前 6 维 EEF 命令经过一个 `6×9` 的 whole-body Jacobian，由 DLS IK 同时求出 2 个 Base 关节和 7 个手臂关节的 position target；第 7 维单独控制 hand。因此现有 7 维动作是“EEF 任务空间命令驱动 Base+Arm 联动”，而不是“7 维直接对应 7 个机械臂关节”。

问题在于，这种接口只约束 EEF，并不独立约束 Base 应到达 WAM 给出的 waypoint。DLS IK 可以在多种 Base/Arm 组合中选择一个 EEF 可达解，实际底盘轨迹未必等于 `base_plan_pred`。所以要同时忠实执行 WAM 的 Base 和 EEF 两条计划，仍需增加 `WamPlanExecutor`，并采用显式 Base 跟踪或带 Base+EEF 双任务的 whole-body controller。

### 1.1 当前 7 维动作如何使底盘与机械臂同步

当前实现的数据流是：

```text
action[0:6]：EEF 位姿增量
        ↓
生成 EEF 绝对目标 pose
        ↓
提取 EEF 对 9 个活动关节的 Jacobian
        │
        ├─ slider_basex
        ├─ slider_basey
        └─ right_arm_joint1 ... right_arm_joint7
        ↓
DLS differential IK
        ↓
同时生成 2 个 Base + 7 个 Arm 的 joint position targets

action[6]：单独生成 hand joint target
```

这就是 PPO 使用 7 维 action 却能够移动底盘的原因：策略输出的是低维任务空间目标，IK 是从 6 维任务目标到 9 个 Base+Arm 关节目标的控制分配器。

需要注意，`6×9` IK 是冗余、欠约束问题。如果没有额外的 Base 目标、关节权重或 null-space objective，同一个 EEF 目标可能对应许多不同的 Base/Arm 解。因此它适合“为了完成 EEF 操作而自动挪动底盘”，但不保证跟踪一条显式 Base 轨迹。

---

## 2. 已确认的 WAM 输入输出约定

### 2.1 RGB 视频输入

WAM 的 MobileManiBench 专用 transform 使用两个相机流：

- `video.head`：G1 头部相机；
- `video.wrist`：G1 右腕/右臂相机。

每路图像先缩放为 `176 × 320`，再组成 Wan 所需的 2×2 网格。当前实现的槽位语义为：

```text
┌─────────────────┬─────────────────┐
│ head            │ wrist           │
├─────────────────┼─────────────────┤
│ black / unused  │ black / unused  │
└─────────────────┴─────────────────┘
```

代码内部通过 `[head, black, wrist]` 交给父类网格变换，父类会将 view 0 放在左上、view 2 放在右上。闭环推理应复用训练时的 transform，不能自行猜测 resize、通道顺序或网格布局。

模型的视频条件包含当前帧和未来视频建模部分。闭环时只提供真实历史/当前观测，不能把仿真的未来帧泄漏给模型。具体推理 API 应沿用训练仓库已有的 `prepare_input/get_action` 路径。

### 2.2 WAM 计划输出

模型原始输出为 packed action：

```text
action_pred: [B, 12, 21]
```

它不是 12 个连续时刻，而是两条长度均为 6 的计划流：

```text
base_plan_pred:        [B, 6, 4]
manipulator_plan_pred: [B, 6, 21]
```

6 个稀疏控制时刻为：

```text
plan_time_offsets = [1, 4, 8, 12, 16, 24] tick
control_fps       = 30 Hz
plan_time_seconds = [0.033, 0.133, 0.267, 0.400, 0.533, 0.800] s
```

#### Base 分支

每个 Base waypoint 为：

```text
[x, y, sin(yaw), cos(yaw)]
```

其语义是未来底盘位姿相对于本次规划锚点 `B(t)` 的变换：

```text
T_B(t)^B(t+h)
```

#### Manipulator 分支

每个 G1 有效目标主要为：

```text
[EEF x, y, z, EEF rotation6D(6), hand(1), padding...]
```

即 G1 实际使用前 10 维：

```text
0:3  EEF position
3:9  EEF rotation6D
9:10 hand
```

其余通道是跨机器人统一到 21 维时留下的 padding/mask，不应作为控制信号。

最终 flow 输出中的 EEF 位姿语义为：

```text
T_B(t)^EEF(t+h)
```

即未来 EEF 在“本次规划时刻的 Base 坐标系”中的目标位姿。

> 若模型还输出 clean prior，prior 只用于联合条件或诊断，不直接下发控制。真正执行的是最终去噪后的 `base_plan_pred` 与 `manipulator_plan_pred`。

---

## 3. 输出解码

### 3.1 必须使用训练 transform 的逆变换

以下分量经过 q01/q99 归一化，需要逆变换：

- Base `x, y`；
- EEF `x, y, z`；
- hand 有效维。

逆变换公式为：

```text
x_physical = (x_norm + 1) / 2 × (q99 - q01) + q01
```

应直接复用 DreamZero 的 `MobilePlanTransform.unapply()`，不要在仿真脚本中复制一套统计量逻辑。

以下分量不做 q01/q99 逆变换：

- Base `[sin(yaw), cos(yaw)]`；
- EEF rotation6D。

### 3.2 Base yaw 解码

先将预测的 sin/cos 安全归一化：

```text
n = sqrt(sin² + cos²)
[s, c] = [sin, cos] / max(n, eps)
yaw = atan2(s, c)
```

若模长过小，应判为无效计划，不能直接计算 `atan2(0, 0)`。

### 3.3 EEF rotation6D 解码

仓库采用“旋转矩阵前两行”的 rotation6D 约定，不是常见实现中默认的前两列。解码步骤为：

1. reshape 为两条 3D 行向量；
2. 第一行单位化；
3. 第二行减去其在第一行上的投影后再单位化；
4. 第三行取前两行的叉积；
5. 再进行一次正交化以保证右手系；
6. 三行堆叠得到 `SO(3)` 旋转矩阵。

应复用 DreamZero 中的 `rotation6d_rows_to_matrix()`，避免行/列约定错误。

---

## 4. 坐标系转换

每次 WAM 推理开始时，记录一个不可变的规划锚点：

```text
plan.timestamp
plan.T_W_B_anchor
plan.T_W_E_anchor
```

其中 `W` 是 Isaac 世界坐标系，`B_anchor = B(t)`。

### 4.1 Base waypoint 转为世界目标

对于 WAM 给出的相对 Base waypoint：

```text
p_B_anchor_B_future = [x, y, 0]
R_B_anchor_B_future = Rz(yaw_rel)
```

转换为世界目标：

```text
T_W_B_des(h) = T_W_B_anchor × T_B_anchor_B_future(h)
```

也就是：

```text
p_W_B_des = p_W_B_anchor + R_W_B_anchor × [x, y, 0]
R_W_B_des = R_W_B_anchor × Rz(yaw_rel)
```

注意始终使用生成该计划时保存的 `T_W_B_anchor`，不能在每个控制 tick 用最新 Base 位姿重新解释同一条相对计划，否则目标会随机器人移动而漂移。

### 4.2 EEF 目标转为世界目标

最终 EEF flow 已经表达在 `B_anchor` 中，因此：

```text
T_W_E_des(h) = T_W_B_anchor × T_B_anchor_E_des(h)
```

Base 与 EEF 应分别从同一个锚点变到世界系。不要再次把最终 EEF flow 与未来 Base waypoint 相乘，否则会重复计入底盘运动。

只有当使用的是“未来 Base 坐标系中的 EEF prior”时，才需要：

```text
T_W_E_des = T_W_B_anchor
          × T_B_anchor_B_future
          × T_B_future_E_des
```

但 prior 不应作为默认执行信号。

### 4.3 转换为当前 IK 所需坐标系

控制 tick 时机器人已经移动。若 IK 接收当前 Base/robot-root 坐标系目标，则计算：

```text
T_B_now_E_des = inverse(T_W_B_now) × T_W_E_des
```

若继续使用当前环境的 world-frame EEF action，则可直接比较 `T_W_E_now` 和 `T_W_E_des`，再生成 world-frame 位姿增量。

---

## 5. 稀疏计划转换为 30 Hz 控制目标

WAM 输出的是 0.8 秒范围内的非均匀稀疏 waypoint，不是可直接执行的 30 Hz low-level action。需要按真实时间插值：

- Base XY：分段线性起步，稳定后可换限速三次样条；
- Base yaw：先 unwrap，再插值；也可插值单位 sin/cos 后重新归一化；
- EEF position：分段线性或限速三次样条；
- EEF rotation：使用 quaternion SLERP 或 SO(3) 插值，不能对 Euler 角直接线性插值；
- hand：zero-order hold，并增加开/合阈值滞回，避免抖动。

建议把当前实测状态作为时间 0 的额外节点：

```text
t = [0, 1, 4, 8, 12, 16, 24] / 30
```

这样第一段不会从未知状态突然跳到 `+1 tick` 预测。

所有轨迹还需要经过：

- 最大平移速度限制；
- 最大角速度限制；
- 最大加速度限制；
- EEF workspace 限制；
- 关节位置/速度限制；
- 自碰撞与场景碰撞检查；
- 计划有限值与时间戳检查。

---

## 6. Base、EEF 与 hand 的控制信号

### 6.1 BaseController

当前环境有 Base actuator，并且现有差分 IK会间接控制它们；缺少的是“独立表达 WAM Base waypoint”的 action/任务通道。可以采用以下两种方案。

#### 方案 A：Base 与 Arm 分层控制（首版推荐）

从 whole-body IK 中移除两个 Base joint，由 Base controller 跟踪 `base_plan_pred`；机械臂 IK 只求解右臂 7 个关节并跟踪世界系 EEF 目标：

```text
Base waypoint
  → 世界系 dense base pose
  → pose tracking controller
  → base velocity/position target
  → G1 base slider/root actuator target
```

该方案结构清楚、容易调试，并能分别测量 Base 与 EEF tracking error。缺点是当 Base 跟踪偏差导致 EEF 暂时不可达时，需要 workspace clamp、减速或重新规划。

方案 A 的第一版可使用限速 PD：

```text
v_xy_cmd = clip(Kp_xy × (p_xy_des - p_xy_now), v_xy_limit)
wz_cmd   = clip(Kp_yaw × wrap(yaw_des - yaw_now), wz_limit)
```

然后根据 G1 USD 实际可控自由度，将命令映射到：

- `slider_basex` / `slider_basey` 的 position 或 velocity target；
- Base yaw 对应的旋转关节或 root yaw 控制接口。

实施前必须在 Isaac 中枚举 articulation joint names，确认 yaw 是否存在独立 actuator。若模型只有 XY slider、没有 yaw actuator，则有两个选择：

1. 扩展仿真机器人 Base，使其具有可控制 yaw DOF；
2. 第一阶段固定 yaw 或忽略 WAM yaw，只验证 XY + EEF。

不要在正式闭环评估中每步直接 teleport robot root；teleport 只可用于坐标变换单元测试，因为它绕开了动力学与碰撞。

#### 方案 B：Base+EEF 双任务 whole-body controller（最终推荐）

保留 2 个 Base + 7 个 Arm 作为联合控制变量，但不能只把 EEF 误差交给 DLS IK。控制器需要同时优化：

```text
EEF task：跟踪 T_W_E_des
Base task：跟踪 T_W_B_des
regularization：限制关节速度、偏好姿态、避免限位
```

可使用加权最小二乘、层级 IK 或 QP：

```text
min_qdot  w_e ||J_e qdot - v_e_des||²
         + w_b ||J_b qdot - v_b_des||²
         + λ ||qdot||²

subject to joint position / velocity / acceleration limits
```

这样仍然是 Base 与 Arm 同步求解，但 Base 计划不再是未受约束的 IK 副作用。若导航阶段必须优先满足 Base waypoint，可提高 Base task 优先级；接触操作阶段则可动态提高 EEF task 优先级。

### 6.2 EefController

当前 G1 环境已有差分 IK，可优先复用。每个 30 Hz tick：

1. 从插值轨迹取得 `T_W_E_des`；
2. 读取 `T_W_E_now`；
3. 计算 position error 与 SO(3) rotation error；
4. 转为当前环境需要的 EEF 增量；
5. 按环境 action scale 归一化并 clamp 到 `[-1, 1]`；
6. 将前 6 维送入差分 IK；
7. 若原样复用当前 whole-body IK，它会输出 2 个 Base + 7 个 Arm 的 joint targets；若采用方案 A，则应把 Jacobian 限定为 7 个 Arm joints。

当前 action scale 约为：

```text
position scale = 0.025 m / action unit
rotation scale = 0.025 rad / action unit
```

因此，若复用现有 7 维接口：

```text
action_xyz = clamp(position_error / 0.025, -1, 1)
action_rot = clamp(rotation_error / 0.025, -1, 1)
```

这里的 rotation error 应来自旋转矩阵/四元数的 log map 或 axis-angle，不要先转成可能跳变的绝对 Euler 角。若现有环境只能接收 Euler delta，应在小角度范围内转换，并通过每步 clamp 保证局部有效。

### 6.3 HandController

G1 当前有效 hand dimension 为 1。逆归一化后将其映射到手部关节范围：

```text
hand_joint_target = clip(hand_physical, lower_limit, upper_limit)
```

若环境的第 7 维 action 仍要求归一化值，则应按环境已有的 hand denormalization 约定反算，而不是把物理关节角直接塞入 `env.step()`。

---

## 7. 推荐的闭环时钟与重规划策略

建议使用三级时钟：

```text
Physics:       60 Hz
Controller:    30 Hz（当前环境 decimation=2）
WAM planner:   由实测推理延迟决定，通常异步 1–5 Hz
```

WAM 计划最远只到 0.8 秒，因此推理不能阻塞物理循环。推荐架构：

- 仿真/控制线程持续以 30 Hz 执行当前最新计划；
- 推理线程从带时间戳的 RGB ring buffer 复制输入；
- WAM 完成后生成新的 immutable plan；
- 主线程在控制 tick 边界原子替换计划；
- 超时或无效计划触发减速停止，而不是继续执行过期 waypoint。

执行策略采用 receding horizon：

- 每次只承诺近期的一小段，例如 1–4 个 control ticks（33–133 ms）；
- 新计划到达时，从当前实测状态平滑接入；
- 若实测推理耗时较大，可增加 committed segment，但必须明显小于 0.8 秒；
- 每条计划保存 `anchor_timestamp`，拒绝时间倒退或超过 staleness 阈值的输出。

---

## 8. 软件结构建议

建议新增：

```text
unimanip/rsl_ppo/play_wam_closed_loop.py
unimanip/control/wam_plan_decoder.py
unimanip/control/wam_plan_executor.py
unimanip/control/base_controller.py
unimanip/control/eef_controller.py
unimanip/control/trajectory_interpolator.py
```

职责划分：

### `play_wam_closed_loop.py`

- 启动 Isaac Lab 与 G1 task；
- 加载任务与随机场景；
- 创建相机、WAM client 和 controller；
- 运行 60/30 Hz 主循环；
- 记录 RGB、深度、状态、预测、控制量与成功指标。

### `wam_plan_decoder.py`

- 调用 `MobilePlanTransform.unapply()`；
- Base sin/cos 安全归一化；
- rotation6D rows 转 SO(3)；
- 按 mask 提取 G1 的有效 hand 维；
- 检查 NaN、Inf、范围与计划时间轴。

### `wam_plan_executor.py`

- 保存计划锚点；
- 将 Base/EEF 从 anchor frame 变到 world；
- 构建 dense trajectory；
- 根据当前仿真时间采样目标；
- 协调 Base、EEF 和 hand 控制器；
- 处理计划切换、超时和 emergency stop。

### 环境侧修改

需要在现有 G1 env 中增加以下二选一接口：

```python
env.step_mobile(base_command, eef_hand_action)
```

或：

```python
env.set_base_command(base_command)
obs, reward, terminated, truncated, info = env.step(eef_hand_action)
```

第二种改动较小，也更容易复用现有 7D EEF/hand action 与差分 IK。

---

## 9. 主循环伪代码

```python
env = make_g1_env(enable_cameras=True, record_failures=True)
wam = load_or_connect_wam(...)
decoder = WamPlanDecoder(plan_stats=...)
executor = WamPlanExecutor(control_hz=30.0)
rgb_buffer = TimestampedVideoBuffer(...)

obs = env.reset()

while simulation_is_running:
    # 1. 获取真实闭环观测
    head_rgb, wrist_rgb = env.get_robot_rgb()
    robot_state = env.get_robot_state()
    now = env.sim_time
    rgb_buffer.append(now, head_rgb, wrist_rgb)

    # 2. 异步触发 WAM；输入预处理必须与训练完全一致
    if planner.should_replan(now) and not planner.busy:
        wam_input = build_training_compatible_input(
            rgb_buffer=rgb_buffer,
            robot_state=robot_state,
            instruction=current_instruction,
        )
        planner.submit(wam_input, anchor_pose=robot_state.T_W_B, timestamp=now)

    # 3. 接收最终去噪计划，拒绝 prior 和过期计划
    if planner.has_result():
        raw_output, anchor = planner.take_result()
        plan = decoder.decode_final_flow(raw_output, anchor)
        if plan.is_valid and not plan.is_stale(now):
            executor.replace_plan(plan, measured_state=robot_state)

    # 4. 30 Hz 采样并跟踪当前计划
    base_target, eef_target, hand_target = executor.sample(now, robot_state)
    base_command = base_controller.compute(base_target, robot_state)
    eef_hand_action = eef_controller.compute_7d_action(
        eef_target, hand_target, robot_state
    )

    env.set_base_command(base_command)
    obs, reward, terminated, truncated, info = env.step(eef_hand_action)

    logger.record(
        images=(head_rgb, wrist_rgb),
        state=robot_state,
        plan=executor.current_plan,
        commands=(base_command, eef_hand_action),
        info=info,
    )

    if terminated or truncated:
        logger.finish_episode(preserve_failure=True)
        obs = env.reset()
        executor.reset()
```

---

## 10. 分阶段实现与验证

不要一开始就同时调 WAM、Base、IK、相机和任务成功判定。建议按以下顺序推进。

### 阶段 0：环境与版本预检

- 在 `lyh-wam` 容器和 `internutopia` 环境中确认 Isaac Sim、Isaac Lab、PyTorch、torchvision 兼容；
- 确认正式任务使用的 G1 USD、`rotate_base` 配置和静态可视化脚本一致；
- 枚举 robot joints、limits 和 actuators；
- 确认 head/wrist RGB 可稳定输出；
- 确认仿真 60 Hz、控制 30 Hz。

### 阶段 1：离线计划解码单元测试

- 保存一组 WAM 输出；
- 逆归一化后打印物理单位；
- 可视化 6 个 Base waypoint 和 6 个 EEF pose axes；
- 检查 yaw 单位圆和 rotation matrix 的正交性、行列式；
- 检查 G1 hand mask 只启用实际维度。

通过标准：没有 NaN/Inf，旋转矩阵满足 `R Rᵀ≈I`、`det(R)≈1`，物理范围合理。

### 阶段 2：Base-only 跟踪

- 固定机械臂；
- 人工给定稀疏 Base waypoint；
- 验证插值、限速、slider/yaw actuator 和碰撞行为；
- 禁止使用 root teleport 作为最终控制。

### 阶段 3：EEF-only 跟踪

- 固定 Base；
- 人工给定 EEF pose trajectory；
- 验证 world/base 坐标转换、SO(3) error、IK、关节限位和 hand。

### 阶段 4：Base + EEF 同步跟踪

- 暂不接 WAM，使用人工构造的联合轨迹；
- 验证两路目标使用同一个 anchor；
- 检查 Base 移动时 EEF 世界目标不会漂移；
- 检查末端目标可达性与底盘/手臂的协调。

### 阶段 5：WAM 开环回放

- 用固定 RGB clip 调 WAM；
- 将计划仅可视化或 ghost replay，不闭环执行；
- 核对相机网格、FPS、状态条件、指令和输出统计量。

### 阶段 6：WAM 闭环低风险运行

- 降低 Base/EEF 最大速度；
- 每次只执行近期 1–4 tick；
- 启用超时停车、workspace clamp 和 joint-limit clamp；
- 保存所有失败 episode，不自动删除失败数据。

### 阶段 7：随机任务评估

- 随机场景、物体位姿、初始 Base pose 和目标；
- 固定随机种子集合，便于版本间对比；
- 统计任务成功率以及轨迹/控制/时延指标。

---

## 11. 推荐记录与评估指标

每个 control tick 至少记录：

- 仿真时间、control tick、plan id、anchor timestamp；
- head/wrist RGB，必要时记录 depth 作为诊断，但 WAM 输入仍只用 RGB；
- Base/EEF 当前 pose、dense target 与 tracking error；
- 6 个原始 waypoint 和逆归一化后的 waypoint；
- arm joint position/velocity/target；
- Base command、7D EEF/hand action；
- WAM inference latency、plan age、drop/reject 原因；
- collision、joint limit、IK failure、termination 和 task success。

核心指标：

- Base XY ADE/FDE、yaw error、tracking RMS；
- EEF position error、rotation geodesic error；
- Base/EEF 同步一致性；
- WAM 平均/P95 推理延迟和计划过期率；
- IK failure、碰撞和限位触发次数；
- 最终任务成功率、完成时间和路径长度。

---

## 12. 实施前仍需用运行时确认的项目

以下内容不能仅凭静态代码假定，实施时必须在服务器环境实测：

1. 当前 WAM checkpoint 对应的 G1 plan statistics 文件路径；
2. 推理脚本要求的精确历史帧数、帧采样策略和 state/text 输入字段；
3. Isaac 相机 RGB 的 dtype、色彩顺序和 tensor layout；
4. G1 正式 task 使用的 USD、Base joint names，以及 yaw 的真实控制自由度；
5. WAM 单次推理耗时，由此决定 planner 频率与 committed segment；
6. `action_frame` 使用 world 还是 base，并据此选择 EEF error 的表达坐标系；
7. hand 输出的实际统计量、方向以及开合阈值。

这些确认完成后，再进入代码实施。最小可行闭环应优先完成：

```text
head+wrist RGB → WAM → plan unapply
→ Base XY controller（yaw 可暂固定）
→ world-frame EEF target → 现有 differential IK
→ hand → env.step → 新 RGB
```

---

## 13. 从现在开始的实施路线

不要直接把真实 WAM 接入 Isaac Sim。当前最稳妥的实施顺序是先完成一个带“假 WAM”和可配置推理延迟的闭环骨架，把仿真、控制、坐标系、时间戳和换轨逻辑验证清楚，最后再替换为真实模型。

### 13.1 第一优先级：G1 运行时预检

建议首先新增：

```text
unimanip/rsl_ppo/check_g1_closed_loop_runtime.py
```

脚本需要完成：

1. 启动正式 G1 task，而不是仅加载 USD 的静态可视化场景；
2. 输出 Isaac Sim、Isaac Lab、PyTorch、torchvision 和 CUDA 版本；
3. 枚举 articulation joints，包括 name、type、limit、当前 position 和 actuator；
4. 重点确认 `slider_basex`、`slider_basey` 在 `rotate_base=True` USD 中分别表示什么；
5. 确认 Base 的平移与 yaw 实际由哪些 joint 控制；
6. 输出 head/wrist RGB 的 shape、dtype、通道顺序和时间戳；
7. 保存 head/wrist RGB+D 样例；
8. 连续执行人工 EEF action，记录 Base、EEF 和 arm joints 的响应；
9. 连续运行至少 1000 个 control ticks，检查稳定性。

验收标准：

```text
正式任务可稳定启动和推进
不存在 PyTorch/torchvision 兼容错误
head/wrist RGB 可连续读取
两个 Base joint 的物理语义明确
7D EEF/hand action 可以稳定驱动当前 whole-body IK
Base、Arm 和 EEF 状态均可按 control tick 记录
```

如果这一阶段不能通过，不应继续接入 WAM，因为后续问题将无法区分是模型错误还是仿真运行时错误。

#### 13.1.1 运行时预检实施记录（2026-08-07）

已在服务器 `yihao@4090` 的 `lyh-wam` 容器、`internutopia` Conda 环境中实现：

```text
/data/yihao/codes/MobileManiBench/unimanip/rsl_ppo/check_g1_closed_loop_runtime.py
```

脚本当前支持两种模式：

```bash
# 只验证正式任务、关节、执行器和 whole-body IK；默认执行 1000 ticks
python check_g1_closed_loop_runtime.py \
  --headless --device cuda:4 --skip_robot_cameras \
  --output_dir /data/yihao/codes/MobileManiBench/outputs/g1_runtime_check_control_1000

# 同时创建 head/wrist RGB+D；默认分辨率为 WAM 使用的 320×176
python check_g1_closed_loop_runtime.py \
  --headless --device cuda:4 \
  --output_dir /data/yihao/codes/MobileManiBench/outputs/g1_runtime_check_rgbd
```

控制链路的 1000-tick 预检已经通过，实测配置如下：

```text
Isaac Sim: 4.5.0.0
Isaac Lab: 0.40.6
PyTorch:   2.2.2+cu121
control:   30 Hz（physics 60 Hz，decimation=2）
device:    cuda:4 / NVIDIA GeForce RTX 4090
task:      Isaac-G1-Robot-Direct-v0
object:    YCB 002_master_chef_can
room:      IsaacSim SimpleRoom（room_index=4）
result:    1000/1000 ticks，未提前结束、无 NaN/Inf 和 Python exception
```

运行时还确认了两个名称容易误导的 Base joint 的真实语义：

```text
slider_basex：USD revolute joint，实际控制底盘 yaw
slider_basey：USD prismatic joint，实际控制底盘平移
```

它们与右臂 7 个 joint 一起组成当前 `6×9` whole-body Jacobian。人工 EEF `+x/+yaw` 探针中，两个 Base joint 的最大变化分别约为 `0.255 rad` 和 `0.447 m`；对应世界系 Base pose 最大变化约为 `Δx=0.105 m`、`Δy=0.434 m`、`Δyaw=0.255 rad`。这证明当前 7D action 会通过 IK **隐式联动 Base+Arm**，但仍不能独立跟踪 WAM 的 Base waypoint。

完整运行数据保存在：

```text
/data/yihao/codes/MobileManiBench/outputs/g1_runtime_check_control_1000/runtime_summary.json
/data/yihao/codes/MobileManiBench/outputs/g1_runtime_check_control_1000/runtime_trajectory.npz
```

RGB+D 子项目前仍未通过。正式 task 创建 head/wrist RTX sensors 后，进程停在：

```text
gym.make
→ DirectRLEnv.__init__
→ SimulationContext.reset
→ SimulationContext.render
```

将两路相机从 `520×520` 降至 `320×176`、关闭 semantic 输出并改用 SimpleRoom 后仍会停在首次 render。初次诊断还发现 Isaac 默认 Grid terrain 会从公网 S3 下载纹理，服务器下载速度过慢会留下不完整 PNG；预检脚本现已改用本地空 terrain 占位，并依靠正式场景已有的 Ground cuboid 提供地面。随后又通过 Kit 参数将 physics 与 RTX renderer 都固定到显存充足的 `cuda:4`，Vulkan 已确认选择 GPU 4，但首次 `SimulationContext.render()` 仍未在数分钟内返回，同时存在无 X display 的 GLFW/GL interop 警告。因此当前阶段结论是：**physics/IK/关节控制预检已通过；正式环境机载 RGB+D 仍被远程 headless RTX 首帧初始化阻塞，已排除默认 Grid 下载和选错 GPU 两项原因。** 在该问题解决并连续读取两路 RGB+D 前，不进入真实 WAM 接入阶段。

### 13.2 锁定 WAM 推理契约

在 `/data/yihao/codes/dreamzero` 中确定并记录：

```text
checkpoint_path
inference_config
plan_stats_path
state_stats_path
plan_time_offsets
control_fps
视频历史帧数和采样策略
head/wrist 网格布局
文本 instruction 格式
state 输入字段
G1 action mask
```

用固定 RGB clip 单独运行 WAM，不连接 Isaac。至少保存：

```text
raw action_pred
base_plan_pred
manipulator_plan_pred
逆归一化后的物理计划
rotation6D 解码结果
P50/P95 inference latency
GPU memory usage
```

验收标准：

```text
Base/EEF/hand 输出物理范围合理
输出不存在 NaN/Inf
Base yaw sin/cos 可正常单位化
EEF rotation 满足 R R^T ≈ I 且 det(R) ≈ 1
checkpoint 与 statistics 文件严格对应
P95 推理延迟明显小于 0.8 秒计划 horizon
```

若 P95 延迟接近或超过 0.8 秒，需要在闭环接入前降低推理耗时、降低仿真推进速度、使用独立 GPU，或延长模型预测 horizon。

### 13.3 先实现 Mock WAM

建议新增：

```text
unimanip/control/mock_wam_planner.py
```

Mock planner 输出与真实 WAM 完全相同的 typed plan：

```text
base_plan_pred:        [B, 6, 4]
manipulator_plan_pred: [B, 6, 21]
plan_time_offsets:     [1, 4, 8, 12, 16, 24]
```

它应支持配置人工推理延迟：

```python
planner = MockWamPlanner(latency_seconds=0.2)
```

Mock WAM 用于验证：

- active/pending plan 双缓冲；
- 绝对仿真时间戳；
- 推理期间继续执行旧计划；
- 丢弃新计划的过期前缀；
- 新旧计划的 bridge trajectory；
- predicted-now 与 measured-now 偏差检查；
- plan rebase、reject 和 timeout stop；
- Base 与 EEF 同锚点同步控制。

只有 Mock WAM 闭环稳定后，才替换为真实 WAM。这样真实接入阶段主要剩下输入输出适配和模型质量问题。

### 13.4 实现计划解码与执行层

建议新增：

```text
unimanip/control/wam_plan_decoder.py
unimanip/control/wam_plan_executor.py
unimanip/control/trajectory_interpolator.py
```

`wam_plan_decoder.py` 负责：

- packed output 拆分；
- 调用训练 transform 的逆变换；
- q01/q99 逆归一化；
- Base yaw sin/cos 安全单位化；
- rotation6D rows 投影到 SO(3)；
- 根据 G1 mask 提取实际 hand 维度；
- 检查 shape、NaN、Inf 和范围。

`wam_plan_executor.py` 负责：

- 保存提交推理时的规划锚点；
- 将 Base/EEF 目标变换到世界坐标系；
- 将 offset 转为绝对 target time；
- 丢弃过期 waypoint；
- 对剩余 waypoint 进行 30 Hz 插值；
- 比较模型预测当前状态与实测当前状态；
- 选择 direct bridge、rebase 或 reject；
- 在 control tick 边界原子切换计划；
- 管理 emergency stop 和 episode reset。

计划对象至少应包含：

```python
@dataclass
class WamPlan:
    request_id: int
    episode_id: int
    anchor_tick: int
    anchor_time: float
    arrival_time: float

    T_W_B_anchor: Tensor
    T_W_E_anchor: Tensor

    target_times: Tensor
    base_poses_world: Tensor
    eef_poses_world: Tensor
    hand_targets: Tensor
```

`trajectory_interpolator.py` 负责：

- Base XY 限速插值；
- Base yaw unwrap/SO(2) 插值；
- EEF position 插值；
- EEF rotation quaternion SLERP 或 SO(3) 插值；
- hand zero-order hold；
- 速度、角速度和加速度约束。

### 13.5 第一版采用分层 Base/Arm 控制

首版建议使用结构清晰的分层控制：

```text
WAM Base plan
    → BaseController
    → Base joints

WAM EEF plan
    → Arm-only differential IK
    → 7 个右臂 joints

WAM hand
    → HandController
```

建议新增：

```text
unimanip/control/base_controller.py
unimanip/control/eef_controller.py
unimanip/control/hand_controller.py
```

当前环境将两个 Base joints 和七个 Arm joints 一起放入 whole-body IK。分层方案需要把它们拆分为：

```python
base_joint_names = [
    "slider_basex",
    "slider_basey",
]

arm_joint_names = [
    "idx61_arm_r_joint1",
    "idx62_arm_r_joint2",
    "idx63_arm_r_joint3",
    "idx64_arm_r_joint4",
    "idx65_arm_r_joint5",
    "idx66_arm_r_joint6",
    "idx67_arm_r_joint7",
]
```

验证顺序必须是：

1. Base-only：固定机械臂，跟踪人工 Base waypoint；
2. EEF-only：固定 Base，跟踪人工 EEF pose；
3. Base+EEF：执行人工联合计划并验证同步；
4. Mock WAM：加入 200 ms 等可配置延迟；
5. 真实 WAM：替换 planner，不改 executor/controller。

分层控制稳定后，再升级为带 Base+EEF 双任务约束的 weighted IK、hierarchical IK 或 QP。

### 13.6 Isaac 与 WAM 使用独立进程

即使两个仓库能够使用同一个 Python 环境，也建议将仿真与模型推理解耦：

```text
┌─────────────────────────────┐
│ Isaac Sim Process           │
│ internutopia environment    │
│                             │
│ Camera → PlanManager        │
│        → Controller → Sim   │
└──────────────┬──────────────┘
               │ RGB + state + timestamp
               ▼
┌─────────────────────────────┐
│ WAM Inference Process       │
│ DreamZero runtime           │
│                             │
│ preprocess → inference      │
└──────────────┬──────────────┘
               │ plan + request metadata
               ▼
        Isaac pending_plan
```

这样可以：

- 避免 Isaac 与 DreamZero 依赖冲突；
- 防止 WAM 阻塞 30 Hz 控制循环；
- 允许使用独立 GPU；
- 单独统计模型推理延迟；
- WAM 异常时让控制器安全停车。

第一版通信可以使用 ZeroMQ。每个请求必须带上：

```text
request_id
episode_id
anchor_tick
anchor_sim_time
T_W_B_anchor
T_W_E_anchor
head/wrist RGB
robot state
instruction
```

服务端必须原样返回 request metadata，客户端据此拒绝旧 episode、乱序或过期结果。

请求队列应采用 latest-only 策略：

```text
队列容量为 1
尚未开始处理的旧请求可以被最新观测替换
已经在推理的请求不能与新请求混淆
不允许积压一串必然过期的 RGB 请求
```

### 13.7 接入真实 WAM

Mock WAM 稳定后，只替换 planner：

```python
# 联调阶段
planner = MockWamPlanner(latency_seconds=0.2)

# 真实闭环
planner = RemoteWamPlanner(endpoint=wam_endpoint)
```

真实结果进入控制器前必须依次完成：

```text
验证 episode_id/request_id
→ 使用提交时保存的 anchor 解码
→ 逆归一化和旋转投影
→ 转成绝对 target time
→ 删除过期前缀
→ 检查剩余 horizon
→ 比较 predicted-now 与 measured-now
→ bridge / rebase / reject
→ 在固定 control tick 切换 active plan
```

### 13.8 日志和可视化必须同步建设

每个 control tick 至少记录：

```text
head/wrist RGB 和可选 depth
control tick 与 sim time
request id、plan id、anchor time、plan age
Base 当前/目标 pose 与 tracking error
EEF 当前/目标 pose 与 tracking error
原始/解码后的 6 个 waypoint
joint position/velocity/target
Base command 与 EEF/hand action
WAM latency 与计划 reject 原因
collision、IK failure、termination 和 success
```

推荐生成四宫格调试视频：

```text
┌──────────────────┬──────────────────┐
│ head RGB         │ wrist RGB        │
├──────────────────┼──────────────────┤
│ third-person     │ plan/error plot  │
└──────────────────┴──────────────────┘
```

第三人称视角中应绘制：

- WAM 原始 6 个 Base waypoint；
- 插值后的 Base trajectory；
- EEF pose axes；
- 当前正在执行的目标；
- active/pending plan 和切换点。

失败 episode 必须完整保留，不能在记录逻辑中自动删除。

### 13.9 推荐代码实施顺序

```text
1. check_g1_closed_loop_runtime.py
2. wam_plan_decoder.py
3. mock_wam_planner.py
4. trajectory_interpolator.py
5. wam_plan_executor.py
6. base_controller.py
7. eef_controller.py / hand_controller.py
8. play_wam_closed_loop.py（先接 Mock WAM）
9. wam_inference_server.py / RemoteWamPlanner
10. 接入真实 DreamZero WAM
11. 随机场景闭环评估
```

### 13.10 第一个可交付里程碑

第一个里程碑不是“真实 WAM 完成任务”，而是：

> 在正式 G1 Isaac Lab 场景中，使用带 200 ms 人工延迟的 Mock WAM 连续执行 Base+EEF 稀疏计划；系统能够按绝对仿真时间丢弃过期 waypoint，平滑切换新旧计划，在异常或超时时安全停车，并保存 RGB+D、控制目标、关节状态和 tracking error。

该里程碑的验收条件：

```text
连续运行 1000 control ticks 无崩溃
控制循环稳定保持 30 Hz
WAM/Mock 推理不会阻塞物理循环
旧计划在切换 tick 后不再执行
过期计划不会从第一个 waypoint 重新播放
Base 与 EEF 使用同一个 anchor 和绝对时间轴
计划切换不产生超限速度/角速度跳变
失败和超时 episode 均有完整日志
```

完成这一里程碑后，接入真实 WAM 时不再同时调试仿真、控制与异步框架，问题范围将主要收敛到模型预处理、推理延迟和输出质量。
