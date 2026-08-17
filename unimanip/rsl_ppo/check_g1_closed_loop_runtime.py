#!/usr/bin/env python3
"""预检 G1 正式 Isaac Lab 任务是否具备 WAM 闭环运行所需的运行时能力。

该脚本不会加载 PPO/WAM checkpoint。它会创建一个正式 G1 Gym 环境，检查版本、
关节、执行器和机器人相机，并通过小幅 7 维 EEF/hand 测试动作观察 whole-body IK
如何同时驱动 Base 与右臂。结果保存为 JSON、NPZ 和 RGB-D 样例。
"""

from __future__ import annotations

import argparse
import faulthandler
import importlib.metadata
import json
import os
import platform
import signal
import sys
import traceback
from pathlib import Path
from typing import Any

# 允许直接从 unimanip/rsl_ppo 目录运行，而不要求用户预先设置 PYTHONPATH
# 或将 MobileManiBench 以 editable package 安装到当前 Conda 环境。
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("MOBILEMANIBENCH_ASSET_DIR", str(PROJECT_ROOT / "Assets"))

# internutopia 使用 Torch 2.2，而 Isaac Sim 4.5 的预装 torchvision 来自另一套
# Torch ABI。G1 任务本身不依赖 torchvision，因此只在本预检进程中排除两个会
# 导入 torchvision 的无关任务包；G1 direct task 仍由正常注册流程加载。
os.environ.setdefault(
    "ISAACLAB_TASKS_EXTRA_BLACKLIST",
    "manager_based.manipulation.stack.config.franka,direct.shadow_hand",
)

import cli_args  # isort: skip
from isaaclab.app import AppLauncher


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="Isaac-G1-Robot-Direct-v0")
    parser.add_argument("--config", default="train_g1_robot_open_best_0.yaml")
    # 默认使用不依赖 pybullet 的 YCB 刚体，把 G1/相机/控制预检与 PartNet
    # 的离线 URDF 解析依赖分离；需要时仍可显式传入 --type partnet。
    parser.add_argument("--type", default="ycb")
    parser.add_argument("--group", default="ycb")
    parser.add_argument("--index", type=int, default=0)
    # 对默认 YCB/tabletop 列表，room 4 是正式 IsaacSim SimpleRoom；相比
    # GenieSim base_factory 更适合快速验证控制与相机链路。
    parser.add_argument("--room_index", type=int, default=4)
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--warmup_steps", type=int, default=20)
    parser.add_argument("--probe_amplitude", type=float, default=0.15)
    parser.add_argument(
        "--camera_width",
        type=int,
        default=320,
        help="本体 RGB+D 预检分辨率宽度；默认与 WAM 输入宽度一致。",
    )
    parser.add_argument(
        "--camera_height",
        type=int,
        default=176,
        help="本体 RGB+D 预检分辨率高度；默认与 WAM 输入高度一致。",
    )
    parser.add_argument(
        "--skip_robot_cameras",
        action="store_true",
        help="只检查 physics/关节/IK，不创建本体相机；用于隔离 RTX 初始化问题。",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("outputs/g1_closed_loop_runtime_check"),
    )
    parser.add_argument("--disable_fabric", action="store_true", default=False)
    cli_args.add_rsl_rl_args(parser)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.num_envs != 1:
        parser.error("相机和逐关节预检当前只支持 --num_envs 1")
    if args.steps < 20:
        parser.error("--steps 至少为 20")
    if not 0.0 < args.probe_amplitude <= 0.5:
        parser.error("--probe_amplitude 必须位于 (0, 0.5]")
    if args.camera_width <= 0 or args.camera_height <= 0:
        parser.error("相机宽高必须为正整数")
    # G1 本体相机只有在启动 Kit 时启用 cameras 才能正确渲染。
    args.enable_cameras = not args.skip_robot_cameras
    # Isaac Sim 4.5 在多卡机器上可能忽略 SimulationApp 的 active_gpu，
    # 仍让 Vulkan renderer 占用 GPU 0。相机模式下显式把 RTX 固定到
    # --device 指定的 CUDA ordinal，防止 physics 与 rendering 分居两张卡。
    if args.enable_cameras and str(args.device).startswith("cuda:"):
        renderer_gpu = int(str(args.device).split(":", maxsplit=1)[1])
        if "/renderer/activeGpu" not in args.kit_args:
            renderer_args = (
                f"--/renderer/activeGpu={renderer_gpu} "
                "--/renderer/multiGpu/enabled=false"
            )
            args.kit_args = f"{args.kit_args} {renderer_args}".strip()
    return args


args_cli = parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# 远程无交互运行时可执行 `kill -USR1 <pid>` 获取所有 Python 线程栈，
# 用于区分 USD/PhysX 初始化耗时与真正死锁。
faulthandler.register(signal.SIGUSR1, all_threads=True)


import gymnasium as gym
import numpy as np
import torch
from PIL import Image
from pxr import UsdPhysics

from isaaclab_tasks.utils import parse_env_cfg
from unimanip.utils.config_utils import update_env_cfg
from unimanip.utils.general_utils import (
    PARTNET_ANALYSIS,
    UNIDOOR_ANALYSIS,
    YCB_ANALYSIS,
    load_yaml,
)


def package_version(name: str) -> str:
    """不导入包本身，直接读取已安装版本；缺失时返回明确标记。"""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def to_cpu_numpy(value: torch.Tensor) -> np.ndarray:
    return value.detach().cpu().numpy()


def json_value(value: Any) -> Any:
    """将 Tensor、NumPy 和 Path 转成 JSON 可序列化对象。"""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    return value


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(json_value(value), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def normalize_rgb(value: torch.Tensor | np.ndarray) -> np.ndarray:
    image = to_cpu_numpy(value) if isinstance(value, torch.Tensor) else np.asarray(value)
    if image.ndim == 4:
        image = image[0]
    if image.shape[-1] == 4:
        image = image[..., :3]
    if image.ndim != 3 or image.shape[-1] != 3:
        raise RuntimeError(f"RGB 输出形状异常：{image.shape}")
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image


def normalize_depth(value: torch.Tensor | np.ndarray) -> np.ndarray:
    depth = to_cpu_numpy(value) if isinstance(value, torch.Tensor) else np.asarray(value)
    if depth.ndim == 4:
        depth = depth[0]
    depth = np.asarray(depth, dtype=np.float32).squeeze()
    if depth.ndim != 2:
        raise RuntimeError(f"Depth 输出形状异常：{depth.shape}")
    return depth


def save_camera_sample(output_dir: Path, name: str, camera: Any) -> dict[str, Any]:
    """保存相机当前 RGB 与米制 depth，并返回 tensor 元信息和深度统计。"""
    rgb_raw = camera.data.output["rgb"]
    depth_raw = camera.data.output["distance_to_camera"]
    rgb = normalize_rgb(rgb_raw)
    depth = normalize_depth(depth_raw)

    Image.fromarray(rgb, mode="RGB").save(output_dir / f"{name}_rgb.png")
    np.save(output_dir / f"{name}_depth_m.npy", depth)

    valid = np.isfinite(depth) & (depth > 0.0)
    preview = np.zeros(depth.shape, dtype=np.uint8)
    if np.any(valid):
        clipped = np.clip(depth[valid], 0.0, 5.0)
        preview[valid] = np.round(255.0 * (1.0 - clipped / 5.0)).astype(np.uint8)
    Image.fromarray(preview, mode="L").save(output_dir / f"{name}_depth_preview.png")

    return {
        "rgb_shape_raw": list(rgb_raw.shape),
        "rgb_dtype_raw": str(rgb_raw.dtype),
        "rgb_shape_saved": list(rgb.shape),
        "rgb_dtype_saved": str(rgb.dtype),
        "depth_shape_raw": list(depth_raw.shape),
        "depth_dtype_raw": str(depth_raw.dtype),
        "depth_shape_saved": list(depth.shape),
        "depth_dtype_saved": str(depth.dtype),
        "depth_valid_pixels": int(valid.sum()),
        "depth_min_m": float(depth[valid].min()) if np.any(valid) else None,
        "depth_max_m": float(depth[valid].max()) if np.any(valid) else None,
    }


def usd_joint_types() -> dict[str, str]:
    """从 USD Stage 收集 joint prim 类型，以关节 Prim 名称建立索引。"""
    import omni.usd

    stage = omni.usd.get_context().get_stage()
    result: dict[str, str] = {}
    schemas = (
        (UsdPhysics.RevoluteJoint, "revolute"),
        (UsdPhysics.PrismaticJoint, "prismatic"),
        (UsdPhysics.SphericalJoint, "spherical"),
        (UsdPhysics.FixedJoint, "fixed"),
    )
    for prim in stage.Traverse():
        for schema, label in schemas:
            if prim.IsA(schema):
                result[prim.GetName()] = label
                break
    return result


def indices_from_actuator(actuator: Any, num_joints: int) -> list[int]:
    indices = actuator.joint_indices
    if isinstance(indices, slice):
        return list(range(num_joints))[indices]
    if isinstance(indices, torch.Tensor):
        return [int(item) for item in indices.detach().cpu().flatten().tolist()]
    return [int(item) for item in indices]


def inspect_robot(raw_env: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    robot = raw_env._robot
    stage_types = usd_joint_types()
    actuator_by_joint: dict[int, list[str]] = {index: [] for index in range(robot.num_joints)}
    actuator_details: dict[str, Any] = {}

    for actuator_name, actuator in robot.actuators.items():
        joint_indices = indices_from_actuator(actuator, robot.num_joints)
        for joint_index in joint_indices:
            actuator_by_joint[joint_index].append(actuator_name)
        actuator_details[actuator_name] = {
            "class": type(actuator).__name__,
            "joint_indices": joint_indices,
            "joint_names": [robot.joint_names[index] for index in joint_indices],
            "stiffness": getattr(actuator, "stiffness", None),
            "damping": getattr(actuator, "damping", None),
        }

    limits = robot.data.soft_joint_pos_limits[0]
    positions = robot.data.joint_pos[0]
    velocities = robot.data.joint_vel[0]
    joints = []
    for index, name in enumerate(robot.joint_names):
        joints.append(
            {
                "index": index,
                "name": name,
                "usd_joint_type": stage_types.get(name, "unknown"),
                "lower_limit": float(limits[index, 0].item()),
                "upper_limit": float(limits[index, 1].item()),
                "position": float(positions[index].item()),
                "velocity": float(velocities[index].item()),
                "actuators": actuator_by_joint[index],
                "is_base_ik_joint": index in raw_env.robot_arm_joint_indices[:2],
                "is_arm_ik_joint": index in raw_env.robot_arm_joint_indices,
                "is_hand_joint": index in raw_env.robot_hand_joint_indices,
            }
        )
    return joints, actuator_details


def build_external_config() -> dict[str, Any]:
    config_path = Path(__file__).resolve().parents[1] / "configs" / "train" / args_cli.config
    external = load_yaml(str(config_path))
    object_info = external["Envs"]["object_infos"]
    object_info["type"] = args_cli.type
    object_info["group"] = args_cli.group
    object_info["index"] = args_cli.index

    analyses = {
        "partnet": PARTNET_ANALYSIS,
        "unidoor": UNIDOOR_ANALYSIS,
        "ycb": YCB_ANALYSIS,
    }
    if args_cli.type not in analyses:
        raise ValueError(f"不支持的 object type：{args_cli.type}")
    group_entries = analyses[args_cli.type][args_cli.group]
    names = list(group_entries.keys())
    if not 0 <= args_cli.index < len(names):
        raise IndexError(
            f"object index {args_cli.index} 超出 {args_cli.type}/{args_cli.group} 范围 [0, {len(names)})"
        )
    object_info["name"] = names[args_cli.index]
    object_info["scale"] = 1.0
    return external


def probe_action(step: int, total_steps: int, device: str) -> tuple[torch.Tensor, str]:
    """生成安全的小幅测试动作，分段观察 EEF 平移和旋转引起的全身响应。"""
    action = torch.zeros((1, 7), device=device, dtype=torch.float32)
    ratio = step / max(total_steps - 1, 1)
    if 0.20 <= ratio < 0.45:
        action[0, 0] = args_cli.probe_amplitude
        phase = "eef_positive_x"
    elif 0.55 <= ratio < 0.80:
        action[0, 5] = args_cli.probe_amplitude
        phase = "eef_positive_yaw"
    else:
        phase = "zero"
    return action, phase


def runtime_versions() -> dict[str, Any]:
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "torchvision_distribution": package_version("torchvision"),
        "isaacsim_distribution": package_version("isaacsim"),
        "isaaclab_distribution": package_version("isaaclab"),
        "gymnasium": package_version("gymnasium"),
        "numpy": np.__version__,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def main() -> int:
    output_dir = args_cli.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "status": "running",
        "arguments": vars(args_cli),
        "versions": runtime_versions(),
        "errors": [],
    }
    save_json(output_dir / "runtime_summary.json", summary)

    env = None
    try:
        external = build_external_config()
        env_cfg = parse_env_cfg(
            args_cli.task,
            device=args_cli.device,
            num_envs=args_cli.num_envs,
            use_fabric=not args_cli.disable_fabric,
        )
        env_cfg = update_env_cfg(env_cfg, external)
        env_cfg.room_id = args_cli.room_index
        # TerrainImporter 的默认 plane 会引用 Isaac 公网 Grid USD 及其纹理。
        # 远程服务器下载很慢时，首次 RTX render 会等待一个不完整的 PNG。
        # 正式 G1 场景本身已有每个 env 的 Ground cuboid，因此预检用本地空 USD
        # 只负责提供 TerrainImporter 所需的 prim 和 env origins，避免公网依赖。
        local_terrain_path = output_dir / "local_empty_terrain.usda"
        local_terrain_path.write_text(
            '#usda 1.0\n(\n    defaultPrim = "Terrain"\n)\n\ndef Xform "Terrain" {}\n',
            encoding="utf-8",
        )
        env_cfg.terrain.terrain_type = "usd"
        env_cfg.terrain.usd_path = str(local_terrain_path)
        # RoomModel 通过现有 train/test split 查找房间；诊断输出另存到 output_dir。
        env_cfg.record_split = "train"
        env_cfg.record_episode = 1
        env_cfg.record_exist = 0
        # 当前环境以 record_trajectory 作为创建 head/wrist cameras 的开关。
        env_cfg.record_trajectory = not args_cli.skip_robot_cameras
        env_cfg.vla_mode = False
        env_cfg.action_frame = "world"
        env_cfg.test_mode = True
        env_cfg.exit_flag = False
        internal_recording_dir = output_dir / "internal_recording"
        internal_recording_dir.mkdir(parents=True, exist_ok=True)
        env_cfg.log_dir = str(internal_recording_dir)
        # 避免 1000 tick 预检把每一步 RGB、Depth、Semantic 都缓存在内存中。
        env_cfg.save_record_step = args_cli.steps + args_cli.warmup_steps + 1
        # 避免测试过程中因默认 10 秒 episode 自动 reset 并触发轨迹保存逻辑。
        env_cfg.episode_length_s = max(
            float(env_cfg.episode_length_s),
            (args_cli.steps + args_cli.warmup_steps) / 30.0 + 10.0,
        )

        # 预检只需要 WAM 将使用的 RGB+D。关闭语义分割可避免 Isaac Sim 4.5
        # 对整个 instanceable 场景做额外处理，显著缩短完整房间的首次初始化。
        if not args_cli.skip_robot_cameras:
            env_cfg.camera_head_cfg.data_types = ["rgb", "distance_to_camera"]
            env_cfg.camera_arm_cfg.data_types = ["rgb", "distance_to_camera"]
            # 正式配置默认 520×520；预检直接使用 WAM 的 320×176 输入尺寸，
            # 可显著降低首次 RTX sensor 初始化和逐帧渲染开销。
            env_cfg.camera_head_cfg.width = args_cli.camera_width
            env_cfg.camera_head_cfg.height = args_cli.camera_height
            env_cfg.camera_arm_cfg.width = args_cli.camera_width
            env_cfg.camera_arm_cfg.height = args_cli.camera_height

        # record_trajectory=True 仅用于让 _setup_scene 创建两台本体相机；环境创建
        # 完成后立即关闭原有 episode recorder，避免它要求 semantic 输出和缓存视频。
        summary["phase"] = "gym_make"
        save_json(output_dir / "runtime_summary.json", summary)
        print("[G1 RUNTIME CHECK] phase=gym_make", flush=True)
        env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
        if not args_cli.skip_robot_cameras:
            env.unwrapped.cfg.record_trajectory = False
        summary["phase"] = "env_reset"
        save_json(output_dir / "runtime_summary.json", summary)
        print("[G1 RUNTIME CHECK] phase=env_reset", flush=True)
        observation, info = env.reset()
        raw_env = env.unwrapped

        summary["phase"] = "warmup"
        save_json(output_dir / "runtime_summary.json", summary)
        print("[G1 RUNTIME CHECK] phase=warmup", flush=True)
        zero_action = torch.zeros((1, 7), device=raw_env.device)
        for _ in range(args_cli.warmup_steps):
            observation, reward, terminated, truncated, info = env.step(zero_action)

        joints, actuators = inspect_robot(raw_env)
        summary["phase"] = "probe"
        summary.update(
            {
                "task": args_cli.task,
                "object": external["Envs"]["object_infos"],
                "sim": {
                    "physics_dt": float(raw_env.cfg.sim.dt),
                    "decimation": int(raw_env.cfg.decimation),
                    "control_dt": float(raw_env.cfg.sim.dt * raw_env.cfg.decimation),
                    "control_hz": float(1.0 / (raw_env.cfg.sim.dt * raw_env.cfg.decimation)),
                    "device": str(raw_env.device),
                },
                "robot": {
                    "usd_path": str(raw_env.cfg.robot_cfg.spawn.usd_path),
                    "num_bodies": int(raw_env.num_bodys),
                    "num_joints": int(raw_env.num_joints),
                    "base_body_name": raw_env.cfg.robot_base_body_name,
                    "hand_body_name": raw_env.cfg.robot_hand_body_name,
                    "ik_joint_indices": raw_env.robot_arm_joint_indices,
                    "ik_joint_names": [
                        raw_env._robot.joint_names[index]
                        for index in raw_env.robot_arm_joint_indices
                    ],
                    "hand_joint_indices": raw_env.robot_hand_joint_indices,
                    "joints": joints,
                    "actuators": actuators,
                },
                "control": {
                    "action_space": int(raw_env.cfg.action_space),
                    "action_frame": raw_env.cfg.action_frame,
                    "action_pos_scale": float(raw_env.cfg.control_params["action_pos_scale"]),
                    "action_rot_scale": float(raw_env.cfg.control_params["action_rot_scale"]),
                    "action_dof_scale": float(raw_env.cfg.control_params["action_dof_scale"]),
                    "rotate_base": bool(raw_env.cfg.control_params.get("rotate_base", False)),
                },
            }
        )

        if args_cli.skip_robot_cameras:
            camera_summary = {"skipped": True}
        else:
            camera_summary = {
                "head": save_camera_sample(output_dir, "head_initial", raw_env._camera_head),
                "wrist": save_camera_sample(output_dir, "wrist_initial", raw_env._camera_arm),
            }

        trajectory: dict[str, list[np.ndarray]] = {
            "action": [],
            "base_pose": [],
            "base_velocity": [],
            "eef_pose": [],
            "eef_velocity": [],
            "joint_position": [],
            "joint_velocity": [],
            "joint_target": [],
        }
        phases: list[str] = []
        completed_steps = 0

        for step in range(args_cli.steps):
            action, phase = probe_action(step, args_cli.steps, raw_env.device)
            observation, reward, terminated, truncated, info = env.step(action)
            phases.append(phase)
            trajectory["action"].append(to_cpu_numpy(action[0]))
            trajectory["base_pose"].append(
                to_cpu_numpy(torch.cat([raw_env.robot_base_pos[0], raw_env.robot_base_rot_euler[0]]))
            )
            trajectory["base_velocity"].append(
                to_cpu_numpy(torch.cat([raw_env.robot_base_vel[0], raw_env.robot_base_ang[0]]))
            )
            trajectory["eef_pose"].append(
                to_cpu_numpy(torch.cat([raw_env.robot_hand_pos[0], raw_env.robot_hand_rot_euler[0]]))
            )
            trajectory["eef_velocity"].append(
                to_cpu_numpy(torch.cat([raw_env.robot_hand_vel[0], raw_env.robot_hand_ang[0]]))
            )
            trajectory["joint_position"].append(to_cpu_numpy(raw_env.robot_joint_pos[0]))
            trajectory["joint_velocity"].append(to_cpu_numpy(raw_env.robot_joint_vel[0]))
            trajectory["joint_target"].append(to_cpu_numpy(raw_env.robot_joint_target[0]))
            completed_steps = step + 1

            done = bool(torch.any(terminated).item() or torch.any(truncated).item())
            if done:
                summary["errors"].append(
                    f"环境在预检第 {completed_steps} 步提前结束；未继续自动 reset"
                )
                break

        arrays = {key: np.stack(value, axis=0) for key, value in trajectory.items()}
        np.savez_compressed(
            output_dir / "runtime_trajectory.npz",
            **arrays,
            phase=np.asarray(phases),
            joint_names=np.asarray(raw_env._robot.joint_names),
        )

        if not args_cli.skip_robot_cameras:
            camera_summary.update(
                {
                    "head_final": save_camera_sample(output_dir, "head_final", raw_env._camera_head),
                    "wrist_final": save_camera_sample(output_dir, "wrist_final", raw_env._camera_arm),
                }
            )

        base_indices = raw_env.robot_arm_joint_indices[:2]
        arm_indices = raw_env.robot_arm_joint_indices[2:]
        initial_joint = arrays["joint_position"][0]
        final_joint = arrays["joint_position"][-1]
        max_joint_delta = np.max(
            np.abs(arrays["joint_position"] - initial_joint[None, :]), axis=0
        )
        summary["camera"] = camera_summary
        summary["probe"] = {
            "requested_steps": args_cli.steps,
            "completed_steps": completed_steps,
            "phase_counts": {
                phase: phases.count(phase) for phase in sorted(set(phases))
            },
            "base_joint_names": [raw_env._robot.joint_names[index] for index in base_indices],
            "base_joint_initial": initial_joint[base_indices],
            "base_joint_final": final_joint[base_indices],
            "base_joint_max_abs_delta": max_joint_delta[base_indices],
            "arm_joint_names": [raw_env._robot.joint_names[index] for index in arm_indices],
            "arm_joint_max_abs_delta": max_joint_delta[arm_indices],
            "base_pose_initial": arrays["base_pose"][0],
            "base_pose_final": arrays["base_pose"][-1],
            "base_pose_max_abs_delta": np.max(
                np.abs(arrays["base_pose"] - arrays["base_pose"][0]), axis=0
            ),
            "eef_pose_initial": arrays["eef_pose"][0],
            "eef_pose_final": arrays["eef_pose"][-1],
            "eef_pose_max_abs_delta": np.max(
                np.abs(arrays["eef_pose"] - arrays["eef_pose"][0]), axis=0
            ),
        }
        summary["status"] = "passed" if completed_steps == args_cli.steps else "partial"
        save_json(output_dir / "runtime_summary.json", summary)

        print("\n[G1 RUNTIME CHECK] 完成")
        print(f"  status: {summary['status']}")
        print(f"  output: {output_dir}")
        print(f"  control_hz: {summary['sim']['control_hz']:.3f}")
        print(f"  ik_joints: {summary['robot']['ik_joint_names']}")
        print(f"  base_joint_max_abs_delta: {summary['probe']['base_joint_max_abs_delta']}")
        print(f"  eef_pose_max_abs_delta: {summary['probe']['eef_pose_max_abs_delta']}")
        return 0 if summary["status"] == "passed" else 2

    except Exception as error:
        summary["status"] = "failed"
        summary["errors"].append(f"{type(error).__name__}: {error}")
        summary["traceback"] = traceback.format_exc()
        save_json(output_dir / "runtime_summary.json", summary)
        print(summary["traceback"], file=sys.stderr)
        return 1
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    exit_code = main()
    simulation_app.close()
    raise SystemExit(exit_code)
