#!/usr/bin/env python3
"""阶段 2-4：在正式 G1 Isaac Lab 环境中验证 Base、EEF 及同步跟踪。"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("MOBILEMANIBENCH_ASSET_DIR", str(PROJECT_ROOT / "Assets"))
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
    parser.add_argument("--type", default="ycb")
    parser.add_argument("--group", default="ycb")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--room_index", type=int, default=4)
    parser.add_argument(
        "--load_room",
        action="store_true",
        help="加载正式 RoomModel（会同时创建低分辨率相机，因此需要 RTX renderer）。",
    )
    parser.add_argument(
        "--record_video",
        action="store_true",
        help="将阶段 4 的连续控制录制为第三人称、Head RGB、Wrist RGB 三视角拼接视频。",
    )
    parser.add_argument("--video_fps", type=int, default=30, help="输出视频帧率。")
    parser.add_argument("--camera_width", type=int, default=320, help="Head/Wrist RGB 宽度。")
    parser.add_argument("--camera_height", type=int, default=176, help="Head/Wrist RGB 高度。")
    parser.add_argument("--overview_width", type=int, default=640, help="第三人称画面宽度。")
    parser.add_argument("--overview_height", type=int, default=360, help="第三人称画面高度。")
    parser.add_argument("--steps_per_stage", type=int, default=180)
    parser.add_argument("--warmup_steps", type=int, default=20)
    parser.add_argument("--stages", type=int, nargs="+", default=[2, 3, 4])
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("outputs/wam_g1_closed_loop_validation/control_stages"),
    )
    cli_args.add_rsl_rl_args(parser)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if any(stage not in (2, 3, 4) for stage in args.stages):
        parser.error("--stages 只支持 2、3、4")
    if args.steps_per_stage < 60:
        parser.error("--steps_per_stage 至少为 60")
    if args.record_video and 4 not in args.stages:
        parser.error("--record_video 需要在 --stages 中包含阶段 4")
    if min(
        args.video_fps,
        args.camera_width,
        args.camera_height,
        args.overview_width,
        args.overview_height,
    ) <= 0:
        parser.error("视频帧率和画面尺寸必须为正数")
    # 连续视频依赖 RTX 渲染。record_video 也会创建 RoomModel 与两路本体相机。
    args.enable_cameras = bool(args.load_room or args.record_video)
    if args.enable_cameras and str(args.device).startswith("cuda:"):
        renderer_gpu = int(str(args.device).split(":", maxsplit=1)[1])
        renderer_args = f"--/renderer/activeGpu={renderer_gpu} --/renderer/multiGpu/enabled=false"
        args.kit_args = f"{args.kit_args} {renderer_args}".strip()
    return args


args_cli = parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import cv2
import numpy as np
import torch
from pxr import UsdPhysics

from isaaclab_tasks.utils import parse_env_cfg
from isaaclab.utils.math import subtract_frame_transforms
from unimanip.utils.config_utils import update_env_cfg
from unimanip.utils.general_utils import (
    PARTNET_ANALYSIS,
    UNIDOOR_ANALYSIS,
    YCB_ANALYSIS,
    load_yaml,
)


def json_value(value: Any) -> Any:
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
    path.write_text(json.dumps(json_value(value), ensure_ascii=False, indent=2), encoding="utf-8")


def rgb_to_numpy(image: Any) -> np.ndarray:
    """把 Isaac/Replicator 的 RGB 或 RGBA 数据统一为 HWC uint8 RGB。"""
    if isinstance(image, torch.Tensor):
        image = image.detach().cpu().numpy()
    image = np.asarray(image)
    if image.ndim == 4:
        image = image[0]
    if image.ndim != 3 or image.shape[-1] < 3:
        raise ValueError(f"无法识别 RGB 图像形状: {image.shape}")
    image = image[..., :3]
    if image.dtype != np.uint8:
        scale = 255.0 if np.issubdtype(image.dtype, np.floating) and image.max(initial=0) <= 1.0 else 1.0
        image = np.clip(image * scale, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(image)


class Stage4VideoRecorder:
    """按控制周期写入第三人称 + G1 Head/Wrist RGB 拼接视频。"""

    def __init__(self, output_path: Path):
        self.output_path = output_path
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.width = args_cli.overview_width
        self.height = args_cli.overview_height + args_cli.camera_height
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(
            str(self.output_path), fourcc, float(args_cli.video_fps), (self.width, self.height)
        )
        if not self.writer.isOpened():
            raise RuntimeError(f"无法创建 MP4 视频: {self.output_path}")
        self.frame_count = 0

    @staticmethod
    def _resize(image: Any, width: int, height: int) -> np.ndarray:
        return cv2.resize(rgb_to_numpy(image), (width, height), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _label(image: np.ndarray, label: str, origin: tuple[int, int] = (12, 25)) -> None:
        # 黑色描边让文字在明暗背景中都保持可读。
        cv2.putText(image, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(image, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)

    def add_frame(self, overview: Any, head_rgb: Any, wrist_rgb: Any, step: int, total: int) -> None:
        overview = self._resize(overview, args_cli.overview_width, args_cli.overview_height)
        camera_tile_width = self.width // 2
        head = self._resize(head_rgb, camera_tile_width, args_cli.camera_height)
        wrist = self._resize(wrist_rgb, self.width - camera_tile_width, args_cli.camera_height)
        self._label(overview, f"Stage 4 | Base + EEF + Hand | 30 Hz | {step:03d}/{total:03d}")
        self._label(head, "G1 Head RGB")
        self._label(wrist, "G1 Wrist RGB")
        canvas_rgb = np.vstack([overview, np.hstack([head, wrist])])
        self.writer.write(cv2.cvtColor(canvas_rgb, cv2.COLOR_RGB2BGR))
        self.frame_count += 1

    def close(self) -> None:
        self.writer.release()


def quat_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(quaternion, dtype=np.float64)
    scale = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = (w / scale, x / scale, y / scale, z / scale)
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def matrix_to_quat(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    trace = float(np.trace(matrix))
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        quaternion = np.asarray([0.25 * s, (matrix[2, 1] - matrix[1, 2]) / s,
                                 (matrix[0, 2] - matrix[2, 0]) / s,
                                 (matrix[1, 0] - matrix[0, 1]) / s])
    else:
        index = int(np.argmax(np.diag(matrix)))
        if index == 0:
            s = np.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
            quaternion = np.asarray([(matrix[2, 1] - matrix[1, 2]) / s, 0.25 * s,
                                     (matrix[0, 1] + matrix[1, 0]) / s,
                                     (matrix[0, 2] + matrix[2, 0]) / s])
        elif index == 1:
            s = np.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
            quaternion = np.asarray([(matrix[0, 2] - matrix[2, 0]) / s,
                                     (matrix[0, 1] + matrix[1, 0]) / s, 0.25 * s,
                                     (matrix[1, 2] + matrix[2, 1]) / s])
        else:
            s = np.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
            quaternion = np.asarray([(matrix[1, 0] - matrix[0, 1]) / s,
                                     (matrix[0, 2] + matrix[2, 0]) / s,
                                     (matrix[1, 2] + matrix[2, 1]) / s, 0.25 * s])
    quaternion /= np.linalg.norm(quaternion)
    return quaternion


def yaw_matrix(yaw: float) -> np.ndarray:
    cosine, sine = np.cos(yaw), np.sin(yaw)
    return np.asarray([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])


def rotation_error_angle(target: np.ndarray, actual: np.ndarray) -> float:
    relative = target @ actual.T
    return float(np.arccos(np.clip((np.trace(relative) - 1.0) * 0.5, -1.0, 1.0)))


def build_external_config() -> dict[str, Any]:
    config_path = PROJECT_ROOT / "unimanip" / "configs" / "train" / args_cli.config
    external = load_yaml(str(config_path))
    object_info = external["Envs"]["object_infos"]
    object_info.update(type=args_cli.type, group=args_cli.group, index=args_cli.index)
    analyses = {"partnet": PARTNET_ANALYSIS, "unidoor": UNIDOOR_ANALYSIS, "ycb": YCB_ANALYSIS}
    names = list(analyses[args_cli.type][args_cli.group].keys())
    object_info["name"] = names[args_cli.index]
    object_info["scale"] = 1.0
    return external


def make_environment(output_dir: Path):
    external = build_external_config()
    cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1, use_fabric=True)
    cfg = update_env_cfg(cfg, external)
    cfg.room_id = args_cli.room_index
    terrain_path = output_dir / "local_empty_terrain.usda"
    terrain_path.write_text('#usda 1.0\n(\n    defaultPrim = "Terrain"\n)\n\ndef Xform "Terrain" {}\n')
    cfg.terrain.terrain_type = "usd"
    cfg.terrain.usd_path = str(terrain_path)
    # 当前环境把“加载 RoomModel”和“创建本体相机”绑定在 record_trajectory 上。
    # 碰撞验证和视频录制都需要正式房间，因此临时开启；gym.make 后立即关闭数据集 recorder。
    cfg.record_trajectory = bool(args_cli.load_room or args_cli.record_video)
    cfg.record_split = "train"
    cfg.record_episode = 1
    cfg.record_exist = 0
    cfg.vla_mode = False
    cfg.action_frame = "world"
    cfg.test_mode = True
    cfg.exit_flag = False
    cfg.log_dir = str(output_dir / "internal_recording")
    Path(cfg.log_dir).mkdir(parents=True, exist_ok=True)
    cfg.episode_length_s = 120.0
    if args_cli.load_room or args_cli.record_video:
        for camera_cfg in (cfg.camera_head_cfg, cfg.camera_arm_cfg):
            camera_cfg.data_types = ["rgb"]
            if args_cli.record_video:
                camera_cfg.width = args_cli.camera_width
                camera_cfg.height = args_cli.camera_height
                # 两个物理步对应一个 30 Hz 控制周期，每个控制周期更新一帧。
                camera_cfg.update_period = float(cfg.sim.dt * cfg.decimation)
            else:
                camera_cfg.width = 64
                camera_cfg.height = 64
                camera_cfg.update_period = 1000.0
    if args_cli.record_video:
        cfg.viewer.resolution = (args_cli.overview_width, args_cli.overview_height)
    env = gym.make(
        args_cli.task,
        cfg=cfg,
        render_mode="rgb_array" if args_cli.record_video else None,
    )
    if args_cli.load_room or args_cli.record_video:
        env.unwrapped.cfg.record_trajectory = False
    env.reset()
    raw = env.unwrapped
    zero = torch.zeros((1, 7), device=raw.device)
    for _ in range(args_cli.warmup_steps):
        env.step(zero)
    raw._compute_intermediate_values()
    return env, raw


def reset_and_warm(env: Any, raw: Any) -> None:
    env.reset()
    zero = torch.zeros((1, 7), device=raw.device)
    for _ in range(args_cli.warmup_steps):
        env.step(zero)
    raw._compute_intermediate_values()


def manual_control_step(raw: Any, joint_target: torch.Tensor, render: bool = False) -> None:
    """只下发关节 position target；没有调用任何 root pose 写入或 teleport。"""
    raw._robot.set_joint_position_target(joint_target)
    for substep in range(int(raw.cfg.decimation)):
        raw._sim_step_counter += 1
        raw.scene.write_data_to_sim()
        raw.sim.step(render=False)
        # 只在每个控制周期末尾渲染一次：物理保持 60 Hz，视频与控制保持 30 Hz。
        if render and substep == int(raw.cfg.decimation) - 1:
            raw.sim.render()
        raw.scene.update(dt=float(raw.cfg.sim.dt))
    raw._compute_intermediate_values()


def state(raw: Any) -> dict[str, np.ndarray]:
    return {
        "joint": raw._robot.data.joint_pos[0].detach().cpu().numpy().copy(),
        "joint_velocity": raw._robot.data.joint_vel[0].detach().cpu().numpy().copy(),
        "base_position": raw.robot_base_pos[0].detach().cpu().numpy().copy(),
        "base_quaternion": raw.robot_base_rot[0].detach().cpu().numpy().copy(),
        "eef_position": raw.robot_hand_pos[0].detach().cpu().numpy().copy(),
        "eef_quaternion": raw.robot_hand_rot[0].detach().cpu().numpy().copy(),
        "root_position": raw.robot_root_pos[0].detach().cpu().numpy().copy(),
    }


def slew(current: np.ndarray, desired: np.ndarray, rates: np.ndarray, dt: float) -> np.ndarray:
    return current + np.clip(desired - current, -rates * dt, rates * dt)


def arm_ik_target(raw: Any, world_position: np.ndarray, world_rotation: np.ndarray) -> torch.Tensor:
    arm_indices = raw.robot_arm_joint_indices[2:]
    target_position = torch.as_tensor(world_position, dtype=torch.float32, device=raw.device).view(1, 3)
    target_quaternion = torch.as_tensor(
        matrix_to_quat(world_rotation), dtype=torch.float32, device=raw.device
    ).view(1, 4)
    target_position_root, target_quaternion_root = subtract_frame_transforms(
        raw.robot_root_pos, raw.robot_root_rot, target_position, target_quaternion
    )
    current_position_root, current_quaternion_root = subtract_frame_transforms(
        raw.robot_root_pos, raw.robot_root_rot, raw.robot_hand_pos, raw.robot_hand_rot
    )
    jacobian = raw._robot.root_physx_view.get_jacobians()[
        :, raw.robot_hand_body_index - 1, :, arm_indices
    ]
    raw.diff_ik_controller.set_command(
        torch.cat([target_position_root, target_quaternion_root], dim=-1)
    )
    return raw.diff_ik_controller.compute(
        current_position_root,
        current_quaternion_root,
        jacobian,
        raw._robot.data.joint_pos[:, arm_indices],
    )


def save_stage_arrays(output_dir: Path, stage: int, records: dict[str, list[np.ndarray]]) -> None:
    arrays = {key: np.stack(value) for key, value in records.items()}
    np.savez_compressed(output_dir / f"stage{stage}_trajectory.npz", **arrays)


def stage2(raw: Any, output_dir: Path) -> dict[str, Any]:
    initial = state(raw)
    base_indices = raw.robot_arm_joint_indices[:2]
    arm_indices = raw.robot_arm_joint_indices[2:]
    base_start = initial["joint"][base_indices]
    # 当前 rotate_base USD 的两个底盘执行器依次是 yaw(revolute) 与前向滑轨(prismatic)。
    sparse_waypoints = np.asarray(
        [[0.00, 0.00], [0.04, 0.03], [0.08, 0.06], [0.12, 0.09], [0.16, 0.12], [0.20, 0.15]]
    ) + base_start
    dt = float(raw.cfg.sim.dt * raw.cfg.decimation)
    rates = np.asarray([0.60, 0.30])
    command = base_start.copy()
    records = {name: [] for name in (
        "base_joint_target", "joint", "joint_velocity", "base_position", "base_quaternion",
        "eef_position", "root_position"
    )}
    for step in range(args_cli.steps_per_stage):
        waypoint_index = min(5, step * 6 // args_cli.steps_per_stage)
        command = slew(command, sparse_waypoints[waypoint_index], rates, dt)
        target = torch.as_tensor(initial["joint"], dtype=torch.float32, device=raw.device).view(1, -1)
        target[:, base_indices] = torch.as_tensor(command, dtype=torch.float32, device=raw.device)
        manual_control_step(raw, target)
        current = state(raw)
        records["base_joint_target"].append(command.copy())
        for key in records:
            if key != "base_joint_target":
                records[key].append(current[key].copy())
    save_stage_arrays(output_dir, 2, records)
    final_joint = records["joint"][-1]
    finite = bool(all(np.isfinite(np.stack(values)).all() for values in records.values()))
    final_error = np.abs(final_joint[base_indices] - sparse_waypoints[-1])
    arm_drift = float(np.max(np.abs(np.stack(records["joint"])[:, arm_indices] - initial["joint"][arm_indices])))
    root_motion = float(np.max(np.linalg.norm(np.stack(records["root_position"]) - initial["root_position"], axis=-1)))
    max_velocity = float(np.max(np.abs(np.stack(records["joint_velocity"])[:, base_indices])))
    passed = finite and float(np.max(final_error)) < 0.03 and arm_drift < 0.03 and root_motion < 1e-3
    return {
        "status": "passed" if passed else "failed",
        "controller": "rate_limited_joint_position_targets_no_root_teleport",
        "base_joint_names": [raw._robot.joint_names[index] for index in base_indices],
        "base_joint_types": ["revolute_yaw", "prismatic_translation"],
        "sparse_base_joint_waypoints": sparse_waypoints,
        "final_abs_error": final_error,
        "arm_max_abs_drift": arm_drift,
        "root_max_translation": root_motion,
        "base_joint_max_abs_velocity": max_velocity,
        "finite": finite,
        "important_constraint": (
            "当前底盘只有 yaw+单轴平移两个自由度，不能独立精确跟踪任意 WAM [x,y,yaw] 三自由度目标；"
            "本阶段验证的是可实现子空间中的执行器跟踪。"
        ),
    }


def stage3(raw: Any, output_dir: Path) -> dict[str, Any]:
    initial = state(raw)
    base_indices = raw.robot_arm_joint_indices[:2]
    arm_indices = raw.robot_arm_joint_indices[2:]
    hand_indices = raw.robot_hand_joint_indices
    base_rotation = quat_to_matrix(initial["base_quaternion"])
    eef_rotation = quat_to_matrix(initial["eef_quaternion"])
    eef_base = base_rotation.T @ (initial["eef_position"] - initial["base_position"])
    eef_rotation_base = base_rotation.T @ eef_rotation
    hand_lower = raw.robot_joint_lower_limits[hand_indices].detach().cpu().numpy()
    hand_upper = raw.robot_joint_upper_limits[hand_indices].detach().cpu().numpy()
    records = {name: [] for name in (
        "eef_target_position", "eef_target_rotation", "joint", "joint_velocity", "base_position",
        "eef_position", "eef_quaternion", "root_position", "hand_joint_target"
    )}
    waypoint_targets = []
    for waypoint in range(6):
        fraction = (waypoint + 1) / 6.0
        relative_position = eef_base + np.asarray([0.03, 0.02, 0.04]) * fraction
        target_position = initial["base_position"] + base_rotation @ relative_position
        target_rotation = base_rotation @ yaw_matrix(0.12 * fraction) @ eef_rotation_base
        waypoint_targets.append((target_position, target_rotation))
    for step in range(args_cli.steps_per_stage):
        fraction = (step + 1) / args_cli.steps_per_stage
        relative_position = eef_base + np.asarray([0.03, 0.02, 0.04]) * fraction
        target_position = initial["base_position"] + base_rotation @ relative_position
        target_rotation = base_rotation @ yaw_matrix(0.12 * fraction) @ eef_rotation_base
        arm_target = arm_ik_target(raw, target_position, target_rotation)
        target = torch.as_tensor(initial["joint"], dtype=torch.float32, device=raw.device).view(1, -1)
        target[:, arm_indices] = arm_target
        # 在轨迹前 80% 完成 hand 动作，最后 20% 保持目标，测量真实稳态误差。
        hand_progress = min(1.0, fraction / 0.8)
        hand_target = hand_lower + (0.75 - 0.25 * hand_progress) * (hand_upper - hand_lower)
        target[:, hand_indices] = torch.as_tensor(hand_target, dtype=torch.float32, device=raw.device)
        target = target.clamp(raw.robot_joint_lower_limits, raw.robot_joint_upper_limits)
        manual_control_step(raw, target)
        current = state(raw)
        records["eef_target_position"].append(target_position.copy())
        records["eef_target_rotation"].append(target_rotation.copy())
        records["hand_joint_target"].append(hand_target.copy())
        for key in records:
            if key not in ("eef_target_position", "eef_target_rotation", "hand_joint_target"):
                records[key].append(current[key].copy())
    save_stage_arrays(output_dir, 3, records)
    final_position_error = float(np.linalg.norm(records["eef_target_position"][-1] - records["eef_position"][-1]))
    final_rotation_error = rotation_error_angle(
        records["eef_target_rotation"][-1], quat_to_matrix(records["eef_quaternion"][-1])
    )
    base_joint_drift = float(
        np.max(np.abs(np.stack(records["joint"])[:, base_indices] - initial["joint"][base_indices]))
    )
    joints = np.stack(records["joint"])
    lower = raw.robot_joint_lower_limits.detach().cpu().numpy()
    upper = raw.robot_joint_upper_limits.detach().cpu().numpy()
    limit_margin = float(np.min(np.minimum(joints[:, arm_indices] - lower[arm_indices], upper[arm_indices] - joints[:, arm_indices])))
    roundtrip = initial["base_position"] + base_rotation @ (
        base_rotation.T @ (records["eef_target_position"][-1] - initial["base_position"])
    )
    transform_error = float(np.linalg.norm(roundtrip - records["eef_target_position"][-1]))
    final_hand_error = float(
        np.max(np.abs(joints[-1, hand_indices] - records["hand_joint_target"][-1]))
    )
    hand_motion = float(
        np.max(np.abs(joints[:, hand_indices] - initial["joint"][hand_indices]))
    )
    finite = bool(all(np.isfinite(np.stack(values)).all() for values in records.values()))
    passed = (
        finite
        and final_position_error < 0.08
        and final_rotation_error < 0.30
        and base_joint_drift < 0.015
        and limit_margin >= -1e-5
        and final_hand_error < 0.03
        and hand_motion > 0.05
    )
    return {
        "status": "passed" if passed else "failed",
        "controller": "arm_only_differential_ik_with_base_locked",
        "eef_waypoints_world": [position for position, _ in waypoint_targets],
        "final_position_error_m": final_position_error,
        "final_so3_error_rad": final_rotation_error,
        "base_joint_max_abs_drift": base_joint_drift,
        "world_base_world_roundtrip_error_m": transform_error,
        "arm_min_joint_limit_margin": limit_margin,
        "hand_joint_names": [raw._robot.joint_names[index] for index in hand_indices],
        "hand_dimension_count": len(hand_indices),
        "hand_final_abs_tracking_error": final_hand_error,
        "hand_max_abs_motion": hand_motion,
        "finite": finite,
    }


def stage4(raw: Any, output_dir: Path) -> dict[str, Any]:
    initial = state(raw)
    base_indices = raw.robot_arm_joint_indices[:2]
    arm_indices = raw.robot_arm_joint_indices[2:]
    anchor_position = initial["base_position"].copy()
    anchor_rotation = quat_to_matrix(initial["base_quaternion"])
    eef_position_anchor = anchor_rotation.T @ (initial["eef_position"] - anchor_position)
    eef_rotation_anchor = anchor_rotation.T @ quat_to_matrix(initial["eef_quaternion"])
    base_start = initial["joint"][base_indices]
    base_final = base_start + np.asarray([0.14, 0.10])
    base_command = base_start.copy()
    dt = float(raw.cfg.sim.dt * raw.cfg.decimation)
    rates = np.asarray([0.60, 0.30])
    records = {name: [] for name in (
        "base_joint_target", "eef_target_position", "eef_target_rotation", "joint", "joint_velocity",
        "base_position", "base_quaternion", "eef_position", "eef_quaternion", "root_position",
        "wrong_reanchored_target_position"
    )}
    recorder = None
    video_path = output_dir / "stage4_control_mosaic.mp4"
    try:
        if args_cli.record_video:
            recorder = Stage4VideoRecorder(video_path)
            # 默认 viewer 位于房间外侧，容易被墙遮挡。这里以机器人初始底盘为参考，
            # 把第三人称相机放到近距离斜后方，并看向机器人上半身与前方工作台。
            overview_eye = initial["base_position"] + np.asarray([1.6, -1.2, 1.55])
            overview_target = initial["base_position"] + np.asarray([0.0, 0.25, 0.90])
            raw.sim.set_camera_view(eye=overview_eye, target=overview_target)
            # 首次调用会创建第三人称 render product；提前创建以免正式轨迹首帧为空。
            raw.render()
            raw.sim.render()
        for step in range(args_cli.steps_per_stage):
            fraction = (step + 1) / args_cli.steps_per_stage
            desired_base = base_start + (base_final - base_start) * fraction
            base_command = slew(base_command, desired_base, rates, dt)
            eef_position_relative = eef_position_anchor + np.asarray([0.02, -0.01, 0.03]) * fraction
            target_position = anchor_position + anchor_rotation @ eef_position_relative
            target_rotation = anchor_rotation @ yaw_matrix(0.08 * fraction) @ eef_rotation_anchor
            arm_target = arm_ik_target(raw, target_position, target_rotation)
            target = torch.as_tensor(initial["joint"], dtype=torch.float32, device=raw.device).view(1, -1)
            target[:, base_indices] = torch.as_tensor(base_command, dtype=torch.float32, device=raw.device)
            target[:, arm_indices] = arm_target
            target = target.clamp(raw.robot_joint_lower_limits, raw.robot_joint_upper_limits)
            manual_control_step(raw, target, render=bool(recorder))
            current = state(raw)
            current_base_rotation = quat_to_matrix(current["base_quaternion"])
            wrong_target = current["base_position"] + current_base_rotation @ eef_position_relative
            records["base_joint_target"].append(base_command.copy())
            records["eef_target_position"].append(target_position.copy())
            records["eef_target_rotation"].append(target_rotation.copy())
            records["wrong_reanchored_target_position"].append(wrong_target)
            for key in records:
                if key not in ("base_joint_target", "eef_target_position", "eef_target_rotation", "wrong_reanchored_target_position"):
                    records[key].append(current[key].copy())
            if recorder is not None:
                recorder.add_frame(
                    raw.render(),
                    raw._camera_head.data.output["rgb"],
                    raw._camera_arm.data.output["rgb"],
                    step + 1,
                    args_cli.steps_per_stage,
                )
    finally:
        if recorder is not None:
            recorder.close()
    save_stage_arrays(output_dir, 4, records)
    joints = np.stack(records["joint"])
    final_base_error = np.abs(joints[-1, base_indices] - base_final)
    final_position_error = float(np.linalg.norm(records["eef_target_position"][-1] - records["eef_position"][-1]))
    final_rotation_error = rotation_error_angle(
        records["eef_target_rotation"][-1], quat_to_matrix(records["eef_quaternion"][-1])
    )
    base_body_motion = float(
        np.max(np.linalg.norm(np.stack(records["base_position"]) - initial["base_position"], axis=-1))
    )
    immutable_target = np.stack(records["eef_target_position"])
    wrong_reanchored = np.stack(records["wrong_reanchored_target_position"])
    reanchor_drift = float(np.max(np.linalg.norm(wrong_reanchored - immutable_target, axis=-1)))
    finite = bool(all(np.isfinite(np.stack(values)).all() for values in records.values()))
    passed = finite and float(np.max(final_base_error)) < 0.04 and final_position_error < 0.10 and final_rotation_error < 0.35 and base_body_motion > 0.02
    result = {
        "status": "passed" if passed else "failed",
        "controller": "shared_immutable_anchor_base_joint_tracking_plus_arm_only_ik",
        "anchor_world_position": anchor_position,
        "base_final_abs_error": final_base_error,
        "eef_final_position_error_m": final_position_error,
        "eef_final_so3_error_rad": final_rotation_error,
        "base_body_max_translation_m": base_body_motion,
        "wrong_current_base_reanchor_max_target_drift_m": reanchor_drift,
        "shared_anchor_check": bool(reanchor_drift > 1e-3),
        "finite": finite,
    }
    if args_cli.record_video:
        result["video"] = {
            "path": str(video_path),
            "fps": args_cli.video_fps,
            "frame_count": args_cli.steps_per_stage,
            "duration_s": args_cli.steps_per_stage / args_cli.video_fps,
            "resolution": [args_cli.overview_width, args_cli.overview_height + args_cli.camera_height],
            "views": ["third_person", "g1_head_rgb", "g1_wrist_rgb"],
            "third_person_eye": overview_eye,
            "third_person_target": overview_target,
        }
    return result


def collision_coverage() -> dict[str, Any]:
    import omni.usd
    from pxr import Usd

    stage = omni.usd.get_context().get_stage()
    robot_count = 0
    room_count = 0
    # GenieSim 房间大量使用 instanceable 资产；默认 Stage.Traverse() 不进入
    # instance proxy，必须显式遍历代理才能看到实际 Mesh 上的 CollisionAPI。
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            path = str(prim.GetPath())
            robot_count += int("/Robot/" in path)
            room_count += int(path.startswith("/World/Room"))
    collision_schema_present = bool(robot_count > 0 and room_count > 0)
    return {
        "robot_collision_prim_count": robot_count,
        "room_collision_prim_count": room_count,
        "collision_schema_present": collision_schema_present,
        "impact_test_performed": False,
        "note": (
            "已确认机器人与房间碰撞 schema，并在完整房间中执行安全小幅轨迹；本轮未故意撞击障碍物。"
            if collision_schema_present
            else "当前房间未枚举到 CollisionAPI；此报告不能证明房间碰撞有效，应改用本地 GenieSim 房间复测。"
        ),
    }


def main() -> int:
    output_dir = args_cli.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"status": "running", "stages": {}, "errors": []}
    save_json(output_dir / "control_validation_report.json", report)
    env = None
    try:
        env, raw = make_environment(output_dir)
        report["sim"] = {
            "physics_hz": 1.0 / float(raw.cfg.sim.dt),
            "control_hz": 1.0 / float(raw.cfg.sim.dt * raw.cfg.decimation),
            "decimation": int(raw.cfg.decimation),
            "robot_usd": str(raw.cfg.robot_cfg.spawn.usd_path),
            "root_teleport_used": False,
        }
        report["collision"] = collision_coverage()
        runners = {2: stage2, 3: stage3, 4: stage4}
        for stage in args_cli.stages:
            print(f"[G1 CONTROL VALIDATION] stage={stage} start", flush=True)
            reset_and_warm(env, raw)
            report["stages"][str(stage)] = runners[stage](raw, output_dir)
            save_json(output_dir / "control_validation_report.json", report)
            print(
                f"[G1 CONTROL VALIDATION] stage={stage} status={report['stages'][str(stage)]['status']}",
                flush=True,
            )
        statuses = [item["status"] for item in report["stages"].values()]
        report["status"] = "passed" if statuses and all(status == "passed" for status in statuses) else "failed"
        save_json(output_dir / "control_validation_report.json", report)
        return 0 if report["status"] == "passed" else 2
    except Exception as error:
        report["status"] = "failed"
        report["errors"].append(f"{type(error).__name__}: {error}")
        report["traceback"] = traceback.format_exc()
        save_json(output_dir / "control_validation_report.json", report)
        print(report["traceback"], file=sys.stderr)
        return 1
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    exit_code = main()
    simulation_app.close()
    raise SystemExit(exit_code)
