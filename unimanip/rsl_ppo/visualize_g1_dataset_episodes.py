#!/usr/bin/env python3
"""按训练/验证划分重建并可视化 MobileManiBench G1 数据集 episode 初始状态。

主进程读取 ``plan_splits.json`` 和 ``source_episodes.jsonl``，按 split、任务、
数量和随机种子选择 episode。每个 episode 由独立 Isaac Sim 子进程加载，恢复房间、
G1、任务物体及 articulation 关节初始状态，并输出 overview/front/head/wrist RGB。

该脚本只用于数据集场景的视觉核验，不执行 PPO/WAM，也不推进闭环控制轨迹。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
import subprocess
import sys
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata_dir", type=Path, required=True)
    parser.add_argument("--assets_root", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--task",
        action="append",
        default=[],
        help="只选择指定任务，可重复传入，例如 --task 'open window'。",
    )
    parser.add_argument(
        "--selection",
        choices=("random", "first"),
        default="random",
        help="从过滤后的 split 中随机采样，或按 episode_index 取前 N 个。",
    )
    parser.add_argument(
        "--episode_index",
        type=int,
        action="append",
        default=[],
        help="显式选择 episode；传入后忽略 split/count/selection。可重复传入。",
    )
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--resolution", type=int, default=520)
    parser.add_argument("--rt_subframes", type=int, default=8)
    parser.add_argument("--warmup_updates", type=int, default=8)
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--reference_episode_dir",
        type=Path,
        default=None,
        help=(
            "可选的官方 episode 目录。提供后读取 state_infos.pkl，并按 "
            "--frame_index 恢复与官方视频同索引的机器人关节状态。"
        ),
    )
    parser.add_argument(
        "--frame_index",
        type=int,
        default=None,
        help="官方视频/trajectory 帧索引；需要同时提供 --reference_episode_dir。",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="只验证 episode 选择和资产映射，不启动 Isaac Sim。",
    )
    # 以下参数仅由主进程启动同一脚本的 worker 时使用。
    parser.add_argument("--worker_episode", type=int, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.count <= 0:
        parser.error("--count 必须大于 0")
    if args.gpu_id < 0:
        parser.error("--gpu_id 不能为负数")
    if args.resolution <= 0:
        parser.error("--resolution 必须大于 0")
    if args.frame_index is not None and args.frame_index < 0:
        parser.error("--frame_index 不能为负数")
    if args.frame_index is not None and args.reference_episode_dir is None:
        parser.error("--frame_index 需要同时提供 --reference_episode_dir")
    return args


ARGS = parse_args()


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2)


def metadata_paths(metadata_dir: Path) -> dict[str, Path]:
    paths = {
        "splits": metadata_dir / "plan_splits.json",
        "episodes": metadata_dir / "episodes.jsonl",
        "source_episodes": metadata_dir / "source_episodes.jsonl",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("缺少数据集元数据：\n" + "\n".join(missing))
    return paths


def load_jsonl_by_indices(path: Path, wanted: set[int]) -> dict[int, dict[str, Any]]:
    result: dict[int, dict[str, Any]] = {}
    if not wanted:
        return result
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            index = int(record["episode_index"])
            if index in wanted:
                result[index] = record
                if len(result) == len(wanted):
                    break
    missing = sorted(wanted - set(result))
    if missing:
        raise IndexError(f"元数据中找不到 episode_index：{missing}")
    return result


def select_episode_indices(args: argparse.Namespace) -> tuple[list[int], dict[int, list[str]]]:
    paths = metadata_paths(args.metadata_dir)
    split_data = read_json(paths["splits"])["splits"]
    split_indices = [int(item) for item in split_data[args.split]["episode_indices"]]

    if args.episode_index:
        selected = list(dict.fromkeys(args.episode_index))
    else:
        selected = split_indices

    episode_tasks: dict[int, list[str]] = {}
    wanted = set(selected)
    with paths["episodes"].open("r", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            index = int(record["episode_index"])
            if index in wanted:
                episode_tasks[index] = list(record.get("tasks", []))

    if args.task and not args.episode_index:
        task_filter = set(args.task)
        selected = [
            index
            for index in selected
            if task_filter.intersection(episode_tasks.get(index, []))
        ]

    if not args.episode_index:
        if args.selection == "random":
            generator = random.Random(args.seed)
            generator.shuffle(selected)
        else:
            selected.sort()
        selected = selected[: args.count]

    if not selected:
        raise RuntimeError("当前 split/task 过滤条件没有选出任何 episode")
    return selected, episode_tasks


def object_asset_id(source_taxonomy: dict[str, Any]) -> str:
    """从 ``100141-joint_...`` 等路径段中提取资产 ID。"""
    for part in reversed(source_taxonomy.get("object_path_parts", [])):
        prefix = str(part).split("-joint_", maxsplit=1)[0]
        if prefix.isdigit() and prefix != "0000":
            return prefix
    raise ValueError(f"无法从 source_taxonomy 提取 object id：{source_taxonomy}")


def resolve_room_asset(assets_root: Path, room_infos: dict[str, Any]) -> Path:
    """把数据生产机上的旧绝对路径映射到当前 Assets。"""
    old_path = str(room_infos["usd_path"]).replace("\\", "/")
    marker = "/room/"
    if marker not in old_path:
        raise ValueError(f"无法解析 room usd_path：{old_path}")
    relative = old_path.split(marker, maxsplit=1)[1]
    if relative.startswith("GenieSimAssets/"):
        relative = "GenieSim/" + relative.removeprefix("GenieSimAssets/")
    elif relative.startswith("Isaac/"):
        relative = "IsaacSim/" + relative.removeprefix("Isaac/")
    resolved = (assets_root / "room" / relative).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"房间资产不存在：{resolved}（来自 {old_path}）")
    return resolved


def resolve_object_asset(assets_root: Path, source_taxonomy: dict[str, Any]) -> Path:
    asset_type = str(source_taxonomy["asset_type"])
    object_group = str(source_taxonomy["object_group"])
    asset_id = object_asset_id(source_taxonomy)
    resolved = (
        assets_root / asset_type / "process" / object_group / asset_id / "mobility.usd"
    ).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"任务物体资产不存在：{resolved}")
    return resolved


def resolve_object_scene_config(episode: dict[str, Any]) -> dict[str, Any]:
    """读取正式数据生成环境使用的物体类别缩放和物理属性。

    数据集元信息只记录了物体类型和类别，没有把 ``analysis_scene.yaml`` 中的
    ``scale`` 展开进去。若忽略这里的缩放，例如 dishwasher 会从 0.4 错载成
    1.0，线性尺寸会放大 2.5 倍，机器人本体相机的构图也会完全错误。
    """
    import yaml

    config_path = Path(__file__).resolve().parents[1] / "configs/data/analysis_scene.yaml"
    with config_path.open("r", encoding="utf-8") as file:
        scene_analysis = yaml.safe_load(file)
    taxonomy = episode["source_taxonomy"]
    asset_type = str(taxonomy["asset_type"])
    object_group = str(taxonomy["object_group"])
    try:
        config = dict(scene_analysis["object"][asset_type][object_group])
    except KeyError as error:
        raise KeyError(
            f"analysis_scene.yaml 缺少物体配置：{asset_type}/{object_group}"
        ) from error
    config["scale"] = float(config.get("scale", 1.0))
    return config


def resolve_episode_assets(
    episode: dict[str, Any], assets_root: Path
) -> dict[str, str]:
    return {
        "room_usd": str(resolve_room_asset(assets_root, episode["scene"]["room_infos"])),
        "robot_usd": str((assets_root / "g1_robot_rotate/g1_robot.usd").resolve()),
        "object_usd": str(resolve_object_asset(assets_root, episode["source_taxonomy"])),
    }


def batch_main() -> int:
    metadata_dir = ARGS.metadata_dir.expanduser().resolve()
    assets_root = ARGS.assets_root.expanduser().resolve()
    output_dir = ARGS.output_dir.expanduser().resolve()
    if not assets_root.is_dir():
        raise FileNotFoundError(f"Assets 根目录不存在：{assets_root}")
    output_dir.mkdir(parents=True, exist_ok=True)

    selected, episode_tasks = select_episode_indices(ARGS)
    if ARGS.reference_episode_dir is not None and len(selected) != 1:
        raise ValueError(
            "--reference_episode_dir 只对应一个官方 episode，请同时只传一个 "
            "--episode_index"
        )
    paths = metadata_paths(metadata_dir)
    episodes = load_jsonl_by_indices(paths["source_episodes"], set(selected))

    samples = []
    for index in selected:
        episode = episodes[index]
        assets = resolve_episode_assets(episode, assets_root)
        object_scene_config = resolve_object_scene_config(episode)
        samples.append(
            {
                "episode_index": index,
                "tasks": episode_tasks.get(index, []),
                "asset_type": episode["source_taxonomy"]["asset_type"],
                "object_group": episode["source_taxonomy"]["object_group"],
                "object_id": object_asset_id(episode["source_taxonomy"]),
                "object_scale": object_scene_config["scale"],
                **assets,
            }
        )

    batch_summary: dict[str, Any] = {
        "status": "dry_run" if ARGS.dry_run else "running",
        "split": ARGS.split,
        "requested_count": ARGS.count,
        "selected_count": len(selected),
        "seed": ARGS.seed,
        "task_filter": ARGS.task,
        "gpu_id": ARGS.gpu_id,
        "resolution": ARGS.resolution,
        "reference_episode_dir": (
            str(ARGS.reference_episode_dir.expanduser().resolve())
            if ARGS.reference_episode_dir is not None
            else None
        ),
        "frame_index": ARGS.frame_index,
        "samples": samples,
        "passed": [],
        "failed": [],
    }
    write_json(output_dir / "batch_summary.json", batch_summary)

    print(f"[SELECT] split={ARGS.split} episodes={selected}", flush=True)
    for sample in samples:
        print(
            "[ASSET] "
            f"episode={sample['episode_index']} tasks={sample['tasks']} "
            f"object={sample['asset_type']}/{sample['object_group']}/{sample['object_id']} "
            f"scale={sample['object_scale']} "
            f"room={Path(sample['room_usd']).name}",
            flush=True,
        )

    if ARGS.dry_run:
        print(f"[DONE] Dry-run summary: {output_dir / 'batch_summary.json'}")
        return 0

    script_path = Path(__file__).resolve()
    for index in selected:
        command = [
            sys.executable,
            str(script_path),
            "--metadata_dir",
            str(metadata_dir),
            "--assets_root",
            str(assets_root),
            "--output_dir",
            str(output_dir),
            "--gpu_id",
            str(ARGS.gpu_id),
            "--resolution",
            str(ARGS.resolution),
            "--rt_subframes",
            str(ARGS.rt_subframes),
            "--warmup_updates",
            str(ARGS.warmup_updates),
            "--worker_episode",
            str(index),
        ]
        command.append("--headless" if ARGS.headless else "--no-headless")
        if ARGS.reference_episode_dir is not None:
            command.extend(
                [
                    "--reference_episode_dir",
                    str(ARGS.reference_episode_dir.expanduser().resolve()),
                ]
            )
        if ARGS.frame_index is not None:
            command.extend(["--frame_index", str(ARGS.frame_index)])
        print(f"[RENDER] episode={index}", flush=True)
        result = subprocess.run(command, check=False)
        worker_status_path = output_dir / f"episode_{index:06d}" / "worker_status.json"
        if worker_status_path.is_file():
            worker_status = read_json(worker_status_path)
        else:
            worker_status = {
                "status": "failed",
                "error": "worker 未生成 worker_status.json",
            }
        if result.returncode == 0 and worker_status.get("status") == "passed":
            batch_summary["passed"].append(index)
        else:
            batch_summary["failed"].append(
                {
                    "episode_index": index,
                    "returncode": result.returncode,
                    "worker_status": worker_status,
                }
            )
        write_json(output_dir / "batch_summary.json", batch_summary)

    batch_summary["status"] = "passed" if not batch_summary["failed"] else "partial_failure"
    write_json(output_dir / "batch_summary.json", batch_summary)
    print(
        f"[DONE] passed={len(batch_summary['passed'])} failed={len(batch_summary['failed'])} "
        f"summary={output_dir / 'batch_summary.json'}",
        flush=True,
    )
    return 0 if not batch_summary["failed"] else 1


def quaternion_from_euler_xyz_degrees(rotation: list[float]) -> tuple[float, float, float, float]:
    roll, pitch, yaw = [math.radians(float(value)) for value in rotation]
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


def worker_main() -> int:
    # SimulationApp 必须在导入 omni/pxr/replicator 前创建。
    from isaacsim import SimulationApp

    simulation_app = SimulationApp(
        launch_config={
            "renderer": "RaytracedLighting",
            "headless": ARGS.headless,
            "fast_shutdown": True,
            "multi_gpu": False,
            "active_gpu": ARGS.gpu_id,
            "physics_gpu": ARGS.gpu_id,
            "width": ARGS.resolution,
            "height": ARGS.resolution,
        }
    )

    exit_status = 0
    try:
        import carb.settings
        import numpy as np
        import omni.replicator.core as rep
        import omni.timeline
        import omni.usd
        import torch
        from PIL import Image
        from pxr import Gf, Sdf, Semantics, UsdGeom

        import isaaclab.sim as sim_utils
        from isaaclab.assets import Articulation
        from isaaclab.assets.articulation import ArticulationCfg

        metadata_dir = ARGS.metadata_dir.expanduser().resolve()
        assets_root = ARGS.assets_root.expanduser().resolve()
        episode_index = int(ARGS.worker_episode)
        episode = load_jsonl_by_indices(
            metadata_paths(metadata_dir)["source_episodes"], {episode_index}
        )[episode_index]
        assets = resolve_episode_assets(episode, assets_root)
        object_scene_config = resolve_object_scene_config(episode)
        episode_dir = ARGS.output_dir.expanduser().resolve() / f"episode_{episode_index:06d}"
        episode_dir.mkdir(parents=True, exist_ok=True)
        worker_status_path = episode_dir / "worker_status.json"
        write_json(
            worker_status_path,
            {"status": "running", "episode_index": episode_index},
        )

        def add_reference(
            prim_path: str,
            usd_path: str,
            translation: list[float],
            quaternion_wxyz: list[float] | tuple[float, float, float, float],
            scale: float = 1.0,
        ):
            prim = stage.DefinePrim(prim_path, "Xform")
            prim.GetReferences().AddReference(usd_path)
            xform = UsdGeom.Xformable(prim)
            xform.ClearXformOpOrder()
            xform.AddTranslateOp().Set(Gf.Vec3d(*[float(x) for x in translation]))
            q = [float(x) for x in quaternion_wxyz]
            xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(
                Gf.Quatd(q[0], Gf.Vec3d(*q[1:]))
            )
            if scale != 1.0:
                # 部分 PartNet 根 Prim 已声明 double3 scale；精度必须保持一致，
                # 否则 USD 会因重复定义同名但不同类型的 xformOp 抛出异常。
                xform.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(
                    Gf.Vec3d(scale, scale, scale)
                )

        def add_room_reference(
            prim_path: str,
            usd_path: str,
            translation: list[float],
            rotation_xyz_degrees: list[float],
            scale: float,
        ):
            """严格复刻 ``UniManipEnv._reset_idx`` 对房间 Xform 的写法。"""
            prim = stage.DefinePrim(prim_path, "Xform")
            prim.GetReferences().AddReference(usd_path)
            xform = UsdGeom.Xformable(prim)
            xform.ClearXformOpOrder()
            xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(
                Gf.Vec3d(*[float(x) for x in translation])
            )
            xform.AddRotateXYZOp(UsdGeom.XformOp.PrecisionFloat).Set(
                Gf.Vec3f(*[float(x) for x in rotation_xyz_degrees])
            )
            xform.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(
                Gf.Vec3d(float(scale), float(scale), float(scale))
            )

        def set_semantic_class(prim_path: str, class_name: str) -> None:
            """添加与正式 UsdFileCfg ``semantic_tags`` 等价的 class 标签。"""
            prim = stage.GetPrimAtPath(prim_path)
            semantics = Semantics.SemanticsAPI.Apply(prim, "Semantics")
            semantics.CreateSemanticTypeAttr().Set("class")
            semantics.CreateSemanticDataAttr().Set(class_name)

        def multiply_quaternions(left, right):
            lw, lx, ly, lz = left
            rw, rx, ry, rz = right
            return (
                lw * rw - lx * rx - ly * ry - lz * rz,
                lw * rx + lx * rw + ly * rz - lz * ry,
                lw * ry - lx * rz + ly * rw + lz * rx,
                lw * rz + lx * ry - ly * rx + lz * rw,
            )

        def add_onboard_camera(prim_path, translation, world_quaternion):
            parent = prim_path.rsplit("/", 1)[0]
            if not stage.GetPrimAtPath(parent).IsValid():
                raise RuntimeError(f"本体相机挂载 link 不存在：{parent}")
            camera = UsdGeom.Camera.Define(stage, prim_path)
            camera.GetFocalLengthAttr().Set(18.0)
            camera.GetFocusDistanceAttr().Set(1.0)
            camera.GetHorizontalApertureAttr().Set(36.0)
            camera.GetVerticalApertureAttr().Set(36.0)
            camera.GetClippingRangeAttr().Set(Gf.Vec2f(0.01, 1000.0))
            orientation = multiply_quaternions(
                world_quaternion, (0.5, 0.5, -0.5, -0.5)
            )
            xform = UsdGeom.Xformable(camera.GetPrim())
            xform.ClearXformOpOrder()
            xform.AddTranslateOp().Set(Gf.Vec3d(*translation))
            xform.AddOrientOp(UsdGeom.XformOp.PrecisionFloat).Set(
                Gf.Quatf(orientation[0], Gf.Vec3f(*orientation[1:]))
            )
            return prim_path

        omni.usd.get_context().new_stage()
        stage = omni.usd.get_context().get_stage()
        stage.DefinePrim("/World", "Xform")
        # 使用与正式 Isaac Lab 环境一致的 PhysX Tensor/SimulationContext 路径。
        sim = sim_utils.SimulationContext(
            sim_utils.SimulationCfg(device=f"cuda:{ARGS.gpu_id}", dt=1.0 / 60.0)
        )

        room_info = episode["scene"]["room_infos"]
        room_state = episode["init"]["room"]
        robot_state = episode["init"]["robot"]
        object_state = episode["init"]["object"]
        robot_root = robot_state["root_link_state_w"][0]
        object_root = object_state["root_link_state_w"][0]

        # 官方视频第 k 帧与 state_infos.pkl 中各 trajectory 字段的第 k 项对齐。
        # ``init`` 是 reset 状态，视频第 0 帧则通常对应 time==1，二者不能混用。
        reference_state = None
        frame_index = ARGS.frame_index
        robot_joint_pos = robot_state["joint_pos"][0]
        robot_joint_vel = robot_state["joint_vel"][0]
        if ARGS.reference_episode_dir is not None:
            reference_dir = ARGS.reference_episode_dir.expanduser().resolve()
            state_path = reference_dir / "state_infos.pkl"
            if not state_path.is_file():
                raise FileNotFoundError(f"官方参考状态不存在：{state_path}")
            with state_path.open("rb") as file:
                reference_state = pickle.load(file)
            frame_index = 0 if frame_index is None else frame_index
            frame_count = int(len(reference_state["time"]))
            if frame_index >= frame_count:
                raise IndexError(
                    f"frame_index={frame_index} 超出官方 trajectory 长度 {frame_count}"
                )
            robot_joint_frame = np.asarray(reference_state["robot_joint"])[frame_index]
            robot_joint_pos = robot_joint_frame[:, 0].tolist()
            robot_joint_vel = robot_joint_frame[:, 1].tolist()

        add_room_reference(
            "/World/Room",
            assets["room_usd"],
            room_state["room_pos"],
            room_state["room_rot"],
            float(room_info.get("scale", 1.0)),
        )
        # Robot/Object 的世界位姿只允许由 PhysX articulation 写一次。若这里也把
        # 记录位姿写到父 Xform，随后 write_root_pose_to_sim 会形成重复变换风险。
        add_reference(
            "/World/G1", assets["robot_usd"], (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)
        )
        add_reference(
            "/World/Object",
            assets["object_usd"],
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0, 0.0),
            object_scene_config["scale"],
        )
        set_semantic_class("/World/G1", "robot")
        set_semantic_class("/World/Object", "object")

        # spawn=None 表示资产已经通过 USD Reference 存在，只让 Isaac Lab 为其
        # 创建可写状态的 Articulation wrapper。
        robot_articulation = Articulation(
            ArticulationCfg(prim_path="/World/G1", spawn=None, actuators={})
        )
        object_articulation = Articulation(
            ArticulationCfg(prim_path="/World/Object", spawn=None, actuators={})
        )

        # 与 UniManipEnv._setup_scene 的正式录制光源完全一致。
        light = stage.DefinePrim("/World/Light", "DomeLight")
        light.CreateAttribute("inputs:intensity", Sdf.ValueTypeNames.Float).Set(2000.0)
        light.CreateAttribute("inputs:color", Sdf.ValueTypeNames.Color3f).Set(
            (0.75, 0.75, 0.75)
        )

        head_camera = add_onboard_camera(
            "/World/G1/head_link2/Camera_DatasetHead",
            (0.1, 0.0, 0.0),
            (0.7071, 0.7071, 0.0, 0.0),
        )
        wrist_camera = add_onboard_camera(
            "/World/G1/gripper_r_base_link/Camera_DatasetWrist",
            (0.0, 0.05, 0.05),
            (0.7071, 0.0, -0.7071, 0.0),
        )

        # reset 初始化 PhysX tensor views，但还没有执行用户控制 tick。
        sim.reset()

        def restore_articulation_state(
            articulation: Articulation,
            root_state: list[float],
            positions: list[float],
            velocities: list[float],
        ) -> dict[str, Any]:
            count = int(articulation.num_joints)
            if count != len(positions):
                raise RuntimeError(
                    f"{articulation.cfg.prim_path} DOF 数不匹配："
                    f"USD={count}, metadata={len(positions)}"
                )
            if len(velocities) != count:
                raise RuntimeError(
                    f"{articulation.cfg.prim_path} velocity 数不匹配："
                    f"USD={count}, metadata={len(velocities)}"
                )
            device = articulation.device
            articulation.write_root_pose_to_sim(
                torch.tensor([root_state[:7]], dtype=torch.float32, device=device)
            )
            articulation.write_root_velocity_to_sim(
                torch.tensor([root_state[7:13]], dtype=torch.float32, device=device)
            )
            articulation.write_joint_state_to_sim(
                torch.tensor([positions], dtype=torch.float32, device=device),
                torch.tensor([velocities], dtype=torch.float32, device=device),
            )
            return {
                "articulation_path": articulation.cfg.prim_path,
                "dof_count": count,
                "dof_names": list(articulation.joint_names),
            }

        robot_restore = restore_articulation_state(
            robot_articulation,
            robot_root,
            robot_joint_pos,
            robot_joint_vel,
        )
        object_restore = restore_articulation_state(
            object_articulation,
            object_root,
            object_state["joint_pos"][0],
            object_state["joint_vel"][0],
        )
        sim.forward()

        def quaternion_angle_degrees(left, right) -> float:
            left = np.asarray(left, dtype=np.float64)
            right = np.asarray(right, dtype=np.float64)
            left /= max(float(np.linalg.norm(left)), 1.0e-12)
            right /= max(float(np.linalg.norm(right)), 1.0e-12)
            cosine = float(np.clip(abs(np.dot(left, right)), 0.0, 1.0))
            return float(math.degrees(2.0 * math.acos(cosine)))

        def pose_comparison(actual_position, actual_quaternion, expected_pose):
            """比较世界位姿；expected_pose 可以是 xyz+quat 或 xyz+RPY(rad)。"""
            expected_pose = np.asarray(expected_pose, dtype=np.float64)
            if expected_pose.shape[0] == 6:
                expected_quaternion = quaternion_from_euler_xyz_degrees(
                    [math.degrees(float(x)) for x in expected_pose[3:6]]
                )
            elif expected_pose.shape[0] >= 7:
                expected_quaternion = expected_pose[3:7]
            else:
                raise ValueError(f"无法解析参考位姿：shape={expected_pose.shape}")
            actual_position = np.asarray(actual_position, dtype=np.float64)
            actual_quaternion = np.asarray(actual_quaternion, dtype=np.float64)
            return {
                "actual_position": actual_position.tolist(),
                "expected_position": expected_pose[:3].tolist(),
                "position_error_m": float(
                    np.linalg.norm(actual_position - expected_pose[:3])
                ),
                "actual_quaternion_wxyz": actual_quaternion.tolist(),
                "expected_quaternion_wxyz": np.asarray(
                    expected_quaternion, dtype=np.float64
                ).tolist(),
                "rotation_error_deg": quaternion_angle_degrees(
                    actual_quaternion, expected_quaternion
                ),
            }

        def rotate_vector(quaternion, vector) -> np.ndarray:
            quaternion = np.asarray(quaternion, dtype=np.float64)
            quaternion /= max(float(np.linalg.norm(quaternion)), 1.0e-12)
            vector_quaternion = np.asarray(
                [0.0, float(vector[0]), float(vector[1]), float(vector[2])]
            )
            conjugate = quaternion * np.asarray([1.0, -1.0, -1.0, -1.0])
            return np.asarray(
                multiply_quaternions(
                    multiply_quaternions(quaternion, vector_quaternion), conjugate
                )[1:]
            )

        def mounted_camera_world_pose(
            parent_body_name: str, offset_position, offset_world_quaternion
        ) -> tuple[list[float], list[float]]:
            """由 PhysX link 位姿计算相机位姿，避开未同步的 USD/Fabric Xform。

            正式 Camera API 的 ``get_world_poses`` 从 Fabric 读取；直接用 USD
            XformCache 会看到加载时的旧 link 姿态。这里按同一刚体变换组合父 link
            世界位姿和 Camera OffsetCfg，并保留官方记录使用的 world convention。
            """
            try:
                body_index = list(robot_articulation.body_names).index(parent_body_name)
            except ValueError as error:
                raise RuntimeError(
                    f"G1 articulation 中找不到相机父 link：{parent_body_name}"
                ) from error
            parent_position = (
                robot_articulation.data.body_link_pos_w[0, body_index]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
            )
            parent_quaternion = (
                robot_articulation.data.body_link_quat_w[0, body_index]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
            )
            camera_position = parent_position + rotate_vector(
                parent_quaternion, offset_position
            )
            camera_quaternion = np.asarray(
                multiply_quaternions(parent_quaternion, offset_world_quaternion),
                dtype=np.float64,
            )
            camera_quaternion /= max(
                float(np.linalg.norm(camera_quaternion)), 1.0e-12
            )
            return camera_position.tolist(), camera_quaternion.tolist()

        def collect_state_diagnostics() -> dict[str, Any]:
            """从 PhysX 和 USD 回读状态，不能只相信 write_* 调用没有报错。"""
            robot_articulation.update(0.0)
            object_articulation.update(0.0)
            robot_root_actual = (
                robot_articulation.data.root_link_state_w[0].detach().cpu().numpy()
            )
            object_root_actual = (
                object_articulation.data.root_link_state_w[0].detach().cpu().numpy()
            )
            robot_joint_actual = (
                robot_articulation.data.joint_pos[0].detach().cpu().numpy()
            )
            object_joint_actual = (
                object_articulation.data.joint_pos[0].detach().cpu().numpy()
            )
            head_position, head_quaternion = mounted_camera_world_pose(
                "head_link2", (0.1, 0.0, 0.0), (0.7071, 0.7071, 0.0, 0.0)
            )
            wrist_position, wrist_quaternion = mounted_camera_world_pose(
                "gripper_r_base_link",
                (0.0, 0.05, 0.05),
                (0.7071, 0.0, -0.7071, 0.0),
            )

            robot_joint_expected = np.asarray(robot_joint_pos, dtype=np.float64)
            object_joint_expected = np.asarray(
                object_state["joint_pos"][0], dtype=np.float64
            )
            diagnostics: dict[str, Any] = {
                "robot_root": pose_comparison(
                    robot_root_actual[:3], robot_root_actual[3:7], robot_root[:7]
                ),
                "object_root": pose_comparison(
                    object_root_actual[:3], object_root_actual[3:7], object_root[:7]
                ),
                "robot_joint": {
                    "max_abs_error_rad": float(
                        np.max(np.abs(robot_joint_actual - robot_joint_expected))
                    ),
                    "mean_abs_error_rad": float(
                        np.mean(np.abs(robot_joint_actual - robot_joint_expected))
                    ),
                    "actual": robot_joint_actual.astype(float).tolist(),
                    "expected": robot_joint_expected.astype(float).tolist(),
                },
                "object_joint": {
                    "max_abs_error_rad": float(
                        np.max(np.abs(object_joint_actual - object_joint_expected))
                    ),
                    "actual": object_joint_actual.astype(float).tolist(),
                    "expected": object_joint_expected.astype(float).tolist(),
                },
                "head_camera": {
                    "actual_position": head_position,
                    "actual_quaternion_wxyz": head_quaternion,
                },
                "wrist_camera": {
                    "actual_position": wrist_position,
                    "actual_quaternion_wxyz": wrist_quaternion,
                },
            }
            if reference_state is not None:
                head_expected = np.asarray(reference_state["camera_head_pose"])[
                    frame_index
                ]
                wrist_expected = np.asarray(reference_state["camera_arm_pose"])[
                    frame_index
                ]
                diagnostics["head_camera"] = pose_comparison(
                    head_position, head_quaternion, head_expected
                )
                diagnostics["wrist_camera"] = pose_comparison(
                    wrist_position, wrist_quaternion, wrist_expected
                )

                base_expected = np.asarray(reference_state["robot_base"])[frame_index]
                try:
                    base_index = list(robot_articulation.body_names).index("base_link")
                except ValueError as error:
                    raise RuntimeError("G1 articulation 中找不到 base_link") from error
                base_position = (
                    robot_articulation.data.body_link_pos_w[0, base_index]
                    .detach()
                    .cpu()
                    .numpy()
                )
                base_quaternion = (
                    robot_articulation.data.body_link_quat_w[0, base_index]
                    .detach()
                    .cpu()
                    .numpy()
                )
                diagnostics["robot_base"] = pose_comparison(
                    base_position, base_quaternion, base_expected[:6]
                )
            return diagnostics

        state_before_render = collect_state_diagnostics()

        # 必须在恢复 episode 状态之后再创建 RenderProduct。否则 sim.reset() 的
        # 默认姿态会进入 DLSS/TAA 历史，机器人瞬移后仅 warmup 数帧会产生鬼影。
        settings = carb.settings.get_settings()
        settings.set("/omni/replicator/captureOnPlay", False)
        # 官方数据由 Isaac Lab AppLauncher 的默认 ``balanced`` rendering mode
        # 录制。这里逐项复刻 apps/rendering_modes/balanced.kit，避免几何完全一致
        # 但曝光、阴影和去噪风格不同。
        balanced_render_settings = {
            "/rtx/translucency/enabled": False,
            "/rtx/reflections/enabled": False,
            "/rtx/reflections/denoiser/enabled": True,
            "/rtx/directLighting/sampledLighting/enabled": True,
            "/rtx/sceneDb/ambientLightIntensity": 1.0,
            "/rtx/shadows/enabled": True,
            "/rtx/indirectDiffuse/enabled": False,
            "/rtx/indirectDiffuse/denoiser/enabled": True,
            "/rtx/ambientOcclusion/enabled": False,
            "/rtx/ambientOcclusion/denoiserMode": 1,
            "/rtx/raytracing/subpixel/mode": 0,
            "/rtx/raytracing/cached/enabled": True,
            "/rtx-transient/dlssg/enabled": False,
            "/rtx-transient/dldenoiser/enabled": True,
            # Isaac Sim: 0=Performance, 1=Balanced, 2=Quality, 3=Auto。
            "/rtx/post/dlss/execMode": 1,
            "/rtx/pathtracing/maxSamplesPerLaunch": 1_000_000,
            "/rtx/viewTile/limit": 1_000_000,
        }
        for setting_path, setting_value in balanced_render_settings.items():
            settings.set(setting_path, setting_value)
        target = tuple(float(x) for x in object_root[:3])
        camera_target = (target[0], target[1], max(target[2], 0.8))
        cameras = {
            "overview": rep.create.camera(
                position=(target[0] + 3.5, target[1] - 3.5, target[2] + 3.0),
                look_at=camera_target,
            ),
            "front": rep.create.camera(
                position=(target[0] + 2.5, target[1] - 2.5, target[2] + 1.5),
                look_at=camera_target,
            ),
            "head": head_camera,
            "wrist": wrist_camera,
        }
        render_products = {
            name: rep.create.render_product(camera, (ARGS.resolution, ARGS.resolution))
            for name, camera in cameras.items()
        }
        rgb_annotators = {}
        for name, product in render_products.items():
            annotator = rep.AnnotatorRegistry.get_annotator("rgb")
            annotator.attach(product)
            rgb_annotators[name] = annotator

        depth_annotators = {}
        semantic_annotators = {}
        for name in ("head", "wrist"):
            depth_annotator = rep.AnnotatorRegistry.get_annotator("distance_to_camera")
            depth_annotator.attach(render_products[name])
            depth_annotators[name] = depth_annotator
            semantic_annotator = rep.AnnotatorRegistry.get_annotator(
                "semantic_segmentation",
                init_params={"semanticTypes": ["class"], "colorize": False},
            )
            semantic_annotator.attach(render_products[name])
            semantic_annotators[name] = semantic_annotator

        rep.orchestrator.preview()
        timeline = omni.timeline.get_timeline_interface()
        timeline.pause()
        # timeline 保持暂停，只更新 RTX/Replicator；否则为清理 TAA 历史而做的
        # warmup 会推进物理，使刚写入的官方状态在截图前发生漂移。
        for _ in range(ARGS.warmup_updates):
            rep.orchestrator.step(
                rt_subframes=1, delta_time=0.0, pause_timeline=True
            )
        rep.orchestrator.step(
            rt_subframes=ARGS.rt_subframes, delta_time=0.0, pause_timeline=True
        )

        image_shapes = {}
        for name, annotator in rgb_annotators.items():
            image = np.asarray(annotator.get_data())
            if image.ndim != 3 or image.shape[-1] not in (3, 4):
                raise RuntimeError(f"{name} RGB 输出异常：{image.shape}")
            image = image[..., :3]
            if image.dtype != np.uint8:
                image = np.clip(image, 0, 255).astype(np.uint8)
            Image.fromarray(image, "RGB").save(episode_dir / f"{name}.png")
            image_shapes[name] = list(image.shape)

        depth_shapes = {}
        for name, annotator in depth_annotators.items():
            depth = np.asarray(annotator.get_data()).squeeze()
            if depth.shape != (ARGS.resolution, ARGS.resolution):
                raise RuntimeError(f"{name} depth 输出异常：{depth.shape}")
            depth = depth.astype(np.float32)
            np.save(episode_dir / f"{name}_distance_m.npy", depth)
            finite_depth = np.nan_to_num(
                depth, nan=0.0, posinf=0.0, neginf=0.0
            )
            depth_mm = np.clip(np.rint(finite_depth * 1000.0), 0, 65535).astype(
                np.uint16
            )
            Image.fromarray(depth_mm, mode="I;16").save(
                episode_dir / f"{name}_distance_mm.png"
            )
            depth_preview = np.clip(finite_depth, 0.0, 5.0) * (255.0 / 5.0)
            Image.fromarray(depth_preview.astype(np.uint8), mode="L").save(
                episode_dir / f"{name}_depth.png"
            )
            depth_shapes[name] = list(depth.shape)

        semantic_info = {}
        for name, annotator in semantic_annotators.items():
            payload = annotator.get_data()
            if isinstance(payload, dict):
                semantic_ids = np.asarray(payload.get("data")).squeeze()
                info = payload.get("info", {})
            else:
                semantic_ids = np.asarray(payload).squeeze()
                info = {}
            if semantic_ids.shape != (ARGS.resolution, ARGS.resolution):
                raise RuntimeError(
                    f"{name} semantic 输出异常：{semantic_ids.shape}"
                )
            id_to_labels = info.get("idToLabels", {})
            class_image = np.zeros((*semantic_ids.shape, 3), dtype=np.uint8)
            normalized_labels = {}
            for semantic_id, labels in id_to_labels.items():
                if isinstance(labels, str):
                    try:
                        labels = json.loads(labels)
                    except json.JSONDecodeError:
                        labels = {"class": labels}
                class_name = str(labels.get("class", "")) if isinstance(labels, dict) else str(labels)
                normalized_labels[str(semantic_id)] = class_name
                try:
                    numeric_id = int(semantic_id)
                except (TypeError, ValueError):
                    continue
                if class_name == "object":
                    class_image[semantic_ids == numeric_id] = (0, 255, 0)
                elif class_name == "robot":
                    class_image[semantic_ids == numeric_id] = (0, 0, 255)
            Image.fromarray(class_image, "RGB").save(
                episode_dir / f"{name}_segment.png"
            )
            semantic_info[name] = {
                "id_to_class": normalized_labels,
                "object_pixels": int(np.count_nonzero(class_image[..., 1])),
                "robot_pixels": int(np.count_nonzero(class_image[..., 2])),
            }

        state_after_render = collect_state_diagnostics()

        manifest = {
            "status": "passed",
            "episode_index": episode_index,
            "source_relative_path": episode["source_taxonomy"]["source_relative_path"],
            "scene": episode["scene"],
            "assets": assets,
            "object_scene_config": object_scene_config,
            "reference": {
                "episode_dir": (
                    str(ARGS.reference_episode_dir.expanduser().resolve())
                    if ARGS.reference_episode_dir is not None
                    else None
                ),
                "frame_index": frame_index,
                "trajectory_time": (
                    float(np.asarray(reference_state["time"])[frame_index].squeeze())
                    if reference_state is not None
                    else None
                ),
            },
            "restored_state": {
                "room": room_state,
                "robot_root": robot_root[:7],
                "robot_joint_pos": robot_joint_pos,
                "object_root": object_root[:7],
                "object_joint_pos": object_state["joint_pos"][0],
                "robot_articulation": robot_restore,
                "object_articulation": object_restore,
            },
            "images": image_shapes,
            "depth": depth_shapes,
            "semantic": semantic_info,
            "state_diagnostics": {
                "before_render": state_before_render,
                "after_render": state_after_render,
            },
        }
        write_json(episode_dir / "scene_manifest.json", manifest)
        write_json(
            worker_status_path,
            {"status": "passed", "episode_index": episode_index},
        )
        rep.orchestrator.wait_until_complete()
        print(f"[WORKER DONE] episode={episode_index} output={episode_dir}", flush=True)
    except BaseException as error:
        import traceback

        traceback.print_exc()
        try:
            write_json(
                worker_status_path,
                {
                    "status": "failed",
                    "episode_index": ARGS.worker_episode,
                    "error_type": type(error).__name__,
                    "error": str(error),
                },
            )
        except Exception:
            pass
        exit_status = 1
    finally:
        # Isaac Sim 4.5 在无显示服务器上偶尔会卡在插件析构阶段。每个 episode
        # 本来就是独立 worker，且 Replicator 已 wait_until_complete，因此直接
        # 结束 worker 可由操作系统可靠释放 GPU/文件资源，并让批处理继续下一个样本。
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(exit_status)
    return exit_status


if __name__ == "__main__":
    if ARGS.worker_episode is None:
        raise SystemExit(batch_main())
    raise SystemExit(worker_main())
