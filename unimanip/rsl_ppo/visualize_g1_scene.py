#!/usr/bin/env python3
"""使用 Isaac Sim Python API 加载房间和 G1，并输出外部视角或本体 RGB-D 图像。

本脚本主要负责“构建 USD 场景并渲染单帧”，不会运行 PPO policy，也不会让机器人执行动作。
如果启用 ``--robot_cameras``，还会在 G1 的头部和右臂末端挂载两台相机。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    # 所有路径参数都可以使用绝对路径；room_usd/robot_usd 也支持相对于 assets_root 的路径。
    parser.add_argument("--assets_root", type=Path, required=True)
    parser.add_argument("--room_usd", type=Path, required=True)
    # 房间资源通常自带自己的局部坐标。以下参数负责把房间放到当前 World 坐标系中。
    parser.add_argument("--room_translation", type=float, nargs=3, default=(0.0, 0.0, 0.0))
    parser.add_argument("--room_yaw", type=float, default=0.0)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument(
        "--robot_usd",
        type=Path,
        default=Path("g1_robot_rotate/g1_robot.usd"),
        help="绝对路径，或相对于 assets_root 的路径。",
    )
    parser.add_argument("--robot_yaw", type=float, default=180.0, help="G1 根节点在世界坐标中的偏航角。")
    # resolution 同时控制外部相机和本体相机的输出大小；本项目相机配置常用 520。
    parser.add_argument("--resolution", type=int, default=900)
    # RTX/Replicator 渲染时使用的子帧数。数值越大通常越稳定，但渲染更慢。
    parser.add_argument("--rt_subframes", type=int, default=8)
    # 场景加载后先更新若干次，让 USD、材质、TLAS 和渲染图准备完成。
    parser.add_argument("--warmup_updates", type=int, default=3)
    parser.add_argument(
        "--robot_cameras",
        action="store_true",
        help="采集 G1 头部和右臂末端相机的 RGB-D 图像。",
    )
    # depth_max 只用于生成便于人眼查看的 PNG；原始 .npy 深度不会被截断。
    parser.add_argument(
        "--depth_max",
        type=float,
        default=5.0,
        help="用于生成 PNG 深度预览的最大距离，单位为米。",
    )
    parser.add_argument("--headless", action="store_true")
    return parser.parse_args()


args = parse_args()

# SimulationApp 必须在导入 omni.usd、omni.replicator 等 Kit 扩展前启动。
from isaacsim import SimulationApp

simulation_app = SimulationApp(
    launch_config={
        "renderer": "RaytracedLighting",
        "headless": args.headless,
        # Isaac Sim 在退出阶段偶尔会触发插件释放问题；快速关闭可避免该问题。
        "fast_shutdown": True,
        # 只使用一张 GPU，避免多 GPU 初始化和显存占用带来的额外复杂度。
        "multi_gpu": False,
        "active_gpu": 0,
        "physics_gpu": 0,
        "width": args.resolution,
        "height": args.resolution,
    }
)


def resolve_asset(path: Path, assets_root: Path) -> Path:
    """解析资源路径，并在启动渲染前确认 USD 文件确实存在。"""
    resolved = path if path.is_absolute() else assets_root / path
    resolved = resolved.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"USD 资源不存在：{resolved}")
    return resolved


def save_rgb(path: Path, value) -> None:
    """把 Replicator 返回的 RGB/RGBA 数组保存为普通 PNG。"""
    import numpy as np
    from PIL import Image

    image = np.asarray(value)
    if image.ndim != 3 or image.shape[-1] not in (3, 4):
        raise RuntimeError(f"RGB 输出数组形状异常：{image.shape}")
    if image.shape[-1] == 4:
        image = image[..., :3]
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    Image.fromarray(image, "RGB").save(path)


def save_depth(path: Path, value, depth_max: float) -> dict:
    """保存米制深度，并额外生成一个便于查看的灰度预览。

    ``distance_to_camera`` 返回的是浮点深度，不能直接当作普通 RGB 图片保存。
    因此这里同时保存：
      - ``.npy``：原始 float32 深度，单位米；
      - ``.png``：按 depth_max 归一化后的可视化结果。
    """
    import numpy as np
    from PIL import Image

    depth = np.asarray(value, dtype=np.float32).squeeze()
    if depth.ndim != 2:
        raise RuntimeError(f"深度输出数组形状异常：{depth.shape}")
    # 机器学习或后处理应读取这个原始文件，而不是读取 PNG。
    np.save(path.with_suffix(".npy"), depth)

    valid = np.isfinite(depth) & (depth > 0.0)
    preview = np.zeros(depth.shape, dtype=np.uint8)
    if valid.any():
        # 近处显示为亮色，远处显示为暗色；超过 depth_max 的值在预览中被截断。
        clipped = np.clip(depth[valid], 0.0, depth_max)
        preview[valid] = np.round(255.0 * (1.0 - clipped / depth_max)).astype(np.uint8)
        stats = {
            "valid_pixels": int(valid.sum()),
            "min_metres": float(depth[valid].min()),
            "max_metres": float(depth[valid].max()),
        }
    else:
        stats = {"valid_pixels": 0, "min_metres": 0.0, "max_metres": 0.0}
    Image.fromarray(preview, "L").save(path.with_suffix(".png"))
    return stats


def multiply_quaternions(left, right):
    """计算两个四元数的乘积，输入和输出顺序均为 ``(w, x, y, z)``。"""
    lw, lx, ly, lz = left
    rw, rx, ry, rz = right
    return (
        lw * rw - lx * rx - ly * ry - lz * rz,
        lw * rx + lx * rw + ly * rz - lz * ry,
        lw * ry - lx * rz + ly * rw + lz * rx,
        lw * rz + lx * ry - ly * rx + lz * rw,
    )


def add_onboard_camera(stage, prim_path: str, translation, world_quaternion):
    """在 G1 的某个 link 下创建一台随 link 运动的 USD 相机。

    prim_path 的父节点必须已经存在，例如：
    ``/World/G1/head_link2/Camera_Head``。
    因为 Camera 是 link 的子 Prim，所以父 link 运动时 Camera 会自动跟随。
    """
    from pxr import Gf, UsdGeom

    # 先检查挂载点，避免拼写错误导致相机被创建在错误的层级。
    parent_path = prim_path.rsplit("/", 1)[0]
    if not stage.GetPrimAtPath(parent_path).IsValid():
        raise RuntimeError(f"G1 相机的父节点不存在：{parent_path}")

    # Define 会在指定路径创建 USD Camera Prim；下面的属性对应 Isaac Lab 中
    # g1_robot_env.py 的 PinholeCameraCfg。
    camera = UsdGeom.Camera.Define(stage, prim_path)
    camera.GetFocalLengthAttr().Set(18.0)
    camera.GetFocusDistanceAttr().Set(1.0)
    camera.GetHorizontalApertureAttr().Set(36.0)
    camera.GetVerticalApertureAttr().Set(36.0)
    camera.GetClippingRangeAttr().Set(Gf.Vec2f(0.01, 1000.0))

    # Isaac Lab 的挂载姿态使用 World convention（+X 前方、+Z 向上），
    # 而 USD Camera 使用 OpenGL convention（-Z 前方、+Y 向上），所以需要转换。
    world_to_opengl = (0.5, 0.5, -0.5, -0.5)
    orientation = multiply_quaternions(world_quaternion, world_to_opengl)
    xform = UsdGeom.Xformable(camera.GetPrim())
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(Gf.Vec3d(*translation))
    xform.AddOrientOp(UsdGeom.XformOp.PrecisionFloat).Set(
        Gf.Quatf(orientation[0], Gf.Vec3f(*orientation[1:]))
    )
    return prim_path


def add_reference(stage, prim_path: str, usd_path: Path, translation=(0.0, 0.0, 0.0), yaw=0.0):
    """把外部 USD 资源以 Reference 方式加入 Stage，并设置其 World 位姿。"""
    from pxr import Gf, UsdGeom

    # Reference 类似“把另一个 USD 文件挂载到这里”，不会在 Python 中展开模型内容。
    prim = stage.DefinePrim(prim_path, "Xform")
    prim.GetReferences().AddReference(str(usd_path))
    xform = UsdGeom.Xformable(prim)
    # 外部资源（例如 G1）可能已经在默认 Prim 中写入了平移、旋转或缩放。
    # 在当前组合 Prim 上先清理变换顺序，再应用本次可视化要求的位姿。
    # 清理资源自带的变换顺序，避免原始变换和当前场景位姿叠加产生意外结果。
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(Gf.Vec3d(*translation))
    xform.AddRotateXYZOp().Set(Gf.Vec3f(0.0, 0.0, yaw))
    return prim


def main() -> None:
    print("[INFO] Importing carb.settings", flush=True)
    import carb.settings
    print("[INFO] Importing omni.replicator.core", flush=True)
    import omni.replicator.core as rep
    print("[INFO] Importing omni.usd", flush=True)
    import omni.usd
    print("[INFO] Importing pxr.Sdf", flush=True)
    from pxr import Sdf

    assets_root = args.assets_root.expanduser().resolve()
    if not assets_root.is_dir():
        raise FileNotFoundError(f"资源根目录不存在：{assets_root}")
    room_usd = resolve_asset(args.room_usd, assets_root)
    robot_usd = resolve_asset(args.robot_usd, assets_root)
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # 新建一个空的 USD Stage；后续所有房间、机器人、灯光和相机都会挂在这里。
    print("[INFO] Creating USD stage and references", flush=True)
    omni.usd.get_context().new_stage()
    stage = omni.usd.get_context().get_stage()
    stage.DefinePrim("/World", "Xform")
    print(f"[INFO] Referencing room USD: {room_usd}", flush=True)
    add_reference(
        stage,
        "/World/Room",
        room_usd,
        translation=tuple(args.room_translation),
        yaw=args.room_yaw,
    )
    print(f"[INFO] Referencing G1 USD: {robot_usd}", flush=True)
    add_reference(stage, "/World/G1", robot_usd, translation=(0.0, 0.0, 0.0), yaw=args.robot_yaw)
    print("[INFO] USD references created", flush=True)

    # 添加全局穹顶光，避免没有灯光时 RGB 结果过暗。
    dome_light = stage.DefinePrim("/World/DomeLight", "DomeLight")
    dome_light.CreateAttribute("inputs:intensity", Sdf.ValueTypeNames.Float).Set(1600.0)
    dome_light.CreateAttribute("inputs:color", Sdf.ValueTypeNames.Color3f).Set((0.85, 0.88, 1.0))

    # IROS 房间较小，远距离相机可能落到墙外；GenieSim 家庭场景较大，
    # 因此使用更高、更远的俯视相机。
    overview_position = (3.2, -3.2, 3.0) if "/iros/" in room_usd.as_posix() else (5.0, -5.0, 4.0)
    # 这些是固定在 World 坐标系中的外部观察相机，不会跟随 G1 的 link 运动。
    camera_configs = {
        "overview": {"position": overview_position, "look_at": (0.0, 0.0, 1.0)},
        "front": {"position": (3.2, -3.2, 2.2), "look_at": (0.0, 0.0, 1.1)},
        "g1_closeup": {"position": (2.2, -2.2, 1.8), "look_at": (0.0, 0.0, 1.15)},
    }
    print("[INFO] Creating Replicator cameras", flush=True)
    # cameras 的 value 可以是 Replicator 相机对象，也可以是 USD Camera Prim 路径。
    cameras = {
        name: rep.create.camera(**config) for name, config in camera_configs.items()
    }
    # 本体相机默认不创建，只有命令行传入 --robot_cameras 时才启用。
    onboard_camera_configs = {}
    if args.robot_cameras:
        # 这两个安装位姿与项目 Isaac Lab 配置中的 camera_head_cfg/camera_arm_cfg 对齐。
        onboard_camera_configs = {
            "head": {
                "prim_path": "/World/G1/head_link2/Camera_Head",
                "translation": (0.1, 0.0, 0.0),
                "world_quaternion": (0.7071, 0.7071, 0.0, 0.0),
            },
            "arm": {
                "prim_path": "/World/G1/gripper_r_base_link/Camera_Arm",
                "translation": (0.0, 0.05, 0.05),
                "world_quaternion": (0.7071, 0.0, -0.7071, 0.0),
            },
        }
        print("[INFO] Creating G1 head and right-arm RGB-D cameras", flush=True)
        for name, config in onboard_camera_configs.items():
            cameras[f"{name}_rgb"] = add_onboard_camera(stage, **config)
    # Render Product 把相机连接到渲染管线，并确定每张图的分辨率。
    render_products = {
        name: rep.create.render_product(camera, (args.resolution, args.resolution))
        for name, camera in cameras.items()
    }
    # Annotator 负责从 Render Product 中读取具体数据类型。
    rgb_annotators = {}
    depth_annotators = {}
    for name, render_product in render_products.items():
        annotator = rep.AnnotatorRegistry.get_annotator("rgb")
        annotator.attach(render_product)
        rgb_annotators[name] = annotator
        # 只有机器人本体相机需要额外读取深度；外部相机这里只保存 RGB。
        if name in ("head_rgb", "arm_rgb"):
            depth_annotator = rep.AnnotatorRegistry.get_annotator("distance_to_camera")
            depth_annotator.attach(render_product)
            depth_annotators[name.removesuffix("_rgb")] = depth_annotator

    # 禁止 Replicator 因播放时间线自动抓帧，改由下面的 step() 明确触发一次采集。
    carb.settings.get_settings().set("/omni/replicator/captureOnPlay", False)
    print("[INFO] Initializing Replicator graph", flush=True)
    rep.orchestrator.preview()
    print(f"[INFO] Running {args.warmup_updates} render warmup updates", flush=True)
    for _ in range(args.warmup_updates):
        simulation_app.update()
    print("[INFO] Capturing RGB views", flush=True)
    # step() 执行一次渲染采集；当前没有设置关节动作，因此这是静态场景单帧。
    rep.orchestrator.step(rt_subframes=args.rt_subframes, delta_time=0.0, pause_timeline=False)

    # 保存所有 RGB 相机输出。外部相机文件名为 overview/front/g1_closeup，
    # 本体相机文件名为 head_rgb/arm_rgb。
    for name, annotator in rgb_annotators.items():
        save_rgb(output_dir / f"{name}.png", annotator.get_data())
    # 保存头部和右臂相机的原始深度、PNG 预览以及统计信息。
    depth_stats = {}
    for name, annotator in depth_annotators.items():
        depth_stats[name] = save_depth(output_dir / f"{name}_depth", annotator.get_data(), args.depth_max)

    # 将本次渲染的资源、位姿、相机和深度范围写入 JSON，方便复现实验。
    metadata = {
        "assets_root": str(assets_root),
        "room_usd": str(room_usd),
        "room_translation": list(args.room_translation),
        "room_yaw": args.room_yaw,
        "robot_usd": str(robot_usd),
        "robot_yaw": args.robot_yaw,
        "renderer": "RaytracedLighting",
        "resolution": [args.resolution, args.resolution],
        "views": camera_configs,
        "robot_cameras": onboard_camera_configs,
        "depth_units": "metres",
        "depth_preview_max_metres": args.depth_max,
        "depth_stats": depth_stats,
    }
    with (output_dir / "visualization.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)

    # 等待 Replicator 所有写盘任务完成，再关闭 Isaac Sim。
    rep.orchestrator.wait_until_complete()
    print(f"[DONE] Rendered {room_usd.name} with G1 into {output_dir}")


if __name__ == "__main__":
    exit_status = 0
    try:
        main()
    except BaseException:
        import traceback

        traceback.print_exc()
        print("[ERROR] G1 scene rendering failed; see traceback above.", flush=True)
        exit_status = 1
    finally:
        # 无论正常结束还是异常，都释放 Kit 进程和 GPU/渲染资源。
        simulation_app.close()
    raise SystemExit(exit_status)
