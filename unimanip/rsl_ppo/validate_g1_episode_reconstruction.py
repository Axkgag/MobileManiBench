#!/usr/bin/env python3
"""校验 MobileManiBench G1 episode 在 Isaac Sim 中的场景重建精度。

脚本先调用 ``visualize_g1_dataset_episodes.py``，按官方 ``state_infos.pkl`` 与
视频帧索引恢复场景，然后比较状态回读、相机位姿、RGB、Depth 和语义分割。
输出的报告把状态/几何一致性与 RGB 渲染一致性分开，便于定位误差来源。
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np


CAMERA_FILE_NAMES = {
    "head": {
        "rgb": "rgb_image_head.mp4",
        "depth": "depth_image_head.mp4",
        "segment": "segment_image_head.mp4",
    },
    "wrist": {
        "rgb": "rgb_image_arm.mp4",
        "depth": "depth_image_arm.mp4",
        "segment": "segment_image_arm.mp4",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata_dir", type=Path, required=True)
    parser.add_argument("--assets_root", type=Path, required=True)
    parser.add_argument("--reference_episode_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--episode_index", type=int, required=True)
    parser.add_argument("--frame_index", type=int, default=0)
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--resolution", type=int, default=520)
    parser.add_argument("--rt_subframes", type=int, default=8)
    parser.add_argument("--warmup_updates", type=int, default=8)
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--skip_render",
        action="store_true",
        help="复用 output_dir 中已有仿真结果，只重新计算校验指标。",
    )
    return parser.parse_args()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2)


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def read_video_frame(path: Path, frame_index: int) -> tuple[np.ndarray, int]:
    if not path.is_file():
        raise FileNotFoundError(f"官方参考视频不存在：{path}")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"无法打开视频：{path}")
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_index >= frame_count:
        capture.release()
        raise IndexError(f"{path.name} 只有 {frame_count} 帧，无法读取 {frame_index}")
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame_bgr = capture.read()
    capture.release()
    if not ok:
        raise RuntimeError(f"读取视频帧失败：{path} frame={frame_index}")
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), frame_count


def save_rgb(path: Path, image_rgb: np.ndarray) -> None:
    cv2.imwrite(str(path), cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))


def psnr(reference: np.ndarray, simulated: np.ndarray) -> float:
    mse = float(np.mean((reference.astype(np.float64) - simulated.astype(np.float64)) ** 2))
    if mse <= 1.0e-12:
        return float("inf")
    return float(20.0 * math.log10(255.0 / math.sqrt(mse)))


def ssim(reference: np.ndarray, simulated: np.ndarray) -> float:
    """使用 OpenCV 实现标准高斯窗口 SSIM，避免额外依赖 scikit-image。"""
    left = reference.astype(np.float64)
    right = simulated.astype(np.float64)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    scores = []
    for channel in range(left.shape[2]):
        x = left[..., channel]
        y = right[..., channel]
        mu_x = cv2.GaussianBlur(x, (11, 11), 1.5)
        mu_y = cv2.GaussianBlur(y, (11, 11), 1.5)
        mu_x_sq = mu_x * mu_x
        mu_y_sq = mu_y * mu_y
        mu_xy = mu_x * mu_y
        sigma_x_sq = cv2.GaussianBlur(x * x, (11, 11), 1.5) - mu_x_sq
        sigma_y_sq = cv2.GaussianBlur(y * y, (11, 11), 1.5) - mu_y_sq
        sigma_xy = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mu_xy
        numerator = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
        denominator = (mu_x_sq + mu_y_sq + c1) * (
            sigma_x_sq + sigma_y_sq + c2
        )
        scores.append(float(np.mean(numerator / np.maximum(denominator, 1.0e-12))))
    return float(np.mean(scores))


def color_masks(segment_rgb: np.ndarray) -> dict[str, np.ndarray]:
    """对 H.264 压缩后的官方蓝/绿语义视频使用颜色优势而非精确 255。"""
    red = segment_rgb[..., 0].astype(np.int16)
    green = segment_rgb[..., 1].astype(np.int16)
    blue = segment_rgb[..., 2].astype(np.int16)
    return {
        "object": (green > 80) & (green > red + 30) & (green > blue + 30),
        "robot": (blue > 80) & (blue > red + 30) & (blue > green + 30),
    }


def mask_metrics(reference: np.ndarray, simulated: np.ndarray) -> dict[str, Any]:
    intersection = int(np.count_nonzero(reference & simulated))
    union = int(np.count_nonzero(reference | simulated))
    iou = 1.0 if union == 0 else intersection / union

    def center(mask: np.ndarray) -> list[float] | None:
        rows, cols = np.nonzero(mask)
        if len(rows) == 0:
            return None
        return [float(cols.mean()), float(rows.mean())]

    reference_center = center(reference)
    simulated_center = center(simulated)
    center_error = None
    if reference_center is not None and simulated_center is not None:
        center_error = float(
            np.linalg.norm(np.asarray(reference_center) - np.asarray(simulated_center))
        )
    return {
        "iou": float(iou),
        "intersection_pixels": intersection,
        "union_pixels": union,
        "reference_pixels": int(np.count_nonzero(reference)),
        "simulated_pixels": int(np.count_nonzero(simulated)),
        "reference_center_xy": reference_center,
        "simulated_center_xy": simulated_center,
        "center_error_px": center_error,
    }


def make_comparison_grid(
    reference: np.ndarray, simulated: np.ndarray, overlay: np.ndarray, difference: np.ndarray
) -> np.ndarray:
    panels = []
    for title, image in (
        ("REFERENCE", reference),
        ("SIMULATED", simulated),
        ("OVERLAY", overlay),
        ("ABS DIFF x3", difference),
    ):
        panel = image.copy()
        cv2.putText(
            panel,
            title,
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 40, 40),
            2,
            cv2.LINE_AA,
        )
        panels.append(panel)
    return np.concatenate(panels, axis=1)


def state_passed(diagnostics: dict[str, Any]) -> tuple[bool, dict[str, bool]]:
    checks = {
        "robot_root_position": diagnostics["robot_root"]["position_error_m"] <= 1.0e-3,
        "robot_root_rotation": diagnostics["robot_root"]["rotation_error_deg"] <= 0.05,
        "object_root_position": diagnostics["object_root"]["position_error_m"] <= 1.0e-3,
        "object_root_rotation": diagnostics["object_root"]["rotation_error_deg"] <= 0.05,
        "robot_joint": diagnostics["robot_joint"]["max_abs_error_rad"] <= 1.0e-4,
        "object_joint": diagnostics["object_joint"]["max_abs_error_rad"] <= 1.0e-4,
        "robot_base_position": diagnostics["robot_base"]["position_error_m"] <= 2.0e-3,
        "robot_base_rotation": diagnostics["robot_base"]["rotation_error_deg"] <= 0.1,
        "head_camera_position": diagnostics["head_camera"]["position_error_m"] <= 2.0e-3,
        "head_camera_rotation": diagnostics["head_camera"]["rotation_error_deg"] <= 0.1,
        "wrist_camera_position": diagnostics["wrist_camera"]["position_error_m"] <= 2.0e-3,
        "wrist_camera_rotation": diagnostics["wrist_camera"]["rotation_error_deg"] <= 0.1,
    }
    return all(checks.values()), checks


def main() -> int:
    args = parse_args()
    metadata_dir = args.metadata_dir.expanduser().resolve()
    assets_root = args.assets_root.expanduser().resolve()
    reference_dir = args.reference_episode_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    episode_dir = output_dir / f"episode_{args.episode_index:06d}"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_render:
        visualizer = Path(__file__).resolve().with_name(
            "visualize_g1_dataset_episodes.py"
        )
        command = [
            sys.executable,
            str(visualizer),
            "--metadata_dir",
            str(metadata_dir),
            "--assets_root",
            str(assets_root),
            "--output_dir",
            str(output_dir),
            "--episode_index",
            str(args.episode_index),
            "--reference_episode_dir",
            str(reference_dir),
            "--frame_index",
            str(args.frame_index),
            "--gpu_id",
            str(args.gpu_id),
            "--resolution",
            str(args.resolution),
            "--rt_subframes",
            str(args.rt_subframes),
            "--warmup_updates",
            str(args.warmup_updates),
            "--headless" if args.headless else "--no-headless",
        ]
        print("[VALIDATE] rendering reconstructed episode", flush=True)
        result = subprocess.run(command, check=False)
        if result.returncode != 0:
            print(f"[VALIDATE] renderer failed: returncode={result.returncode}")
            return result.returncode

    manifest_path = episode_dir / "scene_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"缺少仿真 manifest：{manifest_path}")
    manifest = read_json(manifest_path)
    diagnostics = manifest["state_diagnostics"]["after_render"]
    passed_state, state_checks = state_passed(diagnostics)

    report: dict[str, Any] = {
        "episode_index": args.episode_index,
        "frame_index": args.frame_index,
        "reference_episode_dir": str(reference_dir),
        "object_scale": manifest["object_scene_config"]["scale"],
        "state": {
            "passed": passed_state,
            "checks": state_checks,
            "diagnostics": diagnostics,
        },
        "cameras": {},
    }

    frame_counts = {}
    for camera_name, file_names in CAMERA_FILE_NAMES.items():
        reference_rgb, rgb_count = read_video_frame(
            reference_dir / file_names["rgb"], args.frame_index
        )
        reference_depth_rgb, depth_count = read_video_frame(
            reference_dir / file_names["depth"], args.frame_index
        )
        reference_segment, segment_count = read_video_frame(
            reference_dir / file_names["segment"], args.frame_index
        )
        frame_counts[camera_name] = {
            "rgb": rgb_count,
            "depth": depth_count,
            "segment": segment_count,
        }

        simulated_rgb_bgr = cv2.imread(str(episode_dir / f"{camera_name}.png"))
        simulated_segment_bgr = cv2.imread(
            str(episode_dir / f"{camera_name}_segment.png")
        )
        if simulated_rgb_bgr is None or simulated_segment_bgr is None:
            raise RuntimeError(f"缺少 {camera_name} 仿真 RGB/segment 输出")
        simulated_rgb = cv2.cvtColor(simulated_rgb_bgr, cv2.COLOR_BGR2RGB)
        simulated_segment = cv2.cvtColor(
            simulated_segment_bgr, cv2.COLOR_BGR2RGB
        )
        simulated_depth = np.load(episode_dir / f"{camera_name}_distance_m.npy")

        if simulated_rgb.shape != reference_rgb.shape:
            raise RuntimeError(
                f"{camera_name} 分辨率不一致：official={reference_rgb.shape}, "
                f"sim={simulated_rgb.shape}"
            )

        reference_masks = color_masks(reference_segment)
        simulated_masks = color_masks(simulated_segment)
        segmentation = {
            class_name: mask_metrics(
                reference_masks[class_name], simulated_masks[class_name]
            )
            for class_name in ("object", "robot")
        }

        reference_depth_gray = cv2.cvtColor(
            reference_depth_rgb, cv2.COLOR_RGB2GRAY
        ).astype(np.float32)
        reference_depth = reference_depth_gray * (5.0 / 255.0)
        valid = (
            (reference_depth > 0.0)
            & (reference_depth < 4.98)
            & np.isfinite(simulated_depth)
            & (simulated_depth > 0.0)
        )
        if np.any(valid):
            depth_error = np.abs(simulated_depth[valid] - reference_depth[valid])
            depth_metrics = {
                "valid_pixels": int(np.count_nonzero(valid)),
                "mae_m": float(np.mean(depth_error)),
                "rmse_m": float(np.sqrt(np.mean(depth_error**2))),
                "p95_abs_error_m": float(np.percentile(depth_error, 95)),
            }
        else:
            depth_metrics = {
                "valid_pixels": 0,
                "mae_m": None,
                "rmse_m": None,
                "p95_abs_error_m": None,
            }

        overlay = cv2.addWeighted(reference_rgb, 0.5, simulated_rgb, 0.5, 0.0)
        difference = np.clip(
            np.abs(reference_rgb.astype(np.int16) - simulated_rgb.astype(np.int16))
            * 3,
            0,
            255,
        ).astype(np.uint8)
        save_rgb(episode_dir / f"{camera_name}_reference.png", reference_rgb)
        save_rgb(episode_dir / f"{camera_name}_overlay.png", overlay)
        save_rgb(episode_dir / f"{camera_name}_diff_x3.png", difference)
        save_rgb(
            episode_dir / f"{camera_name}_comparison.png",
            make_comparison_grid(reference_rgb, simulated_rgb, overlay, difference),
        )

        segmentation_passed = (
            segmentation["object"]["iou"] >= 0.98
            and segmentation["robot"]["iou"] >= 0.98
        )
        depth_passed = (
            depth_metrics["mae_m"] is not None and depth_metrics["mae_m"] <= 0.02
        )
        rgb_metrics = {
            "psnr_db": psnr(reference_rgb, simulated_rgb),
            "ssim": ssim(reference_rgb, simulated_rgb),
        }
        rgb_passed = rgb_metrics["ssim"] >= 0.90
        report["cameras"][camera_name] = {
            "frame_counts": frame_counts[camera_name],
            "rgb": {"passed": rgb_passed, **rgb_metrics},
            "depth": {"passed": depth_passed, **depth_metrics},
            "segmentation": {"passed": segmentation_passed, **segmentation},
            "geometry_passed": segmentation_passed and depth_passed,
            "visual_passed": rgb_passed,
        }

    report["frame_alignment_passed"] = all(
        len(set(counts.values())) == 1 for counts in frame_counts.values()
    )
    report["geometry_passed"] = passed_state and all(
        camera["geometry_passed"] for camera in report["cameras"].values()
    )
    report["visual_passed"] = all(
        camera["visual_passed"] for camera in report["cameras"].values()
    )
    report["passed"] = (
        report["frame_alignment_passed"]
        and report["geometry_passed"]
        and report["visual_passed"]
    )
    report_path = episode_dir / "validation_report.json"
    write_json(report_path, report)
    print(
        "[VALIDATE DONE] "
        f"state={passed_state} geometry={report['geometry_passed']} "
        f"visual={report['visual_passed']} passed={report['passed']} "
        f"report={report_path}",
        flush=True,
    )
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
