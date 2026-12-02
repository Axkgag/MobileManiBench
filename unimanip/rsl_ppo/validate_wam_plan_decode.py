#!/usr/bin/env python3
"""阶段 1：在不启动 WAM/Isaac Sim 的情况下验证 WAM 计划输出解码契约。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


PLAN_TICKS = np.asarray([1, 4, 8, 12, 16, 24], dtype=np.int64)
CONTROL_HZ = 30.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("outputs/wam_g1_closed_loop_validation/stage1_plan_decode"),
    )
    return parser.parse_args()


def q99_normalize(value: np.ndarray, q01: np.ndarray, q99: np.ndarray) -> np.ndarray:
    width = q99 - q01
    safe_width = np.where(width != 0.0, width, 1.0)
    normalized = 2.0 * (value - q01) / safe_width - 1.0
    return np.where(width != 0.0, normalized, 0.0)


def q99_inverse(value: np.ndarray, q01: np.ndarray, q99: np.ndarray) -> np.ndarray:
    restored = (value + 1.0) * 0.5 * (q99 - q01) + q01
    return np.where(q99 != q01, restored, q01)


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.asarray(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def rotation6d_rows_to_matrix(value: np.ndarray) -> np.ndarray:
    rows = np.asarray(value, dtype=np.float64).reshape(*value.shape[:-1], 2, 3)
    first = rows[..., 0, :]
    first /= np.maximum(np.linalg.norm(first, axis=-1, keepdims=True), 1e-8)
    second = rows[..., 1, :] - np.sum(rows[..., 1, :] * first, axis=-1, keepdims=True) * first
    second /= np.maximum(np.linalg.norm(second, axis=-1, keepdims=True), 1e-8)
    third = np.cross(first, second)
    third /= np.maximum(np.linalg.norm(third, axis=-1, keepdims=True), 1e-8)
    second = np.cross(third, first)
    return np.stack([first, second, third], axis=-2)


def create_fixture() -> tuple[dict[str, np.ndarray], dict[str, dict[str, np.ndarray]]]:
    """构造一组数值合理的归一化 WAM 输出；它不是模型真实推理结果。"""
    statistics = {
        "base_xy": {
            "q01": np.asarray([-0.40, -0.30]),
            "q99": np.asarray([0.80, 0.30]),
        },
        "eef_xyz": {
            "q01": np.asarray([0.20, -0.60, 0.40]),
            "q99": np.asarray([1.00, 0.20, 1.40]),
        },
        "hand": {"q01": np.asarray([0.0]), "q99": np.asarray([1.0])},
    }
    base_xy = np.asarray(
        [[0.02, 0.00], [0.06, 0.01], [0.11, 0.02], [0.16, 0.035], [0.21, 0.05], [0.27, 0.07]]
    )
    yaw = np.asarray([0.00, 0.03, 0.06, 0.09, 0.12, 0.15])
    base = np.concatenate([base_xy, np.sin(yaw)[:, None], np.cos(yaw)[:, None]], axis=-1)

    eef_xyz = np.asarray(
        [[0.52, -0.22, 0.92], [0.54, -0.21, 0.94], [0.56, -0.20, 0.97],
         [0.58, -0.19, 1.00], [0.60, -0.18, 1.02], [0.62, -0.17, 1.04]]
    )
    rotations = np.stack([rpy_to_matrix(0.02 * i, -0.01 * i, 0.03 * i) for i in range(6)])
    rotation6d = rotations[:, :2, :].reshape(6, 6)
    hand = np.linspace(1.0, 0.25, 6)[:, None]
    manipulator = np.zeros((6, 21), dtype=np.float64)
    manipulator[:, :3] = eef_xyz
    manipulator[:, 3:9] = rotation6d
    manipulator[:, 9:10] = hand

    base_normalized = base.copy()
    base_normalized[:, :2] = q99_normalize(base[:, :2], **statistics["base_xy"])
    manipulator_normalized = manipulator.copy()
    manipulator_normalized[:, :3] = q99_normalize(manipulator[:, :3], **statistics["eef_xyz"])
    manipulator_normalized[:, 9:10] = q99_normalize(
        manipulator[:, 9:10], **statistics["hand"]
    )
    packed = np.zeros((12, 21), dtype=np.float64)
    packed[:6, :4] = base_normalized
    packed[6:, :] = manipulator_normalized
    return {
        "action_pred": packed,
        "base_plan_pred": base_normalized,
        "manipulator_plan_pred": manipulator_normalized,
    }, statistics


def save_visualization(path: Path, base: np.ndarray, eef: np.ndarray, rotations: np.ndarray) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure = plt.figure(figsize=(12, 5))
    base_axis = figure.add_subplot(121)
    base_axis.plot(base[:, 0], base[:, 1], "o-", label="Base waypoints")
    for index, (x, y, yaw) in enumerate(zip(base[:, 0], base[:, 1], base[:, 4])):
        base_axis.arrow(x, y, 0.05 * np.cos(yaw), 0.05 * np.sin(yaw), width=0.002)
        base_axis.text(x, y, str(index + 1))
    base_axis.set_aspect("equal")
    base_axis.set_xlabel("x [m]")
    base_axis.set_ylabel("y [m]")
    base_axis.grid(True)
    base_axis.legend()

    eef_axis = figure.add_subplot(122, projection="3d")
    colors = ("r", "g", "b")
    for index, (position, rotation) in enumerate(zip(eef[:, :3], rotations)):
        eef_axis.scatter(*position, color="k")
        eef_axis.text(*position, str(index + 1))
        for axis_index, color in enumerate(colors):
            # rotation6D 的编码来源是矩阵前两行，但解码后的标准旋转矩阵
            # 仍应使用“列向量”绘制局部 x/y/z 轴。
            vector = rotation[:, axis_index] * 0.05
            eef_axis.quiver(*position, *vector, color=color)
    eef_axis.set_xlabel("x [m]")
    eef_axis.set_ylabel("y [m]")
    eef_axis.set_zlabel("z [m]")
    eef_axis.set_title("6 EEF pose axes (decoded from row rotation6D)")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    fixture, statistics = create_fixture()
    np.savez_compressed(output_dir / "synthetic_wam_output.npz", **fixture)

    base = fixture["base_plan_pred"].copy()
    manipulator = fixture["manipulator_plan_pred"].copy()
    base[:, :2] = q99_inverse(base[:, :2], **statistics["base_xy"])
    manipulator[:, :3] = q99_inverse(manipulator[:, :3], **statistics["eef_xyz"])
    manipulator[:, 9:10] = q99_inverse(manipulator[:, 9:10], **statistics["hand"])

    yaw_norm = np.linalg.norm(base[:, 2:4], axis=-1)
    valid_yaw = yaw_norm > 1e-8
    base[:, 2:4] /= np.maximum(yaw_norm[:, None], 1e-8)
    yaw = np.arctan2(base[:, 2], base[:, 3])
    base_physical = np.concatenate([base[:, :4], yaw[:, None]], axis=-1)
    rotations = rotation6d_rows_to_matrix(manipulator[:, 3:9])
    identity_error = np.max(
        np.abs(rotations @ np.swapaxes(rotations, -1, -2) - np.eye(3)), axis=(-2, -1)
    )
    determinants = np.linalg.det(rotations)

    manipulator_mask = np.zeros(21, dtype=bool)
    manipulator_mask[:10] = True
    hand_mask = np.zeros(21, dtype=bool)
    hand_mask[9] = True
    finite = bool(
        np.isfinite(base_physical).all()
        and np.isfinite(manipulator).all()
        and np.isfinite(rotations).all()
    )
    physical_range_ok = bool(
        np.max(np.linalg.norm(base_physical[:, :2], axis=-1)) <= 2.0
        and np.max(np.abs(manipulator[:, :3])) <= 3.0
        and np.all((manipulator[:, 9] >= 0.0) & (manipulator[:, 9] <= 1.0))
    )
    checks = {
        "finite": finite,
        "yaw_unit_circle_max_error": float(np.max(np.abs(yaw_norm - 1.0))),
        "yaw_valid": bool(valid_yaw.all()),
        "rotation_orthogonality_max_error": float(np.max(identity_error)),
        "rotation_det_min": float(np.min(determinants)),
        "rotation_det_max": float(np.max(determinants)),
        "physical_range_ok": physical_range_ok,
        "g1_hand_mask_enabled_indices": np.flatnonzero(hand_mask).tolist(),
        "g1_manipulator_mask_enabled_indices": np.flatnonzero(manipulator_mask).tolist(),
        "hand_dimension_count": int(hand_mask.sum()),
    }
    passed = bool(
        finite
        and checks["yaw_valid"]
        and checks["yaw_unit_circle_max_error"] < 1e-6
        and checks["rotation_orthogonality_max_error"] < 1e-6
        and abs(checks["rotation_det_min"] - 1.0) < 1e-6
        and abs(checks["rotation_det_max"] - 1.0) < 1e-6
        and physical_range_ok
        and checks["g1_hand_mask_enabled_indices"] == [9]
    )
    report = {
        "status": "passed" if passed else "failed",
        "fixture_kind": "synthetic_contract_fixture_no_wam_checkpoint",
        "plan_ticks": PLAN_TICKS.tolist(),
        "plan_time_seconds": (PLAN_TICKS / CONTROL_HZ).tolist(),
        "statistics": {
            key: {name: value.tolist() for name, value in item.items()}
            for key, item in statistics.items()
        },
        "base_physical_columns": ["x_m", "y_m", "sin_yaw", "cos_yaw", "yaw_rad"],
        "base_plan_physical": base_physical.tolist(),
        "eef_xyz_m": manipulator[:, :3].tolist(),
        "hand_physical": manipulator[:, 9:10].tolist(),
        "checks": checks,
    }
    (output_dir / "stage1_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    save_visualization(output_dir / "decoded_plan_axes.png", base_physical, manipulator, rotations)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
