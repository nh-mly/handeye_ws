"""评估指标：点云重合度、数据集质量表。

这些指标是"完成"的证据，不是算法内部的目标函数。
"""

from __future__ import annotations

import os

import numpy as np
from scipy.spatial import cKDTree

from . import cloud, geometry, schema


def nn_stats(a: np.ndarray, b: np.ndarray, stride: int = 1,
             thresh: tuple[float, ...] = (0.01, 0.02)) -> dict:
    """a 中每个点到 b 的最近邻距离统计（米）。"""
    a = np.asarray(a)[::stride]
    d, _ = cKDTree(np.asarray(b)).query(a, k=1)
    out = {"median_mm": float(np.median(d)) * 1000,
           "p90_mm": float(np.percentile(d, 90)) * 1000,
           "count": int(len(d))}
    for t in thresh:
        out[f"frac_{int(t*1000)}mm"] = float(np.mean(d < t))
    return out


def evaluate(poses: list[np.ndarray], clouds: list[np.ndarray], X: np.ndarray,
             stride: int = 7) -> dict:
    """把每帧按 T_base_ee · X 变换到 base，算与其余帧的重合度。"""
    base = []
    for T, p in zip(poses, clouds):
        M = T @ X
        q = p[::stride]
        base.append(q @ M[:3, :3].T + M[:3, 3])
    rows = []
    for i, q in enumerate(base):
        others = np.vstack([b for j, b in enumerate(base) if j != i])
        d, _ = cKDTree(others).query(q, k=1)
        rows.append({"view": i + 1,
                     "median_mm": float(np.median(d)) * 1000,
                     "p90_mm": float(np.percentile(d, 90)) * 1000,
                     "frac_10mm": float(np.mean(d < 0.01))})
    return {"views": rows,
            "overall_median_mm": float(np.mean([r["median_mm"] for r in rows]))}


def dataset_table(root: str) -> list[dict]:
    """读取采集目录，输出逐帧质量表。"""
    rows = []
    for d in schema.list_captures(root):
        meta = schema.load(d)
        q = meta.get("quality", {})
        rows.append({
            "name": os.path.basename(d),
            "points": int(q.get("points_fused", 0)),
            "coverage_pct": float(q.get("coverage_pct", 0.0)),
            "jitter_mm": float(q.get("jitter_mm_median", float("nan"))),
            "flying_pct": float(q.get("flying_pixel_ratio", float("nan"))) * 100,
            "stable_s": float(meta.get("timing", {}).get("stable_duration_s", 0.0)),
            "sync_ms": abs(float(meta.get("timing", {}).get("stamp_delta_s", 0.0))) * 1000,
            "problems": schema.validate(meta),
        })
    return rows


def transform_difference(reference: np.ndarray, estimate: np.ndarray) -> dict:
    """两个 4x4 位姿的相对差：平移 mm、旋转 deg（reference^{-1} @ estimate）。"""
    delta = geometry.inv_T(np.asarray(reference, dtype=float)) @ np.asarray(estimate, dtype=float)
    return {
        "translation_mm": float(np.linalg.norm(delta[:3, 3]) * 1000.0),
        "rotation_deg": geometry.rotation_angle_deg(delta[:3, :3]),
    }
