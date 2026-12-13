"""场景/工作距离体检：覆盖率、空洞、时间噪声、跳变、飞点。"""

from __future__ import annotations

import time
import warnings

import cv2
import numpy as np
from scipy.spatial import cKDTree

from . import cloud as cl
from .config import SceneConfig, Topics


def scene_metrics(clouds: list[np.ndarray], K: np.ndarray, w: int, h: int,
                  cfg: SceneConfig) -> dict:
    stack = np.full((len(clouds), h, w), np.nan, dtype=np.float32)
    for i, pts in enumerate(clouds):
        u, v, z = cl.project(pts, K, w, h)
        stack[i, v, u] = z
    valid = np.sum(~np.isnan(stack), axis=0)
    roi, med = cl.temporal_roi(stack, cfg.max_range_m, cfg.edge_grad_m)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        jitter = np.nanstd(stack, axis=0)
        mad = np.abs(stack - np.nanmedian(stack, axis=0))
    jump = np.abs(np.diff(stack[:, roi], axis=0)) > 0.010 if roi.any() else np.zeros((1, 1), bool)

    z = np.concatenate([c[:, 2] for c in clouds])
    bands = []
    for lo, hi in [(0.2, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 10.0)]:
        m = roi & np.isfinite(med) & (med >= lo) & (med < hi)
        if m.sum() > 100:
            bands.append({"band": f"{lo:.1f}~{hi:.1f}",
                          "pixels": int(m.sum()),
                          "std_median_mm": float(np.nanmedian(jitter[m])) * 1000,
                          "std_p95_mm": float(np.nanpercentile(jitter[m], 95)) * 1000})

    zmid = stack[-1]
    med3 = cv2.medianBlur(np.nan_to_num(zmid, nan=0.0).astype(np.float32), 3)
    flying = (np.abs(np.nan_to_num(zmid, nan=0.0) - med3) > 0.025) & np.isfinite(zmid)
    return {
        "coverage_pct": float(np.mean(valid > 0) * 100),
        "z_median_m": float(np.median(z)),
        "z_p5_m": float(np.percentile(z, 5)),
        "z_p95_m": float(np.percentile(z, 95)),
        "roi_pixels": int(roi.sum()),
        "roi_median_m": float(np.nanmedian(med[roi])) if roi.any() else float("nan"),
        "mad_median_mm": float(np.nanmedian(mad[:, roi])) * 1000 if roi.any() else float("inf"),
        "mad_p95_mm": float(np.nanpercentile(mad[:, roi], 95)) * 1000 if roi.any() else float("inf"),
        "std_median_mm": float(np.nanmedian(jitter[roi])) * 1000 if roi.any() else float("inf"),
        "jump_rate": float(jump.mean()) if roi.any() else 1.0,
        "flying_ratio": float(flying.mean()),
        "bands": bands,
        "stack": stack,
        "roi": roi,
        "jitter": jitter,
    }


def save_previews(out_dir: str, m: dict, w: int, h: int) -> None:
    import os
    z = np.nan_to_num(m["stack"][-1], nan=0.0)
    valid = z[z > 0]
    lo, hi = (np.percentile(valid, [2, 98]) if valid.size else (0.0, 1.0))
    depth = cv2.applyColorMap((np.clip((z - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8),
                              cv2.COLORMAP_TURBO)
    grid = depth.copy()
    for x in range(0, w, 100):
        cv2.line(grid, (x, 0), (x, h), (255, 255, 255), 1)
        cv2.putText(grid, str(x), (x + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    for y in range(0, h, 100):
        cv2.line(grid, (0, y), (w, y), (255, 255, 255), 1)
        cv2.putText(grid, str(y), (2, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    holes = cv2.applyColorMap((((m["stack"][-1] != m["stack"][-1]) * 255).astype(np.uint8)), cv2.COLORMAP_BONE)
    jit = np.nan_to_num(m["jitter"], nan=0.0)
    jit_vis = cv2.applyColorMap((np.clip(jit / max(jit.max(), 1e-6), 0, 1) * 255).astype(np.uint8),
                                cv2.COLORMAP_HOT)
    for name, img in [("depth.png", depth), ("depth_grid.png", grid),
                      ("holes.png", holes), ("jitter.png", jit_vis)]:
        cv2.imwrite(os.path.join(out_dir, name), img)


def collect_scene(source, cfg: SceneConfig) -> tuple[list[np.ndarray], float]:
    """从 ROS source 收 cfg.frames 帧点云，返回 (clouds, 采集期间法兰最大偏移 mm)。"""
    t0 = time.monotonic()
    while len(source.recent_clouds()) < cfg.frames and time.monotonic() - t0 < 20:
        source.spin(0.1)
    batch = source.recent_clouds()[-cfg.frames:]
    return [s.xyz for s in batch], batch
