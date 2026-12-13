"""采集会话：与设备无关的配对采集流程。

设备通过 CaptureSource 注入（ROS 实现见 ros_capture.py，测试用 fake）。
流程与验收规则固定在这里，换相机/换机械臂只需要换 source。
"""

from __future__ import annotations

import os
import warnings
import time
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from . import cloud as cl
from . import geometry, schema
from .config import CaptureConfig


# ---------------------------------------------------------------- 数据对象
@dataclass
class CameraInfo:
    width: int
    height: int
    K: np.ndarray
    D: np.ndarray
    frame_id: str
    distortion_model: str = "plumb_bob"
    topic: str = ""


@dataclass
class CloudSample:
    mono: float
    wall: float
    stamp: float
    xyz: np.ndarray
    frame_id: str
    width: int
    height: int


@dataclass
class PoseSample:
    mono: float
    wall: float
    stamp: float
    p: np.ndarray
    q: np.ndarray

    def matrix(self) -> np.ndarray:
        return geometry.make_T(geometry.R_from_quat_xyzw(self.q), self.p)


class CaptureSource(Protocol):
    def spin(self, timeout: float = 0.05) -> None: ...
    def ready(self) -> bool: ...
    def camera_info(self) -> CameraInfo | None: ...
    def recent_clouds(self) -> list[CloudSample]: ...
    def joints_stable(self, window_s: float, max_delta_rad: float) -> bool: ...
    def pose(self, stamp: float, mono: float) -> tuple[PoseSample, str]: ...
    def pose_count(self) -> int: ...


# ---------------------------------------------------------------- 质量指标
def quality(clouds: list[np.ndarray], K: np.ndarray, w: int, h: int,
            max_range: float, grad: float) -> dict:
    stack = np.full((len(clouds), h, w), np.nan, dtype=np.float32)
    for i, pts in enumerate(clouds):
        u, v, z = cl.project(pts, K, w, h)
        stack[i, v, u] = z
    roi, _ = cl.temporal_roi(stack, max_range, grad)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        jitter = np.nanstd(stack, axis=0)
    zmid = stack[-1]
    med3 = cv2.medianBlur(np.nan_to_num(zmid, nan=0.0).astype(np.float32), 3)
    flying = (np.abs(np.nan_to_num(zmid, nan=0.0) - med3) > 0.025) & np.isfinite(zmid)
    return {
        "stack": stack,
        "roi": roi,
        "jitter_median_mm": float(np.nanmedian(jitter[roi])) * 1000 if roi.any() else float("inf"),
        "jitter_p95_mm": float(np.nanpercentile(jitter[roi], 95)) * 1000 if roi.any() else float("inf"),
        "valid_ratio": float(np.mean(np.isfinite(zmid))),
        "flying_ratio": float(flying.mean()),
        "roi_pixels": int(roi.sum()),
    }


def _wait_stable(source: CaptureSource, cfg: CaptureConfig, timeout_s: float = 30.0) -> float:
    """等关节静止并持续 stable_window_s，返回已稳定时长（秒）。"""
    t0 = time.monotonic()
    since = None
    while time.monotonic() - t0 < timeout_s:
        source.spin(0.05)
        if source.joints_stable(cfg.stable_window_s, np.radians(cfg.stable_max_deg)):
            since = since or time.monotonic()
            if time.monotonic() - since >= cfg.stable_window_s:
                return time.monotonic() - since
        else:
            since = None
    return 0.0


def capture_pair(source: CaptureSource, out_dir: str, name: str,
                 cfg: CaptureConfig, tcp_offset: list[float]) -> dict | None:
    """执行一次配对采集，成功返回 meta，失败返回 None（不落盘）。"""
    if os.path.isdir(out_dir) and any(f.startswith("cloud") for f in os.listdir(out_dir)):
        raise FileExistsError(f"{out_dir} 已有数据")

    if not source.ready():
        raise RuntimeError("相机或机械臂数据未就绪")

    t_hold_start = time.monotonic()
    stable_s = _wait_stable(source, cfg)
    while time.monotonic() - t_hold_start < cfg.hold_s:
        source.spin(0.02)

    need = cfg.frames + cfg.discard
    t0 = time.monotonic()
    while len(source.recent_clouds()) < need and time.monotonic() - t0 < 15:
        source.spin(0.05)
    batch = source.recent_clouds()[-need:][cfg.discard:][-cfg.frames:]
    if len(batch) < cfg.frames:
        raise RuntimeError(f"只收到 {len(batch)} 帧点云")

    info = source.camera_info()
    clouds = [s.xyz for s in batch]
    mid = batch[len(batch) // 2]
    q = quality(clouds, info.K, info.width, info.height, cfg.max_range_m, cfg.edge_grad_m)
    fused, _ = cl.fuse_median(clouds, info.K, info.width, info.height, min_ratio=0.6)
    grid = cl.cloud_to_grid(fused, info.K, info.width, info.height)
    coverage = float(np.mean(np.isfinite(grid)))

    pose, match = source.pose(mid.stamp, mid.mono)
    pose_arrival_delta_ms = (mid.mono - pose.mono) * 1000.0
    stamp_delta_s = mid.stamp - pose.stamp
    T = pose.matrix()

    counts = np.array([len(c) for c in clouds])
    ok = True
    reasons = []
    if counts.min() < cfg.min_points:
        ok = False; reasons.append(f"有效点 {counts.min()} < {cfg.min_points}")
    if q["jitter_median_mm"] > cfg.jitter_mm:
        ok = False; reasons.append(f"抖动 {q['jitter_median_mm']:.2f} mm > {cfg.jitter_mm}")
    if cfg.min_coverage_pct > 0 and coverage * 100 < cfg.min_coverage_pct:
        ok = False; reasons.append(f"覆盖率 {coverage*100:.1f}% < {cfg.min_coverage_pct}%")
    if stable_s < cfg.stable_window_s:
        ok = False; reasons.append(f"稳定时长 {stable_s:.2f}s 不足")
    if not ok and not cfg.allow_bad:
        print("[reject] " + "；".join(reasons))
        return None

    os.makedirs(out_dir, exist_ok=True)
    qq = geometry.quat_xyzw_from_R(T[:3, :3])
    cl.write_pcd(os.path.join(out_dir, "cloud.pcd"), fused)
    cl.write_pcd(os.path.join(out_dir, "cloud_raw.pcd"), clouds[len(clouds) // 2])
    with open(os.path.join(out_dir, "robot_pose.txt"), "w", encoding="utf-8") as f:
        f.write("# T_base_flange（4x4，行主序，单位 m）\n")
        for row in T:
            f.write(" ".join(f"{v:.9f}" for v in row) + "\n")
        f.write(f"# quaternion_xyzw: {' '.join(f'{v:.9f}' for v in qq)}\n")
        f.write(f"# position_m: {' '.join(f'{v:.9f}' for v in pose.p)}\n")
        f.write(f"# stamp: {pose.stamp:.9f}\n")
        f.write(f"# tcp_offset: {tcp_offset}\n")
    _write_preview(os.path.join(out_dir, "preview_depth.png"), grid, coverage)

    meta = schema.build_meta(
        name=name,
        camera={"topic": info.topic, "frame_id": info.frame_id,
                "width": info.width, "height": info.height,
                "K": [float(v) for v in info.K.ravel()],
                "D": [float(v) for v in info.D],
                "distortion_model": info.distortion_model,
                "stamp": mid.stamp, "arrival_wall": mid.wall},
        robot={"stamp": pose.stamp, "arrival_wall": pose.wall,
               "T_base_flange": T.tolist(), "position_m": pose.p.tolist(),
               "quaternion_xyzw": qq.tolist(), "tcp_offset": tcp_offset},
        timing={"stamp_delta_s": float(stamp_delta_s),
                "arrival_delta_ms": float(pose_arrival_delta_ms),
                "stable_duration_s": float(stable_s), "pose_match": match},
        quality={"frames": len(clouds), "points_per_frame_min": int(counts.min()),
                 "points_fused": int(len(fused)),
                 "jitter_mm_median": q["jitter_median_mm"],
                 "jitter_mm_p95": q["jitter_p95_mm"],
                 "jitter_roi_pixels": q["roi_pixels"],
                 "valid_pixel_ratio": q["valid_ratio"],
                 "flying_pixel_ratio": q["flying_ratio"],
                 "coverage_pct": coverage * 100,
                 "bbox_min_m": fused.min(axis=0).tolist(),
                 "bbox_max_m": fused.max(axis=0).tolist()},
        files={"cloud": "cloud.pcd", "cloud_raw": "cloud_raw.pcd",
               "robot_pose": "robot_pose.txt", "preview_depth": "preview_depth.png"},
    )
    problems = schema.validate(meta)
    if problems:
        raise RuntimeError("meta 校验失败: " + "；".join(problems))
    schema.save(out_dir, meta)
    print(f"[ok] {out_dir}  points={len(fused)}  coverage={coverage*100:.1f}%  "
          f"jitter={q['jitter_median_mm']:.2f}mm  Δt={stamp_delta_s*1000:+.1f}ms")
    return meta


def _write_preview(path: str, grid: np.ndarray, coverage: float) -> None:
    h, w = grid.shape
    z = np.nan_to_num(grid, nan=0.0)
    valid = z[z > 0]
    lo, hi = (np.percentile(valid, [2, 98]) if valid.size else (0.0, 1.0))
    vis = cv2.applyColorMap((np.clip((z - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8),
                            cv2.COLORMAP_TURBO)
    for x in range(0, w, 100):
        cv2.line(vis, (x, 0), (x, h), (255, 255, 255), 1)
        cv2.putText(vis, str(x), (x + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    for y in range(0, h, 100):
        cv2.line(vis, (0, y), (w, y), (255, 255, 255), 1)
        cv2.putText(vis, str(y), (2, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    cv2.putText(vis, f"coverage {coverage*100:.1f}%", (10, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.imwrite(path, vis)
