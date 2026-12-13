"""数据契约：采集目录的 meta.yaml 结构与校验。

一个采集目录必须包含：
    cloud.pcd        融合点云（米，相机光学系）
    cloud_raw.pcd    中间单帧
    robot_pose.txt   T_base_flange
    meta.yaml        时间戳/内参/位姿/质量
    preview_depth.png 预览（可选，缺失只警告）

本模块是"接口约定"的唯一实现点：写数据用 build_meta，读回来用 validate。
"""

from __future__ import annotations

import os
from datetime import datetime

import numpy as np

from . import io

REQUIRED_FILES = ("cloud.pcd", "cloud_raw.pcd", "robot_pose.txt", "meta.yaml")
REQUIRED_PATHS = (
    "camera.frame_id",
    "camera.width",
    "camera.height",
    "camera.K",
    "camera.stamp",
    "robot.T_base_flange",
    "robot.position_m",
    "robot.quaternion_xyzw",
    "robot.tcp_offset",
    "timing.stamp_delta_s",
    "timing.arrival_delta_ms",
    "timing.stable_duration_s",
    "quality.points_fused",
)


def _get(meta: dict, path: str):
    cur = meta
    for key in path.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur


def validate(meta: dict) -> list[str]:
    """返回问题列表，空表示通过。"""
    problems = []
    for path in REQUIRED_PATHS:
        if _get(meta, path) is None:
            problems.append(f"缺少字段 {path}")
    T = _get(meta, "robot.T_base_flange")
    if T is not None:
        T = np.asarray(T, dtype=float)
        if T.shape != (4, 4):
            problems.append("T_base_flange 不是 4x4")
        elif not np.allclose(T[3], [0, 0, 0, 1], atol=1e-9):
            problems.append("T_base_flange 最后一行不是 [0,0,0,1]")
        elif not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-6):
            problems.append("T_base_flange 旋转部分不正交")
    q = _get(meta, "robot.quaternion_xyzw")
    if q is not None and abs(np.linalg.norm(q) - 1.0) > 1e-6:
        problems.append(f"四元数模长 {np.linalg.norm(q):.6f} != 1")
    if _get(meta, "camera.frame_id") and "depth" not in str(_get(meta, "camera.frame_id")):
        problems.append("camera.frame_id 不是深度光学系")
    return problems


def load(directory: str) -> dict:
    return io.load_yaml(os.path.join(directory, "meta.yaml"))


def save(directory: str, meta: dict) -> None:
    io.save_yaml(os.path.join(directory, "meta.yaml"), meta)


def list_captures(root: str) -> list[str]:
    """列出 root 下所有含 meta.yaml 的子目录（按名字排序）。"""
    out = []
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if os.path.isdir(d) and os.path.exists(os.path.join(d, "meta.yaml")):
            out.append(d)
    return out


def build_meta(*, name: str, camera: dict, robot: dict, timing: dict,
               quality: dict, files: dict) -> dict:
    return {
        "capture_id": name,
        "created": datetime.now().isoformat(timespec="seconds"),
        "camera": camera,
        "robot": robot,
        "timing": timing,
        "files": files,
        "quality": quality,
    }
