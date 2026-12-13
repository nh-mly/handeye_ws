"""求解器封装：调用 ArmGS calibrate，解析结果。"""

from __future__ import annotations

import itertools
import os
import shutil
import subprocess

import numpy as np
from scipy.spatial import cKDTree

from . import armgs_io, geometry

DEFAULT_BIN = os.environ.get(
    "ARMGS_CALIBRATE",
    os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                 "tools", "armgs_calibrate"))


def run(dataset_dir: str, initial: np.ndarray | None = None, mode: str = "wrist",
        trim: float = 0.8, max_distance_m: float = 0.15, binary: str = DEFAULT_BIN,
        timeout_s: float = 1800) -> dict:
    """调用 calibrate，返回 {X, rmse_m, matches, condition, iterations}。

    initial 是 4x4 T_ee_camera 初值，None 表示单位阵。
    """
    if not os.path.exists(binary):
        raise FileNotFoundError(f"找不到 calibrate 二进制: {binary}")
    cmd = [binary, dataset_dir, mode]
    if initial is not None:
        rpy = np.degrees(_rpy(initial[:3, :3]))
        cmd.append("%.6f,%.6f,%.6f,%.6f,%.6f,%.6f" % (
            initial[0, 3], initial[1, 3], initial[2, 3],
            np.radians(rpy[0]), np.radians(rpy[1]), np.radians(rpy[2])))
        cmd += [str(trim), str(max_distance_m)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout).strip())
    X = np.loadtxt(r.stdout.strip().splitlines()[-4:], delimiter=",")
    metrics = _parse_stderr(r.stderr)
    metrics["matrix"] = X
    return metrics


def _rpy(R: np.ndarray) -> np.ndarray:
    sy = np.clip(-R[2, 0], -1, 1)
    pitch = np.arcsin(sy)
    if abs(sy) > 0.999999:
        return np.array([0.0, pitch, np.arctan2(-R[0, 1], R[1, 1])])
    return np.array([np.arctan2(R[2, 1], R[2, 2]), pitch, np.arctan2(R[1, 0], R[0, 0])])


def _parse_stderr(text: str) -> dict:
    out = {}
    for line in text.strip().splitlines():
        if "rmse_m=" not in line:
            continue
        for key in ("rmse_m", "matches", "condition", "iterations"):
            for tok in line.split():
                if tok.startswith(key + "="):
                    val = tok.split("=", 1)[1]
                    out[key] = float(val) if key in ("rmse_m", "condition") else int(val)
    return out


def order_by_overlap(dataset: str, X: np.ndarray, stride: int = 3) -> tuple[list[int], np.ndarray]:
    """按相邻帧点云重叠度找一条链，返回 (顺序索引, 代价矩阵)。"""
    poses = armgs_io.load_poses(dataset)
    views = armgs_io.load_views(dataset, stride=stride)
    base = []
    for T, p in zip(poses, views):
        M = T @ X
        base.append(p @ M[:3, :3].T + M[:3, 3])
    n = len(base)
    C = np.full((n, n), 1e9)
    for i, j in itertools.combinations(range(n), 2):
        d, _ = cKDTree(base[j]).query(base[i], k=1)
        C[i, j] = C[j, i] = float(np.percentile(d, 80)) * 1000
    for thr in (30, 40, 50, 60, 70, 80, 100):
        adj = {i: [j for j in range(n) if j != i and C[i, j] < thr] for i in range(n)}
        path = []

        def dfs(p):
            if len(p) == n:
                path.extend(p)
                return True
            for nxt in sorted(adj[p[-1]], key=lambda j: C[p[-1], j]):
                if nxt not in p and dfs(p + [nxt]):
                    return True
            return False

        for start in range(n):
            path.clear()
            if dfs([start]):
                return path, C
    return list(range(n)), C


def write_ordered(src: str, dst: str, order: list[int]) -> None:
    """按给定顺序重写一个 ArmGS 数据集。"""
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    os.makedirs(dst)
    poses = armgs_io.load_poses(src)
    lines = []
    with open(os.path.join(src, "RobotPoses.dat")) as f:
        raw = [ln for ln in f if ln.strip()]
    for k, idx in enumerate(order, start=1):
        shutil.copyfile(os.path.join(src, f"view{idx+1}.pcd"), os.path.join(dst, f"view{k}.pcd"))
        lines.append(raw[idx].rstrip())
    with open(os.path.join(dst, "RobotPoses.dat"), "w") as f:
        f.write("\n".join(lines) + "\n")
