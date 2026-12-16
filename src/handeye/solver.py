"""求解器封装：调用 ArmGS calibrate，解析结果。"""

from __future__ import annotations

import itertools
import os
import shutil
import subprocess
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from . import armgs_io, geometry

DEFAULT_BIN = os.environ.get(
    "ARMGS_CALIBRATE",
    os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                 "tools", "armgs_calibrate"))


def initial_to_argument(X: np.ndarray) -> str:
    """把 4x4 初值写成 ArmGS 需要的 x,y,z,rx,ry,rz（米/弧度）。"""
    X = np.asarray(X, dtype=float)
    if X.shape != (4, 4):
        raise ValueError("initial 必须是 4x4 矩阵")
    rpy = geometry.rpy_from_R(X[:3, :3])
    values = [X[0, 3], X[1, 3], X[2, 3], rpy[0], rpy[1], rpy[2]]
    return ",".join(f"{v:.12f}" for v in values)


def build_command(dataset_dir: str, initial: np.ndarray | None, mode: str,
                  trim: float, max_distance_m: float, binary: str) -> list[str]:
    """构造 ArmGS calibrate 的完整命令行（初值、trim、max_distance 始终传入）。"""
    if mode not in ("wrist", "fixed"):
        raise ValueError("mode 必须是 wrist 或 fixed")
    X0 = np.eye(4) if initial is None else np.asarray(initial, dtype=float)
    return [binary, dataset_dir, mode, initial_to_argument(X0),
            str(trim), str(max_distance_m)]


def run(dataset_dir: str, initial: np.ndarray | None = None, mode: str = "wrist",
        trim: float = 0.8, max_distance_m: float = 0.15, binary: str = DEFAULT_BIN,
        timeout_s: float = 1800) -> dict:
    """调用 calibrate，返回 {matrix, rmse_m, matches, condition, iterations}。

    initial 是 4x4 T_ee_camera 初值，None 用单位阵；
    trim / max_distance_m 始终传给 C++，与是否给初值无关。
    """
    if not os.path.exists(binary):
        raise FileNotFoundError(f"找不到 calibrate 二进制: {binary}")
    cmd = build_command(dataset_dir=dataset_dir, initial=initial, mode=mode,
                        trim=trim, max_distance_m=max_distance_m, binary=binary)
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout).strip())
    X = np.loadtxt(r.stdout.strip().splitlines()[-4:], delimiter=",")
    metrics = _parse_stderr(r.stderr)
    metrics["matrix"] = X
    return metrics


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


@dataclass(frozen=True)
class PyramidLevel:
    name: str
    voxel_m: float
    trim: float
    max_distance_m: float


# 阈值按 build/calib6_clean_auto 的相邻帧重叠分位数实测调整：
# 最弱一对（ordered 16-17）p70 ≈ 52/30/9 mm（coarse/medium/fine），
# 所以 trim 统一 0.70、max_distance 取略高于 p70。
DEFAULT_PYRAMID = (
    PyramidLevel("coarse", 0.0100, 0.70, 0.080),
    PyramidLevel("medium", 0.0050, 0.70, 0.040),
    PyramidLevel("fine", 0.0025, 0.70, 0.020),
)


def run_multiscale(dataset_dir: str, work_dir: str, initial: np.ndarray, mode: str = "wrist",
                   levels=DEFAULT_PYRAMID, binary: str = DEFAULT_BIN,
                   timeout_s: float = 1800) -> dict:
    """由粗到细的体素金字塔：每级初值取上一级结果。"""
    X = np.asarray(initial, dtype=float)
    if X.shape != (4, 4):
        raise ValueError("initial 必须是 4x4 矩阵")
    if not levels:
        raise ValueError("levels 不能为空")

    os.makedirs(work_dir, exist_ok=True)
    stages = []
    for level in levels:
        if level.voxel_m <= 0:
            raise ValueError(f"voxel_m 必须大于 0: {level.name}")
        stage_dir = os.path.join(work_dir, level.name)
        armgs_io.write_downsampled_dataset(dataset_dir, stage_dir, level.voxel_m)
        try:
            result = run(dataset_dir=stage_dir, initial=X, mode=mode, trim=level.trim,
                         max_distance_m=level.max_distance_m, binary=binary,
                         timeout_s=timeout_s)
        except Exception as exc:
            raise RuntimeError(
                f"多尺度 {level.name}（voxel={level.voxel_m*1000:.1f}mm, trim={level.trim}, "
                f"max_distance={level.max_distance_m*1000:.0f}mm）失败: {exc}"
            ) from exc
        X = np.asarray(result["matrix"], dtype=float)
        stages.append({
            "name": level.name,
            "voxel_m": level.voxel_m,
            "trim": level.trim,
            "max_distance_m": level.max_distance_m,
            "rmse_m": result.get("rmse_m"),
            "matches": result.get("matches"),
            "condition": result.get("condition"),
            "iterations": result.get("iterations"),
            "matrix": X.tolist(),
        })

    last = stages[-1]
    return {
        "matrix": X,
        "rmse_m": last["rmse_m"],
        "matches": last["matches"],
        "condition": last["condition"],
        "iterations": last["iterations"],
        "stages": stages,
    }
