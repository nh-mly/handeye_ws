#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""点云处理：消息解析、栅格化、多帧中值融合、ROI、PCD 读写。

约定
----
* 点云单位：米（已实测，见 probe_depth_units.py）
* 光学系：+X 右、+Y 下、+Z 前（camera_depth_optical_frame）
* 像素反投影：X=(u-cx)·Z/fx, Y=(v-cy)·Z/fy
"""

from __future__ import annotations

import warnings

import numpy as np

_DT = {1: np.int8, 2: np.uint8, 3: np.int16, 4: np.uint16,
       5: np.int32, 6: np.uint32, 7: np.float32, 8: np.float64}


def pc_to_xyz(msg) -> np.ndarray:
    """sensor_msgs/PointCloud2 -> (N,3) float64，保留原始单位（米）。"""
    fmt, off, names = [], [], []
    for f in msg.fields:
        if f.name in ("x", "y", "z"):
            fmt.append(_DT[f.datatype])
            off.append(f.offset)
            names.append(f.name)
    if names != ["x", "y", "z"]:
        raise ValueError(f"点云字段异常: {[f.name for f in msg.fields]}")
    dt = np.dtype({"names": names, "formats": fmt, "offsets": off, "itemsize": msg.point_step})

    if msg.height > 1 and msg.row_step != msg.width * msg.point_step:
        rows = [np.frombuffer(bytes(msg.data[r * msg.row_step:
                                            r * msg.row_step + msg.width * msg.point_step]), dtype=dt)
                for r in range(msg.height)]
        arr = np.concatenate(rows)
    else:
        arr = np.frombuffer(bytes(msg.data), dtype=dt)

    pts = np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float64)
    ok = np.isfinite(pts).all(axis=1) & (pts[:, 2] > 0)
    return pts[ok]


def project(pts: np.ndarray, K: np.ndarray, width: int, height: int):
    """(N,3) -> (u, v, z)，只保留落在图像内的点。"""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    z = pts[:, 2]
    u = np.round(fx * pts[:, 0] / z + cx).astype(np.int32)
    v = np.round(fy * pts[:, 1] / z + cy).astype(np.int32)
    ok = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    return u[ok], v[ok], z[ok]


def cloud_to_grid(pts: np.ndarray, K, width, height) -> np.ndarray:
    """栅格化成 z 图（NaN 表示空洞）。"""
    g = np.full((height, width), np.nan, dtype=np.float32)
    u, v, z = project(pts, K, width, height)
    g[v, u] = z
    return g


def fuse_median(clouds, K, width, height, min_ratio=0.6):
    """多帧中值融合：同一像素取多帧 z 的中值，再反投影成点云。

    比单帧更稳，也不会像均值那样被飞点拉偏。
    """
    n = len(clouds)
    stack = np.full((n, height, width), np.nan, dtype=np.float32)
    for i, pts in enumerate(clouds):
        u, v, z = project(pts, K, width, height)
        stack[i, v, u] = z
    valid = np.sum(~np.isnan(stack), axis=0)
    with np.errstate(invalid="ignore"):
        med = np.nanmedian(stack, axis=0)
    mask = (valid >= max(3, int(np.ceil(min_ratio * n)))) & np.isfinite(med)

    vv, uu = np.nonzero(mask)
    z = med[vv, uu].astype(np.float64)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    x = (uu - cx) * z / fx
    y = (vv - cy) * z / fy
    return np.stack([x, y, z], axis=1), count_valid(stack)


def count_valid(stack: np.ndarray) -> np.ndarray:
    return np.sum(~np.isnan(stack), axis=0)


def temporal_roi(stack, max_range=1.5, grad_thresh=0.01, min_ratio=0.95):
    """在时序栈上选稳定 ROI：多帧都有效、非深度边缘、限定距离。

    深度噪声必须排除物体边缘/遮挡跳变，否则会把空间深度差算成时间抖动。
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(stack, axis=0)
    n = np.sum(~np.isnan(stack), axis=0)
    gy, gx = np.gradient(np.nan_to_num(med, nan=0.0))
    grad = np.hypot(gx, gy)
    roi = ((n >= max(3, int(np.ceil(min_ratio * stack.shape[0]))))
           & np.isfinite(med) & (med < max_range) & (grad < grad_thresh))
    return roi, med


def grid_to_cloud(grid: np.ndarray, K) -> np.ndarray:
    vv, uu = np.nonzero(np.isfinite(grid))
    z = grid[vv, uu].astype(np.float64)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    return np.stack([(uu - cx) * z / fx, (vv - cy) * z / fy, z], axis=1)


# ---------------------------------------------------------------- PCD
def write_pcd(path: str, pts: np.ndarray):
    """写 binary PCD（FIELDS x y z，米）。PCL / Open3D 均可直接读。"""
    pts = np.asarray(pts, dtype=np.float32)
    n = len(pts)
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
        f"WIDTH {n}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\nDATA binary\n"
    )
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(pts.astype("<f4").tobytes())


def read_pcd(path: str) -> np.ndarray:
    """读回 binary/ascii PCD 的 xyz（只支持本模块写的格式 + ascii 兼容）。"""
    n, binary, offset = 0, False, 0
    with open(path, "rb") as f:
        while True:
            line = f.readline()
            if not line:
                raise ValueError("PCD 头不完整")
            offset += len(line)
            key = line.split()[0].decode("ascii", "ignore")
            if key == "POINTS":
                n = int(line.split()[1])
            elif key == "DATA":
                binary = line.split()[1] == b"binary"
                break
        if binary:
            buf = f.read(n * 12)
            arr = np.frombuffer(buf, dtype="<f4").reshape(-1, 3)
        else:
            txt = f.read().decode("ascii").strip().splitlines()
            arr = np.array([[float(x) for x in ln.split()[:3]] for ln in txt], dtype=np.float32)
    return arr


# ---------------------------------------------------------------- 降采样
def voxel_downsample(points: np.ndarray, voxel_m: float) -> np.ndarray:
    """体素质心降采样：同一体素内的点取平均，返回 (M,3)。"""
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("点云必须是 Nx3")
    if voxel_m <= 0:
        raise ValueError("voxel_m 必须大于 0")

    points = points[np.isfinite(points).all(axis=1)]
    if len(points) == 0:
        return np.empty((0, 3), dtype=np.float64)

    voxel_indices = np.floor(points / voxel_m).astype(np.int64)
    _, inverse = np.unique(voxel_indices, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).ravel()
    count = int(inverse.max()) + 1
    sums = np.zeros((count, 3), dtype=np.float64)
    numbers = np.zeros(count, dtype=np.int64)
    np.add.at(sums, inverse, points)
    np.add.at(numbers, inverse, 1)
    return sums / numbers[:, None]
