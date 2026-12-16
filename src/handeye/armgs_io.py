"""ArmGS legacy 数据集读写。

格式（见 ArmGS src/calibration_io.cpp）：
    RobotPoses.dat   每行 rx,ry,rz,tx,ty,tz —— 角度弧度，平移毫米
    viewN.pcd        N 从 1 连续，FIELDS x y z
    calibrate 输出    T_ee_camera（wrist 模式）
"""

from __future__ import annotations

import os
import shutil

import numpy as np

from . import cloud, geometry, schema


def write_dataset(root: str, out: str, names: list[str] | None = None,
                  max_z: float | None = None) -> list[str]:
    """把采集目录转成 ArmGS legacy 数据集，返回使用的帧名列表。"""
    names = names or sorted(
        d for d in os.listdir(root)
        if os.path.isdir(os.path.join(root, d)) and d.startswith("frame_"))
    if len(names) < 3:
        raise ValueError("至少需要 3 帧")
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out)

    lines = []
    for i, name in enumerate(names, start=1):
        d = os.path.join(root, name)
        meta = schema.load(d)
        T = np.asarray(meta["robot"]["T_base_flange"], dtype=float)
        rpy = geometry.rpy_from_R(T[:3, :3])
        t_mm = T[:3, 3] * 1000.0
        lines.append("%.12f %.12f %.12f %.6f %.6f %.6f" %
                     (rpy[0], rpy[1], rpy[2], t_mm[0], t_mm[1], t_mm[2]))
        pts = cloud.read_pcd(os.path.join(d, "cloud.pcd")).astype(np.float64)
        if max_z:
            pts = pts[pts[:, 2] < max_z]
        cloud.write_pcd(os.path.join(out, f"view{i}.pcd"), pts)
    with open(os.path.join(out, "RobotPoses.dat"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return names


def load_poses(directory: str) -> list[np.ndarray]:
    """读 RobotPoses.dat -> 4x4 T_base_ee 列表。"""
    poses = []
    with open(os.path.join(directory, "RobotPoses.dat")) as f:
        for line in f:
            v = [float(x) for x in line.replace(",", " ").split()]
            if len(v) != 6:
                continue
            rx, ry, rz, tx, ty, tz = v
            Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
            Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
            Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
            T = np.eye(4)
            T[:3, :3] = Rz @ Ry @ Rx
            T[:3, 3] = np.array([tx, ty, tz]) / 1000.0
            poses.append(T)
    return poses


def load_views(directory: str, stride: int = 1) -> list[np.ndarray]:
    views = []
    i = 1
    while os.path.exists(os.path.join(directory, f"view{i}.pcd")):
        views.append(cloud.read_pcd(os.path.join(directory, f"view{i}.pcd"))[::stride])
        i += 1
    return views


def write_downsampled_dataset(source: str, output: str, voxel_m: float) -> None:
    """复制位姿，把每帧点云按体素质心降采样，写成 ArmGS legacy 数据集。"""
    if os.path.abspath(source) == os.path.abspath(output):
        raise ValueError("output 不能等于 source")
    if os.path.isdir(output):
        shutil.rmtree(output)
    os.makedirs(output)

    shutil.copyfile(os.path.join(source, "RobotPoses.dat"),
                    os.path.join(output, "RobotPoses.dat"))

    for index, points in enumerate(load_views(source), start=1):
        reduced = cloud.voxel_downsample(points, voxel_m)
        cloud.write_pcd(os.path.join(output, f"view{index}.pcd"), reduced)
