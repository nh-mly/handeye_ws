#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""几何基础：齐次变换、四元数、欧拉角、旋转平均。

约定
----
* 所有变换 T_a_b 表示「b 在 a 中的位姿」，即 p_a = R_ab @ p_b + t_ab。
* 四元数一律 (x, y, z, w)，与 ROS geometry_msgs/Quaternion 一致。
* 长度单位：米。
"""

from __future__ import annotations

import numpy as np
import yaml

# ---------------- 基础数学 ----------------

def make_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t).reshape(3)
    return T


def inv_T(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    t = T[:3, 3]
    Ti = np.eye(4)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti


def quat_xyzw_from_R(R: np.ndarray) -> np.ndarray:
    """旋转矩阵 -> 四元数 (x,y,z,w)，w >= 0。"""
    m = R
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=float)
    q /= np.linalg.norm(q)
    if q[3] < 0:
        q = -q
    return q


def R_from_quat_xyzw(q) -> np.ndarray:
    x, y, z, w = np.asarray(q, dtype=float)
    n = x * x + y * y + z * z + w * w
    s = 2.0 / n
    return np.array([
        [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
        [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
        [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
    ])


def rpy_from_R(R: np.ndarray):
    """ZYX intrinsic (= XYZ extrinsic) 的 roll/pitch/yaw，单位弧度。"""
    sy = -R[2, 0]
    sy = np.clip(sy, -1.0, 1.0)
    pitch = np.arcsin(sy)
    if abs(sy) > 0.999999:
        roll = 0.0
        yaw = np.arctan2(-R[0, 1], R[1, 1])
    else:
        roll = np.arctan2(R[2, 1], R[2, 2])
        yaw = np.arctan2(R[1, 0], R[0, 0])
    return np.array([roll, pitch, yaw])


def rotation_angle_deg(R: np.ndarray) -> float:
    """旋转矩阵对应的旋转角（度），用于误差统计。"""
    c = (np.trace(R) - 1.0) / 2.0
    c = np.clip(c, -1.0, 1.0)
    return float(np.degrees(np.arccos(c)))


def mean_rotation(Rs) -> np.ndarray:
    """多旋转矩阵的平均（四元数平均，符号对齐）。"""
    qs = []
    ref = None
    for R in Rs:
        q = quat_xyzw_from_R(R)
        if ref is None:
            ref = q
        elif np.dot(q, ref) < 0:
            q = -q
        qs.append(q)
    qm = np.mean(np.asarray(qs), axis=0)
    qm /= np.linalg.norm(qm)
    return R_from_quat_xyzw(qm)
