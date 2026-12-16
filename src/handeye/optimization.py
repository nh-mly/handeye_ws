"""手眼标定的数学参考模型（对应 ArmGS C++ 的更新、残差与解析雅可比）。

更新约定与 `vendor/armgs/src/hand_eye.cpp` 一致：

    R_X' = exp(omega^) R_X        # 旋转左扰动
    t_X' = t_X + dt               # 平移直接相加

本模块只做数学验证与原型，不参与求解器调用。
"""

from __future__ import annotations

import numpy as np

from . import geometry


def skew(v: np.ndarray) -> np.ndarray:
    """向量对应的 3x3 反对称矩阵。"""
    x, y, z = np.asarray(v, dtype=float)

    return np.array([
        [0.0, -z, y],
        [z, 0.0, -x],
        [-y, x, 0.0],
    ])


def residual(
    A: np.ndarray,
    B: np.ndarray,
    X: np.ndarray,
    p: np.ndarray,
    q: np.ndarray,
) -> np.ndarray:
    """残差 r = A X p - B X q（p、q 为 3 维点）。"""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    if p.shape != (3,) or q.shape != (3,):
        raise ValueError("p、q 必须是 3 维向量")

    p_h = np.append(p, 1.0)
    q_h = np.append(q, 1.0)

    return (A @ X @ p_h)[:3] - (B @ X @ q_h)[:3]


def analytic_jacobian(
    A: np.ndarray,
    B: np.ndarray,
    X: np.ndarray,
    p: np.ndarray,
    q: np.ndarray,
) -> np.ndarray:
    """残差对 (omega, dt) 的解析雅可比，3x6。"""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    if p.shape != (3,) or q.shape != (3,):
        raise ValueError("p、q 必须是 3 维向量")

    R_a = A[:3, :3]
    R_b = B[:3, :3]
    R_x = X[:3, :3]

    J = np.zeros((3, 6))
    J[:, :3] = -R_a @ skew(R_x @ p) + R_b @ skew(R_x @ q)
    J[:, 3:] = R_a - R_b
    return J


def exp_so3(omega: np.ndarray) -> np.ndarray:
    """SO(3) 指数映射（Rodrigues 公式）。"""
    omega = np.asarray(omega, dtype=float)
    theta = np.linalg.norm(omega)

    if theta < 1e-12:
        return np.eye(3) + skew(omega)

    axis = omega / theta
    K = skew(axis)

    return (
        np.eye(3)
        + np.sin(theta) * K
        + (1.0 - np.cos(theta)) * (K @ K)
    )


def apply_increment(X: np.ndarray, step: np.ndarray) -> np.ndarray:
    """按 (omega, dt) 更新 X：旋转左乘 exp_so3(omega)，平移直接相加。"""
    return geometry.make_T(
        exp_so3(step[:3]) @ X[:3, :3],
        np.asarray(X[:3, 3], dtype=float) + step[3:],
    )
