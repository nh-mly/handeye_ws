"""ch4 验证：手眼标定的残差、解析雅可比与 SO(3) 更新（纯 Python 参考模型）。"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from handeye import geometry
from handeye import optimization as opt


def _pose(rotvec, translation):
    return geometry.make_T(
        Rotation.from_rotvec(np.asarray(rotvec, dtype=float)).as_matrix(),
        np.asarray(translation, dtype=float),
    )


def _finite_difference_jacobian(A, B, X, p, q, eps=1e-7):
    numeric = np.zeros((3, 6))
    for index in range(6):
        plus = np.zeros(6)
        minus = np.zeros(6)
        plus[index] = eps
        minus[index] = -eps
        r_plus = opt.residual(A, B, opt.apply_increment(X, plus), p, q)
        r_minus = opt.residual(A, B, opt.apply_increment(X, minus), p, q)
        numeric[:, index] = (r_plus - r_minus) / (2.0 * eps)
    return numeric


def test_analytic_jacobian_matches_finite_difference():
    # 非单位旋转 + 平移，避免只测到平移项
    A = _pose([0.31, -0.47, 0.23], [0.2, -0.1, 0.4])
    B = _pose([-0.22, 0.35, -0.41], [0.15, 0.08, 0.35])
    X = _pose([0.4, -0.15, 0.6], [-0.065, 0.007, 0.058])
    p = np.array([0.1, -0.2, 0.6])
    q = np.array([0.12, -0.18, 0.61])

    analytic = opt.analytic_jacobian(A, B, X, p, q)
    numeric = _finite_difference_jacobian(A, B, X, p, q)

    assert np.allclose(analytic, numeric, atol=1e-6, rtol=1e-5)


def test_analytic_jacobian_random_cases():
    rng = np.random.default_rng(7)
    for _ in range(20):
        A = _pose(rng.uniform(-1.0, 1.0, 3), rng.uniform(-0.3, 0.6, 3))
        B = _pose(rng.uniform(-1.0, 1.0, 3), rng.uniform(-0.3, 0.6, 3))
        X = _pose(rng.uniform(-1.0, 1.0, 3), rng.uniform(-0.2, 0.2, 3))
        p = rng.uniform(-0.3, 0.3, 3) + [0.0, 0.0, 0.6]
        q = p + rng.uniform(-0.05, 0.05, 3)

        analytic = opt.analytic_jacobian(A, B, X, p, q)
        numeric = _finite_difference_jacobian(A, B, X, p, q)
        assert np.allclose(analytic, numeric, atol=1e-6, rtol=1e-5)


def test_residual_matches_direct_poses():
    A = _pose([0.31, -0.47, 0.23], [0.2, -0.1, 0.4])
    B = _pose([-0.22, 0.35, -0.41], [0.15, 0.08, 0.35])
    X = _pose([0.4, -0.15, 0.6], [-0.065, 0.007, 0.058])
    p = np.array([0.1, -0.2, 0.6])
    q = np.array([0.12, -0.18, 0.61])

    p_h = np.append(p, 1.0)
    q_h = np.append(q, 1.0)
    direct = (A @ X @ p_h)[:3] - (B @ X @ q_h)[:3]
    assert np.allclose(opt.residual(A, B, X, p, q), direct, atol=1e-12)


@pytest.mark.parametrize(
    "omega",
    [
        np.zeros(3),
        np.array([1e-13, 0.0, 0.0]),
        np.array([1e-10, -2e-10, 1e-10]),
        np.array([0.3, -0.2, 0.5]),
        np.array([1.2, 0.4, -0.7]),
        np.array([np.pi - 1e-4, 0.0, 0.0]),
    ],
)
def test_exp_so3_matches_scipy(omega):
    assert np.allclose(
        opt.exp_so3(omega),
        Rotation.from_rotvec(omega).as_matrix(),
        atol=1e-9,
        rtol=1e-9,
    )


def test_apply_increment_semantics():
    X = _pose([0.4, -0.15, 0.6], [-0.065, 0.007, 0.058])
    step = np.array([0.05, -0.03, 0.02, 0.01, -0.02, 0.03])

    moved = opt.apply_increment(X, step)

    assert np.allclose(moved[:3, :3], opt.exp_so3(step[:3]) @ X[:3, :3], atol=1e-12)
    assert np.allclose(moved[:3, 3], X[:3, 3] + step[3:], atol=1e-12)
    assert np.allclose(moved[:3, :3].T @ moved[:3, :3], np.eye(3), atol=1e-12)
    assert abs(np.linalg.det(moved[:3, :3]) - 1.0) < 1e-12


def test_zero_increment_is_identity():
    X = _pose([0.4, -0.15, 0.6], [-0.065, 0.007, 0.058])
    assert np.allclose(opt.apply_increment(X, np.zeros(6)), X, atol=1e-12)

    # 与 geometry 的刚体约定一致：p_ee = R p_camera + t
    T = geometry.make_T(np.eye(3), [0.0, 0.0, 0.0])
    assert np.allclose(T, np.eye(4))
