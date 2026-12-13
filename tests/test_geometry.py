"""几何基础单元测试。"""

import numpy as np

from handeye import geometry as g


def test_inverse_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(20):
        R = g.R_from_quat_xyzw(rng.normal(size=4))
        T = g.make_T(R, rng.normal(size=3) * 0.3)
        assert np.allclose(g.inv_T(T) @ T, np.eye(4), atol=1e-10)


def test_quaternion_roundtrip():
    rng = np.random.default_rng(1)
    for _ in range(100):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        R = g.R_from_quat_xyzw(q)
        assert np.allclose(g.R_from_quat_xyzw(g.quat_xyzw_from_R(R)), R, atol=1e-10)


def test_rpy_known_rotation():
    R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float)  # Rz(90°)
    roll, pitch, yaw = np.degrees(g.rpy_from_R(R))
    assert np.isclose(yaw, 90, atol=1e-6)
    assert np.isclose(roll, 0, atol=1e-6) and np.isclose(pitch, 0, atol=1e-6)


def test_rotation_angle():
    assert np.isclose(g.rotation_angle_deg(np.eye(3)), 0, atol=1e-9)
    R = g.R_from_quat_xyzw([0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4)])
    assert np.isclose(g.rotation_angle_deg(R), 90, atol=1e-6)


def test_mean_rotation_is_rotation():
    Rs = [g.R_from_quat_xyzw([0, 0, np.sin(t / 2), np.cos(t / 2)])
          for t in (0.0, 0.05, -0.05)]
    R = g.mean_rotation(Rs)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-9)
    assert abs(np.linalg.det(R) - 1) < 1e-9
