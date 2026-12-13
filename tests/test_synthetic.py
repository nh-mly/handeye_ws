"""算法约定验证：AX=XB 的输入顺序与结果定义（合成数据，无需硬件）。"""

import cv2
import numpy as np

from handeye import geometry as g


def make_dataset(n=16, seed=7):
    rng = np.random.default_rng(seed)
    X_true = g.make_T(cv2.Rodrigues(np.array([0.3, -0.4, 0.2]))[0],
                      np.array([0.02, -0.03, 0.06]))
    T_base_board = g.make_T(cv2.Rodrigues(np.array([0.0, 0.0, 0.5]))[0],
                            np.array([0.5, 0.0, 0.1]))
    poses, cams = [], []
    while len(poses) < n:
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        R = cv2.Rodrigues(axis * rng.uniform(-0.75 * np.pi, 0.75 * np.pi))[0]
        T = g.make_T(R, rng.uniform(-0.3, 0.3, size=3))
        T_cam_board = g.inv_T(X_true) @ g.inv_T(T) @ T_base_board
        if T_cam_board[2, 3] <= 0.15:
            continue
        poses.append(T)
        cams.append(T_cam_board)
    return X_true, poses, cams


def test_axxb_recovers_extrinsic():
    X_true, poses, cams = make_dataset()
    R_g2b = [T[:3, :3] for T in poses]
    t_g2b = [T[:3, 3] for T in poses]
    R_t2c = [T[:3, :3] for T in cams]
    t_t2c = [T[:3, 3] for T in cams]
    for code in (cv2.CALIB_HAND_EYE_PARK, cv2.CALIB_HAND_EYE_HORAUD,
                 cv2.CALIB_HAND_EYE_ANDREFF):
        R, t = cv2.calibrateHandEye(R_g2b, t_g2b, R_t2c, t_t2c, method=code)
        X = g.make_T(R, t.ravel())
        assert np.linalg.norm(X[:3, 3] - X_true[:3, 3]) < 1e-6
        assert g.rotation_angle_deg(X_true[:3, :3].T @ X[:3, :3]) < 1e-6


def test_consistency_metric_is_zero_on_exact_data():
    X_true, poses, cams = make_dataset()
    board = [T_p @ X_true @ T_c for T_p, T_c in zip(poses, cams)]
    ps = np.array([T[:3, 3] for T in board])
    assert np.linalg.norm(ps - ps.mean(axis=0), axis=1).max() < 1e-9
