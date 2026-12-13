"""ChArUco 求解与检测测试。"""

import os

import cv2
import numpy as np
import pytest

from handeye import charuco, geometry


def test_solve_recovers_extrinsic_exactly():
    X = geometry.make_T(cv2.Rodrigues(np.array([0.3, -0.4, 0.2]))[0],
                        np.array([-0.07, 0.008, 0.065]))
    T_bt = geometry.make_T(np.eye(3), np.array([0.45, 0.0, 0.08]))
    rng = np.random.default_rng(5)
    obs = []
    while len(obs) < 12:
        R = cv2.Rodrigues(rng.uniform(-0.6, 0.6, 3))[0]
        t = np.array([rng.uniform(-0.06, 0.06), rng.uniform(-0.04, 0.04),
                      rng.uniform(0.3, 0.5)])
        B = geometry.make_T(R, t)
        obs.append({"T_base_flange": T_bt @ geometry.inv_T(B) @ geometry.inv_T(X),
                    "T_cam_board": B})
    r = charuco.solve(obs)
    assert np.linalg.norm(r["X"][:3, 3] - X[:3, 3]) < 1e-9
    assert geometry.rotation_angle_deg(X[:3, :3].T @ r["X"][:3, :3]) < 1e-9
    assert np.max(r["dev_t_mm"]) < 1e-9


def test_board_png_detects_if_present():
    png = "/home/nero/dsh_workspace/charuco_board.png"
    if not os.path.exists(png):
        pytest.skip("没有标定板图")
    board, dictionary, _ = charuco.make_board()
    gray = cv2.imread(png, cv2.IMREAD_GRAYSCALE)
    det = charuco.detect(gray, board, dictionary, min_corners=30)
    assert det is not None
    assert len(det[1]) >= 30
