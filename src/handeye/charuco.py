"""ChArUco 多姿态标定：检测、单帧位姿、AX=XB 求解与一致性评估。

与点云方法互补：这里给出的是相机光学系（彩色）的独立基准，
用于判断点云结果的方向与旋转是否可信。
"""

from __future__ import annotations

import cv2
import numpy as np

from . import geometry

BOARD_SPEC = dict(squares_x=8, squares_y=6, square_mm=20.0, marker_mm=15.0,
                  dictionary="DICT_5X5_100")


def make_board(spec: dict | None = None):
    spec = dict(BOARD_SPEC if spec is None else spec)
    dictionary = cv2.aruco.Dictionary_get(getattr(cv2.aruco, spec["dictionary"]))
    board = cv2.aruco.CharucoBoard_create(
        int(spec["squares_x"]), int(spec["squares_y"]),
        float(spec["square_mm"]) / 1000.0, float(spec["marker_mm"]) / 1000.0,
        dictionary)
    return board, dictionary, spec


def detector_params():
    p = cv2.aruco.DetectorParameters_create()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    p.adaptiveThreshWinSizeMin = 5
    p.adaptiveThreshWinSizeMax = 35
    p.adaptiveThreshWinSizeStep = 4
    p.minMarkerPerimeterRate = 0.02
    p.maxMarkerPerimeterRate = 4.0
    p.polygonalApproxAccuracyRate = 0.05
    return p


def detect(gray, board, dictionary, params=None, min_markers=6, min_corners=12):
    params = params or detector_params()
    corners, ids, _ = cv2.aruco.detectMarkers(gray, dictionary, parameters=params)
    if ids is None or len(ids) < min_markers:
        return None
    ret, cc, cids = cv2.aruco.interpolateCornersCharuco(corners, ids, gray, board)
    if cc is None or cids is None or ret < min_corners:
        return None
    return cc, cids


def board_pose(cc, cids, board, K, D) -> tuple[np.ndarray, float] | None:
    """返回 (T_cam_board, 重投影 RMS 像素)。"""
    rvec = np.zeros((3, 1), dtype=np.float64)
    tvec = np.zeros((3, 1), dtype=np.float64)
    ok, rvec, tvec = cv2.aruco.estimatePoseCharucoBoard(cc, cids, board, K, D, rvec, tvec)
    if not ok:
        return None
    T = geometry.make_T(cv2.Rodrigues(rvec)[0], tvec.ravel())
    obj = np.asarray(board.chessboardCorners, dtype=float)[np.asarray(cids).ravel()]
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, D)
    rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - np.asarray(cc).reshape(-1, 2)) ** 2,
                                       axis=1))))
    return T, rms


def solve(observations: list[dict], method: int = cv2.CALIB_HAND_EYE_PARK) -> dict:
    """observations: [{T_base_flange, T_cam_board}]，返回 X 与逐姿态一致性。"""
    A = [o["T_base_flange"] for o in observations]
    B = [o["T_cam_board"] for o in observations]
    R, t = cv2.calibrateHandEye([a[:3, :3] for a in A], [a[:3, 3] for a in A],
                                [b[:3, :3] for b in B], [b[:3, 3] for b in B],
                                method=method)
    X = geometry.make_T(R, t.ravel())
    T_bb = [a @ X @ b for a, b in zip(A, B)]
    ps = np.array([T[:3, 3] for T in T_bb])
    R_mean = geometry.mean_rotation([T[:3, :3] for T in T_bb])
    dev_t = np.linalg.norm(ps - ps.mean(axis=0), axis=1) * 1000
    dev_r = np.array([geometry.rotation_angle_deg(R_mean.T @ T[:3, :3]) for T in T_bb])
    return {"X": X, "dev_t_mm": dev_t, "dev_r_deg": dev_r,
            "T_base_board": T_bb}
