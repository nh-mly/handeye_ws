"""Charuco 标定板：板定义、检测、位姿估计。"""

from __future__ import annotations

import cv2
import numpy as np

from .geometry import make_T

# 与 charuco_board.png 的生成参数严格一致（8x6, 20 mm, 15 mm, DICT_5X5_100）
BOARD_SPEC = dict(
    squares_x=8,
    squares_y=6,
    square_mm=20.0,
    marker_mm=15.0,
    dictionary="DICT_5X5_100",
)



def make_board(spec: dict | None = None):
    spec = dict(BOARD_SPEC if spec is None else spec)
    dictionary = cv2.aruco.Dictionary_get(getattr(cv2.aruco, spec["dictionary"]))
    board = cv2.aruco.CharucoBoard_create(
        int(spec["squares_x"]),
        int(spec["squares_y"]),
        float(spec["square_mm"]) / 1000.0,
        float(spec["marker_mm"]) / 1000.0,
        dictionary,
    )
    return board, dictionary, spec


def make_detector_params():
    p = cv2.aruco.DetectorParameters_create()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    p.adaptiveThreshWinSizeMin = 5
    p.adaptiveThreshWinSizeMax = 35
    p.adaptiveThreshWinSizeStep = 4
    p.minMarkerPerimeterRate = 0.02
    p.maxMarkerPerimeterRate = 4.0
    p.polygonalApproxAccuracyRate = 0.05
    return p


def detect_charuco(gray, board, dictionary, params=None, min_markers=6, min_corners=8):
    """返回 (marker_corners, marker_ids, charuco_corners, charuco_ids) 或 None。"""
    if params is None:
        params = make_detector_params()
    corners, ids, _ = cv2.aruco.detectMarkers(gray, dictionary, parameters=params)
    if ids is None or len(ids) < min_markers:
        return None
    ret, cc, cids = cv2.aruco.interpolateCornersCharuco(corners, ids, gray, board)
    if cc is None or cids is None or ret < min_corners:
        return None
    return corners, ids, cc, cids


def board_pose_from_corners(cc, cids, board, K, D):
    """estimatePoseCharucoBoard -> (T_cam_board, rvec, tvec)。"""
    # OpenCV 4.6 的 Python 绑定要求显式传入 rvec/tvec 作为输出缓冲
    rvec = np.zeros((3, 1), dtype=np.float64)
    tvec = np.zeros((3, 1), dtype=np.float64)
    ok, rvec, tvec = cv2.aruco.estimatePoseCharucoBoard(cc, cids, board, K, D, rvec, tvec)
    if not ok:
        return None, None, None
    R = cv2.Rodrigues(rvec)[0]
    return make_T(R, tvec.ravel()), rvec, tvec


def board_object_points(board) -> np.ndarray:
    """板坐标系下全部棋格角点 (N,3)，z=0，与 charuco id 顺序一致。"""
    pts = board.chessboardCorners
    return np.asarray(pts, dtype=float)
