"""手工粗初值：把卷尺测量 + 轴向对应转成 T_flange_camera。

只用于给点云配准一个起点（目标 20~50 mm / 10~20°），最终外参由求解器给出。
"""

from __future__ import annotations

import numpy as np

from . import geometry

AXES = {
    "+X": np.array([1.0, 0.0, 0.0]), "-X": np.array([-1.0, 0.0, 0.0]),
    "+Y": np.array([0.0, 1.0, 0.0]), "-Y": np.array([0.0, -1.0, 0.0]),
    "+Z": np.array([0.0, 0.0, 1.0]), "-Z": np.array([0.0, 0.0, -1.0]),
}


def rotation_from_axes(x_axis: str, z_axis: str) -> np.ndarray:
    c_x = AXES[x_axis]
    c_z = AXES[z_axis]
    if abs(np.dot(c_x, c_z)) > 1e-6:
        raise ValueError(f"x 轴 {x_axis} 与 z 轴 {z_axis} 共线")
    c_y = np.cross(c_z, c_x)
    R = np.column_stack([c_x, c_y, c_z])
    assert abs(np.linalg.det(R) - 1.0) < 1e-9
    return R


def rotation_from_rpy_deg(rx: float, ry: float, rz: float) -> np.ndarray:
    rx, ry, rz = np.radians([rx, ry, rz])
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def build(t_mm, R: np.ndarray, child: str = "camera_depth_optical_frame") -> dict:
    """生成与 handeye_result.yaml 同结构的结果字典。"""
    t = np.asarray(t_mm, dtype=float) / 1000.0
    T = geometry.make_T(R, t)
    q = geometry.quat_xyzw_from_R(R)
    rpy = np.degrees(geometry.rpy_from_R(R))
    return {
        "meta": {"type": "manual_initial_guess", "note": "粗测，仅作为配准初值"},
        "transform": {"parent": "flange_link", "child": child,
                      "convention": "T_parent_child: p_parent = R * p_child + t",
                      "matrix_4x4": T.tolist(),
                      "translation_m": [float(v) for v in t],
                      "quaternion_xyzw": [float(v) for v in q],
                      "rpy_deg": [float(v) for v in rpy]},
    }
