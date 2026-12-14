#!/usr/bin/env python3
"""离线抓取位姿：正面接近竖直圆柱，输出抓取/预抓取/法兰位姿。

只做计算与 RViz 可视化，不发任何运动指令。
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np

from handeye import geometry
from handeye.io import load_yaml, save_yaml


def pose_matrix(xyz, R):
    return geometry.make_T(R, np.asarray(xyz, dtype=float))


def main() -> int:
    ap = argparse.ArgumentParser(description="离线抓取位姿（不动机器人）")
    ap.add_argument("--center", nargs=3, type=float, required=True, metavar=("X", "Y", "Z"),
                    help="物体轴心（base 系，米）")
    ap.add_argument("--diameter", type=float, default=0.094, help="物体直径（米）")
    ap.add_argument("--height", type=float, default=0.150, help="物体高度（米）")
    ap.add_argument("--grasp-z", type=float, default=0.0,
                    help="抓取高度（base 系，米）；0 表示取中心高度")
    ap.add_argument("--tcp", type=float, default=0.1425, help="法兰→夹持点沿 +Z（米）")
    ap.add_argument("--pregrasp", type=float, default=0.10, help="预抓取退距（米）")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    c = np.asarray(args.center, dtype=float)
    gz = args.grasp_z if args.grasp_z > 0 else c[2]
    tcp_point = np.array([c[0], c[1], gz])

    # 正面接近：Z_flange = +X_base（水平指向物体），X_flange = +Z_base（上）
    Z = np.array([1.0, 0.0, 0.0])
    X = np.array([0.0, 0.0, 1.0])
    Y = np.cross(Z, X)
    R = np.column_stack([X, Y, Z])

    T_base_tcp = pose_matrix(tcp_point, R)
    T_base_flange = T_base_tcp @ geometry.make_T(np.eye(3), np.array([0, 0, -args.tcp]))
    T_base_pre = T_base_flange @ geometry.make_T(np.eye(3), np.array([0, 0, -args.pregrasp]))

    def show(name, T):
        q = geometry.quat_xyzw_from_R(T[:3, :3])
        print(f"{name}:")
        print(f"  位置 (mm): {np.round(T[:3,3]*1000,1)}")
        print(f"  四元数: {np.round(q,6)}")

    print(f"物体中心 (mm): {np.round(c*1000,1)}  直径 {args.diameter*1000:.0f} mm  高 {args.height*1000:.0f} mm")
    print(f"抓取高度 (mm): {gz*1000:.0f}   TCP 偏移 {args.tcp*1000:.1f} mm\n")
    show("抓取点 TCP", T_base_tcp)
    show("预抓取 TCP", T_base_tcp @ geometry.make_T(np.eye(3), np.array([0, 0, -args.pregrasp])))
    show("抓取时法兰", T_base_flange)
    show("预抓取时法兰", T_base_pre)

    qf = geometry.quat_xyzw_from_R(T_base_flange[:3, :3])
    print("\nRViz 查看（另开终端）：")
    print(f"  ros2 run tf2_ros static_transform_publisher --x {T_base_flange[0,3]:.4f} "
          f"--y {T_base_flange[1,3]:.4f} --z {T_base_flange[2,3]:.4f} "
          f"--qx {qf[0]:.6f} --qy {qf[1]:.6f} --qz {qf[2]:.6f} --qw {qf[3]:.6f} "
          "--frame-id base_link --child-frame-id grasp_flange")

    out = args.out or "grasp_pose.yaml"
    save_yaml(out, {
        "object": {"center_m": c.tolist(), "diameter_m": args.diameter,
                   "height_m": args.height},
        "grasp_tcp": {"matrix": T_base_tcp.tolist(),
                      "quaternion": geometry.quat_xyzw_from_R(T_base_tcp[:3,:3]).tolist()},
        "grasp_flange": {"matrix": T_base_flange.tolist(),
                         "quaternion": qf.tolist()},
        "pregrasp_flange": {"matrix": T_base_pre.tolist()},
        "tcp_offset_m": args.tcp,
    })
    print("\n写入", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
