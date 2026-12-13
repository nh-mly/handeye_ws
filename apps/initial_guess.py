#!/usr/bin/env python3
"""手工粗初值 → initial_F_C.yaml。"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np

from handeye import initial
from handeye.initial import AXES
from handeye.io import save_yaml


def main() -> int:
    ap = argparse.ArgumentParser(description="手工初值：卷尺测量 + 轴向对应")
    ap.add_argument("--t", nargs=3, type=float, required=True, metavar=("X", "Y", "Z"),
                    help="相机光心在法兰系下的坐标，单位 mm")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--rpy", nargs=3, type=float, metavar=("R", "P", "Y"), help="度，extrinsic XYZ")
    g.add_argument("--x-axis", choices=list(AXES), help="相机 +X（图像向右）对应的法兰轴")
    ap.add_argument("--z-axis", choices=list(AXES), default="+Z")
    ap.add_argument("--out", default="initial_F_C.yaml")
    args = ap.parse_args()

    R = (initial.rotation_from_rpy_deg(*args.rpy) if args.rpy is not None
         else initial.rotation_from_axes(args.x_axis, args.z_axis))
    out = initial.build(args.t, R)
    save_yaml(args.out, out)
    T = np.asarray(out["transform"]["matrix_4x4"])
    q = out["transform"]["quaternion_xyzw"]
    print(f"写入 {args.out}")
    print("平移 (m):", np.round(T[:3, 3], 4))
    print("四元数 (xyzw):", np.round(q, 6))
    print("相机轴在法兰系中的方向（矩阵列）:")
    for name, col in zip("XYZ", R.T):
        print(f"  camera +{name}: [{col[0]:+.3f} {col[1]:+.3f} {col[2]:+.3f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
