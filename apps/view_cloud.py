#!/usr/bin/env python3
"""单帧 3D 点云渲染（不需要显示器也能出图）。"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import matplotlib
matplotlib.use("Agg" if "--show" not in sys.argv else "TkAgg")
import matplotlib.pyplot as plt
import numpy as np

from handeye import cloud as cl


def main() -> int:
    ap = argparse.ArgumentParser(description="单帧点云 3D 渲染")
    ap.add_argument("frame_dir")
    ap.add_argument("--file", default="cloud.pcd")
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--out", default="")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--max-z", type=float, default=0.8, help="只画相机系 z 小于该值的点（0 表示全部）")
    ap.add_argument("--elev", type=float, default=25)
    ap.add_argument("--azim", type=float, default=-60)
    args = ap.parse_args()

    pts = cl.read_pcd(os.path.join(args.frame_dir, args.file)).astype(float)
    if args.max_z > 0:
        pts = pts[pts[:, 2] < args.max_z]
    pts = pts[::args.stride]
    out = args.out or os.path.join(args.frame_dir, "cloud_render.png")
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=pts[:, 2], s=0.3,
                    cmap="turbo", linewidths=0)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.view_init(elev=args.elev, azim=args.azim)
    ax.set_box_aspect((np.ptp(pts[:, 0]), np.ptp(pts[:, 1]), np.ptp(pts[:, 2])))
    fig.colorbar(sc, ax=ax, shrink=0.6, label="Z (m)")
    ax.set_title(os.path.basename(args.frame_dir.rstrip("/")))
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print("saved", out)
    if args.show:
        plt.show()
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
