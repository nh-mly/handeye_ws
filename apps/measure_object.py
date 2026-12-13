#!/usr/bin/env python3
"""通用物体测量：图像 ROI -> base 系包围盒/主方向/离桌高度。"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np

from handeye import cloud as cl
from handeye import schema
from handeye.io import load_yaml, save_yaml


def main() -> int:
    ap = argparse.ArgumentParser(description="通用物体测量（base 系）")
    ap.add_argument("frame_dir")
    ap.add_argument("--extrinsic", default="results/adopted_handeye.yaml")
    ap.add_argument("--roi-px", required=True, help="图像 ROI: x0,y0,x1,y1")
    ap.add_argument("--max-radius", type=float, default=0.7, help="离相机最大距离（米）")
    ap.add_argument("--table-clear", type=float, default=0.02, help="桌面以上多少米算物体")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    X = np.asarray(load_yaml(args.extrinsic)["transform"]["matrix_4x4"])
    meta = schema.load(args.frame_dir)
    T = np.asarray(meta["robot"]["T_base_flange"])
    pts = cl.read_pcd(os.path.join(args.frame_dir, "cloud.pcd")).astype(np.float64)

    K = np.asarray(meta["camera"]["K"], dtype=float).reshape(3, 3)
    x0, y0, x1, y1 = [int(v) for v in args.roi_px.split(",")]
    zc = pts[:, 2]
    fu = np.round(K[0, 0] * pts[:, 0] / zc + K[0, 2]).astype(int)
    fv = np.round(K[1, 1] * pts[:, 1] / zc + K[1, 2]).astype(int)
    pts = pts[(fu >= x0) & (fu < x1) & (fv >= y0) & (fv < y1)]
    if len(pts) < 1000:
        raise SystemExit("ROI 内点太少")
    print(f"ROI 内 {len(pts)} 点")

    M = T @ X
    P_all = pts @ M[:3, :3].T + M[:3, 3]
    cam = M[:3, 3]
    # 桌面用整幅点云估计，避免 ROI 里没有桌面时算错
    zlow = np.percentile(P_all[:, 2], 3)
    seed = P_all[np.abs(P_all[:, 2] - zlow) < 0.02]
    tab = float(np.median(seed[:, 2])) if len(seed) else float(zlow)
    P = P_all
    if args.max_radius > 0:
        P = P[np.linalg.norm(P - cam, axis=1) < args.max_radius]

    obj = P[P[:, 2] > tab + args.table_clear]
    if len(obj) < 500:
        raise SystemExit("去桌面后点太少，检查 ROI / --table-clear")
    lo, hi = obj.min(axis=0), obj.max(axis=0)
    center = (lo + hi) / 2
    size = hi - lo
    print(f"桌面高度 {tab*1000:.0f} mm；物体点 {len(obj)}")
    print(f"包围盒中心 (mm): {np.round(center*1000,1)}")
    print(f"包围盒尺寸 (mm): {np.round(size*1000,1)}")
    print(f"物体顶端离桌 {(hi[2]-tab)*1000:.0f} mm")

    # 主方向（PCA）
    q = obj - center
    w, v = np.linalg.eigh(q.T @ q / len(q))
    order = np.argsort(w)[::-1]
    axes = v[:, order]
    ext = q @ axes
    pca_size = ext.max(0) - ext.min(0)
    print(f"主方向尺寸 (mm): {np.round(pca_size*1000,1)}")
    print(f"最长轴与竖直夹角 {np.degrees(np.arccos(abs(axes[2,0]))):.1f}°")

    out = args.out or os.path.join(args.frame_dir, "measured_object.yaml")
    save_yaml(out, {"table_height_m": tab, "bbox_center_m": center.tolist(),
                    "bbox_size_m": size.tolist(), "height_above_table_m": float(hi[2] - tab),
                    "pca_size_m": pca_size.tolist(), "roi_px": args.roi_px})
    print("写入", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
