#!/usr/bin/env python3
"""离线目标估计：在 base_link 下找盒子，输出中心/尺寸/离桌高度。"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from handeye import cloud as cl
from handeye import schema
from handeye.io import load_yaml, save_yaml


def ransac_plane(P, thresh=0.008, iters=500, rng=None):
    rng = rng or np.random.default_rng(0)
    best = (0, None, None)
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        d = -n @ a
        cnt = int(np.sum(np.abs(P @ n + d) < thresh))
        if cnt > best[0]:
            best = (cnt, n, d)
    return best


def largest_cluster(P, voxel=0.015):
    lo = P.min(axis=0)
    idx = np.floor((P - lo) / voxel).astype(int)
    shape = idx.max(axis=0) + 1
    occ = np.zeros(shape, dtype=bool)
    occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    lab, n = ndimage.label(occ, structure=np.ones((3, 3, 3), dtype=int))
    if n == 0:
        return P
    counts = np.bincount(lab.ravel())
    counts[0] = 0
    k = int(np.argmax(counts))
    return P[lab[idx[:, 0], idx[:, 1], idx[:, 2]] == k]


def main() -> int:
    ap = argparse.ArgumentParser(description="base 系下盒子/目标估计")
    ap.add_argument("frame_dir")
    ap.add_argument("--extrinsic", default="results/adopted_handeye.yaml")
    ap.add_argument("--voxel", type=float, default=0.010)
    ap.add_argument("--plane-thresh", type=float, default=0.008)
    ap.add_argument("--roi", default="0.35,0.65,-0.15,0.45,-0.1,0.6",
                    help="x0,x1,y0,y1,z0,z1（base 系，米）")
    ap.add_argument("--pick", type=int, default=1, help="选第几个候选簇（默认最大）")
    ap.add_argument("--roi-px", default="", help="图像 ROI: x0,y0,x1,y1（像素），只看该区域")
    ap.add_argument("--max-radius", type=float, default=0.9,
                    help="只保留离相机光心该半径内的点（米），0 表示不限")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    X = np.asarray(load_yaml(args.extrinsic)["transform"]["matrix_4x4"])
    meta = schema.load(args.frame_dir)
    T = np.asarray(meta["robot"]["T_base_flange"])
    pts = cl.read_pcd(os.path.join(args.frame_dir, "cloud.pcd")).astype(np.float64)
    if args.roi_px:
        K = np.asarray(meta["camera"]["K"], dtype=float).reshape(3, 3)
        w, h = int(meta["camera"]["width"]), int(meta["camera"]["height"])
        u, v, _ = cl.project(pts, K, w, h)
        uu = np.full(len(pts), -1)
        vv = np.full(len(pts), -1)
        # project 只返回落在图像内的点，重建掩码
        keep = np.zeros(len(pts), dtype=bool)
        z = pts[:, 2]
        fu = np.round(K[0, 0] * pts[:, 0] / z + K[0, 2]).astype(int)
        fv = np.round(K[1, 1] * pts[:, 1] / z + K[1, 2]).astype(int)
        x0, y0, x1, y1 = [int(t) for t in args.roi_px.split(",")]
        keep = (fu >= x0) & (fu < x1) & (fv >= y0) & (fv < y1)
        pts = pts[keep]
        if len(pts) < 1000:
            print("[fail] 图像 ROI 内点太少")
            return 2
        print(f"图像 ROI 内 {len(pts)} 点")
    M = T @ X
    P = pts @ M[:3, :3].T + M[:3, 3]

    parts = [float(v) for v in args.roi.split(",")]
    if len(parts) == 4:
        x0, x1, y0, y1 = parts
        z0, z1 = -0.1, 0.6
    elif len(parts) == 6:
        x0, x1, y0, y1, z0, z1 = parts
    else:
        raise SystemExit("--roi 需要 4 个值 (x0,x1,y0,y1) 或 6 个值 (x0,x1,y0,y1,z0,z1)")
    m = (P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1) & (P[:, 2] > z0) & (P[:, 2] < z1)
    P = P[m]
    if args.max_radius > 0:
        cam = M[:3, 3]
        P = P[np.linalg.norm(P - cam, axis=1) < args.max_radius]
    if len(P) < 5000:
        print("[fail] ROI 内点太少，检查 --roi 或外参")
        return 2

    # 桌面 = 最低处附近的水平面
    z_low = np.percentile(P[:, 2], 5)
    seed = P[np.abs(P[:, 2] - z_low) < 0.02]
    cnt, n, d = ransac_plane(seed, args.plane_thresh)
    if n is None or abs(n[2]) < 0.9:
        n = np.array([0.0, 0.0, 1.0])
        d = -z_low
        cnt = len(seed)
    if n[2] < 0:
        n, d = -n, -d
    table = np.abs(P @ n + d) < args.plane_thresh * 2
    table_z = float(np.mean(P[table] @ n + d) and -d)
    table_z = float(-d)
    print(f"桌面: 内点 {int(table.sum())}/{len(P)}  法向 {np.round(n,3)}  高度 {table_z*1000:.1f} mm (base z)")

    obj = P[(P @ n + d) > 0.05]
    if len(obj) < 1000:
        print("[fail] 去掉桌面后点太少")
        return 2

    # 保存 base 系俯视图，方便手选 ROI
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    q = P[(P[:, 2] > -0.3) & (P[:, 2] < 0.8) & (np.abs(P[:, 1]) < 1.5) & (P[:, 0] > 0) & (P[:, 0] < 2)]
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.scatter(q[:, 0], q[:, 1], c=q[:, 2], s=0.3, cmap="turbo")
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.grid(alpha=0.3)
    ax.set_xticks(np.arange(0, 2.01, 0.1))
    ax.set_yticks(np.arange(-1.5, 1.51, 0.1))
    ax.tick_params(labelsize=7)
    ax.set_title("base X-Y (color = z)")
    fig.tight_layout()
    view_path = os.path.join(args.frame_dir, "base_top.png")
    fig.savefig(view_path, dpi=120)
    plt.close(fig)
    print("俯视图:", view_path, "（用它读 x/y 范围，再传 --roi）")

    # 按体素连通分量列出候选项，按大小排序
    lo_all = obj.min(axis=0)
    idx = np.floor((obj - lo_all) / args.voxel).astype(int)
    shape = idx.max(axis=0) + 1
    occ = np.zeros(shape, dtype=bool)
    occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    lab, nlab = ndimage.label(occ, structure=np.ones((3, 3, 3), dtype=int))
    counts = np.bincount(lab.ravel())
    counts[0] = 0
    order = np.argsort(counts)[::-1][:6]
    print("\n候选簇（base 系）：")
    cands = []
    for k in order:
        if counts[k] < 500:
            continue
        mask = lab[idx[:, 0], idx[:, 1], idx[:, 2]] == k
        q = obj[mask]
        lo, hi = q.min(axis=0), q.max(axis=0)
        c = (lo + hi) / 2
        sz = hi - lo
        cands.append((k, q, c, sz, lo, hi))
        print(f"  #{len(cands)}  点 {mask.sum():>6}  中心(mm) {np.round(c*1000,0)}  "
              f"尺寸(mm) {np.round(sz*1000,0)}  高 {((hi[2]-table_z))*1000:.0f}")
    if not cands:
        print("[fail] 没有找到簇")
        return 2
    pick = max(0, min(args.pick - 1, len(cands) - 1))
    k, box, center, size, lo, hi = cands[pick]
    center = (lo + hi) / 2
    size = hi - lo
    print(f"目标点 {len(box)}  中心 (mm): {np.round(center*1000,1)}")
    print(f"尺寸 (mm): {np.round(size*1000,1)}  高度 {((hi[2]-table_z))*1000:.1f} mm")
    out = args.out or os.path.join(args.frame_dir, "target_box.yaml")
    save_yaml(out, {"center_m": center.tolist(), "size_m": size.tolist(),
                    "height_above_table_m": float(hi[2] - table_z),
                    "table": {"normal": n.tolist(), "offset": float(d),
                              "height_m": table_z}})
    print("写入", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
