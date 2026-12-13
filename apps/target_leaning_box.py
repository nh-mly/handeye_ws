#!/usr/bin/env python3
"""斜靠盒子的目标估计：拟合可见大面 + 按厚度推算盒心。"""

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
    ap = argparse.ArgumentParser(description="斜靠盒子：面拟合 + 盒心")
    ap.add_argument("frame_dir")
    ap.add_argument("--extrinsic", default="results/adopted_handeye.yaml")
    ap.add_argument("--roi-px", default="", help="图像 ROI: x0,y0,x1,y1")
    ap.add_argument("--thickness", type=float, default=0.05, help="盒子厚度（米）")
    ap.add_argument("--face-thresh", type=float, default=0.008)
    ap.add_argument("--auto", action="store_true",
                    help="自动找 15x15 cm 左右的平面，不需要 --roi-px")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    X = np.asarray(load_yaml(args.extrinsic)["transform"]["matrix_4x4"])
    meta = schema.load(args.frame_dir)
    T = np.asarray(meta["robot"]["T_base_flange"])
    pts = cl.read_pcd(os.path.join(args.frame_dir, "cloud.pcd")).astype(np.float64)
    if args.roi_px:
        K = np.asarray(meta["camera"]["K"], dtype=float).reshape(3, 3)
        x0, y0, x1, y1 = [int(v) for v in args.roi_px.split(",")]
        z = pts[:, 2]
        fu = np.round(K[0, 0] * pts[:, 0] / z + K[0, 2]).astype(int)
        fv = np.round(K[1, 1] * pts[:, 1] / z + K[1, 2]).astype(int)
        pts = pts[(fu >= x0) & (fu < x1) & (fv >= y0) & (fv < y1)]
    M = T @ X
    P = pts @ M[:3, :3].T + M[:3, 3]
    cam = M[:3, 3]

    # 桌面
    zlow = np.percentile(P[:, 2], 5)
    tab = np.median(P[np.abs(P[:, 2] - zlow) < 0.015, 2])
    cand = P[P[:, 2] > tab + 0.03]

    rng = np.random.default_rng(0)
    best = (0, None, None)
    for _ in range(3000 if args.auto else 1500):
        a, b, c = cand[rng.choice(len(cand), 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        d = -n @ a
        m = np.abs(cand @ n + d) < args.face_thresh
        cnt = int(m.sum())
        if args.auto:
            if cnt < 2000:
                continue
            q = cand[m] - cand[m].mean(axis=0)
            u = np.cross(n, [0, 0, 1])
            if np.linalg.norm(u) < 1e-6:
                continue
            u /= np.linalg.norm(u)
            v = np.cross(n, u)
            w = np.percentile(q @ u, 99) - np.percentile(q @ u, 1)
            h = np.percentile(q @ v, 99) - np.percentile(q @ v, 1)
            if not (0.12 < w < 0.20 and 0.12 < h < 0.20):
                continue
            score = cnt - 2000 * (abs(w - 0.153) + abs(h - 0.154)) / 0.03
        else:
            score = cnt
        if score > best[0]:
            best = (score, n, d)
    if best[1] is None:
        raise SystemExit("没有找到 15x15 cm 左右的平面，改用 --roi-px 指定区域")
    cnt, n, d = best[0], best[1], best[2]
    # 用全部点重新取内点，避免桌面以上的 3 cm 空缺把盒子下沿切掉
    face = P[np.abs(P @ n + d) < args.face_thresh]
    cnt = int(len(face))
    if n @ (cam - face.mean(axis=0)) < 0:
        n, d = -n, -d

    # 面内二维尺寸
    u = np.cross(n, [0, 0, 1]); u /= np.linalg.norm(u)
    v = np.cross(n, u)
    q = face - face.mean(axis=0)
    eu, ev = q @ u, q @ v
    # 面内取最大连通块，去掉相邻面共享棱的窄条
    from scipy import ndimage as ndi
    cell = 0.01
    iu = np.floor((eu - eu.min()) / cell).astype(int)
    iv = np.floor((ev - ev.min()) / cell).astype(int)
    occ = np.zeros((iu.max() + 1, iv.max() + 1), dtype=bool)
    occ[iu, iv] = True
    lab, nlab = ndi.label(occ, structure=np.ones((3, 3), dtype=int))
    if nlab > 1:
        counts = np.bincount(lab.ravel()); counts[0] = 0
        k = int(np.argmax(counts))
        keep = lab[iu, iv] == k
        eu, ev = eu[keep], ev[keep]
    size = (float(np.percentile(eu, 99) - np.percentile(eu, 1)),
            float(np.percentile(ev, 99) - np.percentile(ev, 1)))
    center_face = face.mean(axis=0)
    center_box = center_face - n * args.thickness / 2

    tilt = np.degrees(np.arccos(abs(n @ np.array([0, 0, 1]))))
    print(f"桌面高度 {tab*1000:.0f} mm，可见面内点 {cnt}")
    print(f"面法向 {np.round(n,3)}  与竖直夹角 {tilt:.1f}°")
    print(f"面尺寸 {np.round(np.array(size)*1000,1)} mm")
    print(f"面心 (mm) {np.round(center_face*1000,1)}  盒心 (mm) {np.round(center_box*1000,1)}")
    print(f"盒心离桌高度 {(center_box[2]-tab)*1000:.0f} mm")

    out = args.out or os.path.join(args.frame_dir, "target_leaning_box.yaml")
    save_yaml(out, {"face_center_m": center_face.tolist(), "box_center_m": center_box.tolist(),
                    "normal": n.tolist(), "face_size_m": [float(v) for v in size],
                    "tilt_deg": float(tilt), "thickness_m": args.thickness,
                    "table_height_m": float(tab)})
    print("写入", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
