#!/usr/bin/env python3
"""固定外参的独立姿态验证（物体级）。

对每个采集帧：
  - 用固定外参把点云变到 base（不做任何逐帧修正）；
  - RANSAC 拟合桌面，得到桌面在参考点 (x,y) 处的高度与倾角；
  - 参考物体中心投影到图像取 ROI，拟合大面，得到面尺寸、法向和盒心；
  - 汇总跨姿态的盒心/法向/桌面高度离散度。
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
)

import numpy as np

from handeye import cloud as cl
from handeye import schema
from handeye.io import load_yaml, save_yaml


def _ransac_plane(points: np.ndarray, rng, thresh: float = 0.008,
                  iters: int = 1500, horizontal: bool = False):
    best = (0, None, None)
    for _ in range(iters):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n /= norm
        if horizontal:
            if abs(n[2]) < 0.95:
                continue
            if n[2] < 0:
                n = -n
        d = -n @ a
        cnt = int(np.sum(np.abs(points @ n + d) < thresh))
        if cnt > best[0]:
            best = (cnt, n, d)
    if best[1] is None:
        raise RuntimeError("没有找到平面")
    return best


def measure_frame(frame_dir: str, X: np.ndarray, ref_center: np.ndarray,
                  roi_half: int, thickness: float, rng) -> dict:
    meta = schema.load(frame_dir)
    T = np.asarray(meta["robot"]["T_base_flange"], dtype=float)
    K = np.asarray(meta["camera"]["K"], dtype=float).reshape(3, 3)
    width, height = int(meta["camera"]["width"]), int(meta["camera"]["height"])
    pts = cl.read_pcd(os.path.join(frame_dir, "cloud.pcd")).astype(np.float64)
    M = T @ X
    P = pts @ M[:3, :3].T + M[:3, 3]

    zlow = np.percentile(P[:, 2], 3)
    seed = P[np.abs(P[:, 2] - zlow) < 0.02]
    _, tn, td = _ransac_plane(seed, rng, horizontal=True)
    tx, ty = float(ref_center[0]), float(ref_center[1])
    table_z = -(tn[0] * tx + tn[1] * ty + td) / tn[2]
    table_tilt = np.degrees(np.arccos(abs(tn[2])))

    pc = np.linalg.inv(M) @ np.append(ref_center, 1.0)
    if pc[2] <= 0:
        raise RuntimeError("参考点在相机后方")
    u0 = int(round(K[0, 0] * pc[0] / pc[2] + K[0, 2]))
    v0 = int(round(K[1, 1] * pc[1] / pc[2] + K[1, 2]))
    x0, y0 = max(0, u0 - roi_half), max(0, v0 - roi_half)
    x1, y1 = min(width, u0 + roi_half), min(height, v0 + roi_half)

    z = pts[:, 2]
    fu = np.round(K[0, 0] * pts[:, 0] / z + K[0, 2]).astype(int)
    fv = np.round(K[1, 1] * pts[:, 1] / z + K[1, 2]).astype(int)
    sel = pts[(fu >= x0) & (fu < x1) & (fv >= y0) & (fv < y1)]
    Q = sel @ M[:3, :3].T + M[:3, 3]
    above = Q[(Q @ tn + td) > 0.03]
    if len(above) < 100:
        raise RuntimeError("ROI 内物体点太少")

    cnt, n, d = _ransac_plane(above, rng, horizontal=False)
    face = above[np.abs(above @ n + d) < 0.008]
    cam = M[:3, 3]
    if n @ (cam - face.mean(axis=0)) < 0:
        n = -n
    uax = np.cross(n, [0.0, 0.0, 1.0])
    uax /= np.linalg.norm(uax)
    vax = np.cross(n, uax)
    q = face - face.mean(axis=0)
    eu, ev = q @ uax, q @ vax
    size = np.array([
        np.percentile(eu, 99) - np.percentile(eu, 1),
        np.percentile(ev, 99) - np.percentile(ev, 1),
    ]) * 1000.0
    center = face.mean(axis=0) - n * thickness / 2.0
    return {
        "table_z_mm": float(table_z * 1000.0),
        "table_tilt_deg": float(table_tilt),
        "center_mm": (center * 1000.0).tolist(),
        "size_mm": size.tolist(),
        "normal": n.tolist(),
        "roi_px": [x0, y0, x1, y1],
        "inliers": int(cnt),
    }


def summarize(rows: list[dict], min_face_mm: float) -> dict:
    complete = [r for r in rows if r.get("ok") and min(r["size_mm"]) >= min_face_mm]
    if not complete:
        return {"complete_frames": []}
    centers = np.array([r["center_mm"] for r in complete])
    mean_center = centers.mean(axis=0)
    center_dev = np.linalg.norm(centers - mean_center, axis=1)
    tables = np.array([r["table_z_mm"] for r in complete])
    normals = np.array([r["normal"] for r in complete])
    refn = normals[0]
    normals = np.array([n if n @ refn > 0 else -n for n in normals])
    mean_n = normals.mean(axis=0)
    mean_n /= np.linalg.norm(mean_n)
    normal_dev = np.degrees(np.arccos(np.clip(np.abs(normals @ mean_n), -1.0, 1.0)))
    sizes = np.array([r["size_mm"] for r in complete])
    return {
        "complete_frames": [r["frame"] for r in complete],
        "center_mean_mm": mean_center.tolist(),
        "center_dev_mm": center_dev.tolist(),
        "center_max_dev_mm": float(center_dev.max()),
        "table_z_range_mm": float(tables.max() - tables.min()),
        "table_z_mm": tables.tolist(),
        "normal_dev_deg": normal_dev.tolist(),
        "normal_max_dev_deg": float(normal_dev.max()),
        "size_min_mm": sizes.min(axis=0).tolist(),
        "size_max_mm": sizes.max(axis=0).tolist(),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="固定外参的独立姿态验证（物体级）")
    ap.add_argument("dataset", help="包含若干采集帧的目录")
    ap.add_argument("--extrinsic", default="results/adopted_handeye.yaml")
    ap.add_argument("--reference-center", default="0.412,-0.040,0.069",
                    help="base 系参考点（米），用于选 ROI")
    ap.add_argument("--roi-half", type=int, default=110, help="ROI 半宽（像素）")
    ap.add_argument("--thickness", type=float, default=0.05, help="盒子厚度（米）")
    ap.add_argument("--min-face-mm", type=float, default=130.0,
                    help="面最小边小于此值的帧算不完整（不计入汇总）")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    X = np.asarray(load_yaml(args.extrinsic)["transform"]["matrix_4x4"], dtype=float)
    ref = np.asarray([float(v) for v in args.reference_center.split(",")], dtype=float)
    rng = np.random.default_rng(0)
    rows = []
    for frame_dir in schema.list_captures(args.dataset):
        name = os.path.basename(frame_dir)
        row = {"frame": name, "ok": False}
        try:
            row.update(measure_frame(frame_dir, X, ref, args.roi_half,
                                     args.thickness, rng))
            row["ok"] = True
        except Exception as exc:  # noqa: BLE001
            row["error"] = str(exc)
        rows.append(row)

    summary = summarize(rows, args.min_face_mm)

    print("frame        table(mm)  tilt(deg)  center(mm)              size(mm)          normal")
    for row in rows:
        if row["ok"]:
            print(f"{row['frame']:<12} {row['table_z_mm']:9.1f} {row['table_tilt_deg']:9.2f}  "
                  f"{np.round(row['center_mm'], 1)!s:<22} {np.round(row['size_mm'], 1)!s:<17} "
                  f"{np.round(row['normal'], 3)}")
        else:
            print(f"{row['frame']:<12} FAIL: {row['error']}")
    print(f"完整帧: {summary.get('complete_frames')}")
    if summary.get("complete_frames"):
        print(f"盒心均值 (mm): {np.round(summary['center_mean_mm'], 1)}")
        print(f"盒心跨姿态偏差 (mm): {np.round(summary['center_dev_mm'], 1)}  "
              f"最大 {summary['center_max_dev_mm']:.1f}")
        print(f"桌面高度范围 (mm): {summary['table_z_range_mm']:.1f}  "
              f"{np.round(summary['table_z_mm'], 1)}")
        print(f"法向偏差 (deg): {np.round(summary['normal_dev_deg'], 2)}  "
              f"最大 {summary['normal_max_dev_deg']:.2f}")
        print(f"尺寸范围 (mm): {np.round(summary['size_min_mm'], 1)} ~ "
              f"{np.round(summary['size_max_mm'], 1)}")

    out = args.out or os.path.join(args.dataset, "independent_validation.yaml")
    save_yaml(out, {"extrinsic": os.path.abspath(args.extrinsic),
                    "reference_center_m": ref.tolist(),
                    "frames": rows, "summary": summary})
    print("写入", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
