#!/usr/bin/env python3
"""固定外参的独立姿态验证（物体级）。

box 模式：拟合盒子的平面，给出盒心/面尺寸/法向；
cylinder 模式：用圆拟合求竖直圆柱的轴心，给出轴心/直径/高度。

固定外参把点云变到 base（不做任何逐帧修正），只用当前帧的机器人位姿。
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
)

import cv2
import numpy as np
from scipy.spatial import cKDTree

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


def _circle_fit(xy: np.ndarray):
    """Kasa 代数圆拟合，返回 (cx, cy, r)。"""
    A = np.column_stack([2.0 * xy[:, 0], 2.0 * xy[:, 1], np.ones(len(xy))])
    b = xy[:, 0] ** 2 + xy[:, 1] ** 2
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy, c = sol
    r = np.sqrt(max(c + cx * cx + cy * cy, 0.0))
    return float(cx), float(cy), float(r)


def _robust_circle(xy: np.ndarray, thresh: float = 0.008, iters: int = 5):
    mask = np.ones(len(xy), dtype=bool)
    cx = cy = r = 0.0
    for _ in range(iters):
        cx, cy, r = _circle_fit(xy[mask])
        d = np.sqrt((xy[:, 0] - cx) ** 2 + (xy[:, 1] - cy) ** 2)
        new_mask = np.abs(d - r) < thresh
        if new_mask.sum() < 50:
            break
        if np.array_equal(new_mask, mask):
            break
        mask = new_mask
    return cx, cy, r, mask


def _table_plane(P: np.ndarray, rng, thresh: float = 0.008,
                  iters: int = 600):
    """在 z≈0 附近找桌面平面；避免视角里远处地面拉低最低分位。"""
    cand = P[(P[:, 2] > -0.2) & (P[:, 2] < 0.2)]
    if len(cand) < 100:
        cand = P
    best = (0, None, None)
    for _ in range(iters):
        a, b, c = cand[rng.choice(len(cand), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n /= norm
        if abs(n[2]) < 0.95:
            continue
        if n[2] < 0:
            n = -n
        d = -n @ a
        cnt = int(np.sum(np.abs(cand @ n + d) < thresh))
        if cnt > best[0]:
            best = (cnt, n, d)
    if best[1] is None:
        raise RuntimeError("没有找到桌面")
    return best


def measure_box(frame_dir: str, X: np.ndarray, ref_center: np.ndarray,
                roi_half: int, thickness: float, rng) -> dict:
    meta = schema.load(frame_dir)
    T = np.asarray(meta["robot"]["T_base_flange"], dtype=float)
    K = np.asarray(meta["camera"]["K"], dtype=float).reshape(3, 3)
    width, height = int(meta["camera"]["width"]), int(meta["camera"]["height"])
    pts = cl.read_pcd(os.path.join(frame_dir, "cloud.pcd")).astype(np.float64)
    M = T @ X
    P = pts @ M[:3, :3].T + M[:3, 3]

    _, tn, td = _table_plane(P, rng)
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


def measure_cylinder(frame_dir: str, X: np.ndarray, ref_center: np.ndarray,
                     radius_m: float, rng, green_mask: bool = False) -> dict:
    meta = schema.load(frame_dir)
    T = np.asarray(meta["robot"]["T_base_flange"], dtype=float)
    K = np.asarray(meta["camera"]["K"], dtype=float).reshape(3, 3)
    pts = cl.read_pcd(os.path.join(frame_dir, "cloud.pcd")).astype(np.float64)
    M = T @ X
    P = pts @ M[:3, :3].T + M[:3, 3]

    _, tn, td = _table_plane(P, rng)
    tx, ty = float(ref_center[0]), float(ref_center[1])
    table_z = -(tn[0] * tx + tn[1] * ty + td) / tn[2]
    table_tilt = np.degrees(np.arccos(abs(tn[2])))

    if green_mask:
        img_path = os.path.join(frame_dir, "color.png")
        if not os.path.exists(img_path):
            raise RuntimeError("缺少 color.png（采集时加 --save-color）")
        hsv = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2HSV)
        green = ((hsv[:, :, 0] > 30) & (hsv[:, :, 0] < 50) &
                 (hsv[:, :, 1] > 80) & (hsv[:, :, 2] > 80))
        zc = pts[:, 2]
        fu = np.round(K[0, 0] * pts[:, 0] / zc + K[0, 2]).astype(int)
        fv = np.round(K[1, 1] * pts[:, 1] / zc + K[1, 2]).astype(int)
        hh, ww = green.shape
        ok_px = (fu >= 0) & (fu < ww) & (fv >= 0) & (fv < hh)
        picked = np.zeros(len(pts), dtype=bool)
        picked[ok_px] = green[fv[ok_px], fu[ok_px]]
        sel = P[picked & (np.linalg.norm(pts, axis=1) < 0.6)]
        sel = sel[(sel @ tn + td) > 0.005]
    else:
        dxy = np.linalg.norm(P[:, :2] - ref_center[:2], axis=1)
        above = P @ tn + td
        sel = P[(dxy < radius_m) & (above > 0.02) & (above < 0.25)]
    if len(sel) < 500:
        raise RuntimeError("ROI 内物体点太少")
    h = sel @ tn + td
    top = float(np.percentile(h, 99.5))
    band = sel[(h > 0.03) & (h < top - 0.02)]
    if len(band) < 200:
        raise RuntimeError("圆柱中段点太少，可能被遮挡/出画")
    cx, cy, r, _ = _robust_circle(band[:, :2])
    height = top
    tz = -(tn[0] * cx + tn[1] * cy + td) / tn[2]
    z_mid = float(tz + height / 2.0)
    return {
        "table_z_mm": float(tz * 1000.0),
        "table_tilt_deg": float(table_tilt),
        "center_mm": [cx * 1000.0, cy * 1000.0, z_mid * 1000.0],
        "diameter_mm": float(2.0 * r * 1000.0),
        "height_mm": float(height * 1000.0),
        "points": int(len(sel)),
        "roi": [tx, ty, radius_m],
        "_points": sel[::2],
    }


def summarize_box(rows: list[dict], min_face_mm: float) -> dict:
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


def _pair_overlap(clouds: list[np.ndarray]) -> dict:
    medians, p80s, fracs = [], [], []
    for i in range(len(clouds)):
        for j in range(i + 1, len(clouds)):
            d, _ = cKDTree(clouds[j]).query(clouds[i], k=1)
            medians.append(float(np.median(d)) * 1000.0)
            p80s.append(float(np.percentile(d, 80)) * 1000.0)
            fracs.append(float(np.mean(d < 0.01)) * 100.0)
    if not medians:
        return {}
    return {
        "pairs": len(medians),
        "median_mm": [min(medians), float(np.median(medians)), max(medians)],
        "p80_mm": [min(p80s), float(np.median(p80s)), max(p80s)],
        "frac_lt10mm_pct": [min(fracs), float(np.median(fracs))],
    }


def summarize_cylinder(rows: list[dict], min_height_mm: float = 50.0,
                       max_height_mm: float = 250.0) -> dict:
    complete = [r for r in rows if r.get("ok")
                and min_height_mm <= r["height_mm"] <= max_height_mm]
    if not complete:
        return {"complete_frames": []}
    centers = np.array([r["center_mm"] for r in complete])
    mean_center = centers.mean(axis=0)
    center_dev = np.linalg.norm(centers - mean_center, axis=1)
    tables = np.array([r["table_z_mm"] for r in complete])
    diameters = np.array([r["diameter_mm"] for r in complete])
    heights = np.array([r["height_mm"] for r in complete])
    return {
        "complete_frames": [r["frame"] for r in complete],
        "center_mean_mm": mean_center.tolist(),
        "center_dev_mm": center_dev.tolist(),
        "center_max_dev_mm": float(center_dev.max()),
        "table_z_range_mm": float(tables.max() - tables.min()),
        "table_z_mm": tables.tolist(),
        "diameter_range_mm": [float(diameters.min()), float(diameters.max())],
        "height_range_mm": [float(heights.min()), float(heights.max())],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="固定外参的独立姿态验证（物体级）")
    ap.add_argument("dataset", help="包含若干采集帧的目录")
    ap.add_argument("--extrinsic", default="results/adopted_handeye.yaml")
    ap.add_argument("--mode", choices=("box", "cylinder"), default="box")
    ap.add_argument("--reference-center", default="",
                    help="base 系参考点（米）；cylinder 模式必填，box 模式默认盒子位置")
    ap.add_argument("--roi-half", type=int, default=110, help="box 模式图像 ROI 半宽（像素）")
    ap.add_argument("--thickness", type=float, default=0.05, help="box 模式盒子厚度（米）")
    ap.add_argument("--min-face-mm", type=float, default=130.0,
                    help="box 模式面最小边小于此值的帧算不完整")
    ap.add_argument("--roi-radius", type=float, default=0.10,
                    help="cylinder 模式水平 ROI 半径（米）")
    ap.add_argument("--green-mask", action="store_true",
                    help="cylinder 模式：用 color.png 的绿色掩膜选点（适合绿色圆柱）")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    X = np.asarray(load_yaml(args.extrinsic)["transform"]["matrix_4x4"], dtype=float)
    if args.reference_center:
        ref = np.asarray([float(v) for v in args.reference_center.split(",")], dtype=float)
    elif args.mode == "box":
        ref = np.asarray([0.412, -0.040, 0.069], dtype=float)
        print("使用默认盒子参考中心；若盒子移动过请传 --reference-center")
    elif args.green_mask:
        ref = np.zeros(3, dtype=float)
    else:
        raise SystemExit(
            "cylinder 模式需要 --reference-center x,y,z（base 系轴心大致位置），"
            "或加 --green-mask 用颜色分割")

    rng = np.random.default_rng(0)
    rows = []
    obj_clouds = []
    for frame_dir in schema.list_captures(args.dataset):
        name = os.path.basename(frame_dir)
        row = {"frame": name, "ok": False}
        try:
            if args.mode == "box":
                row.update(measure_box(frame_dir, X, ref, args.roi_half,
                                       args.thickness, rng))
            else:
                row.update(measure_cylinder(frame_dir, X, ref, args.roi_radius, rng,
                                            green_mask=args.green_mask))
            row["ok"] = True
            if args.mode == "cylinder":
                pts = row.pop("_points", None)
                if pts is not None:
                    obj_clouds.append(pts)
        except Exception as exc:  # noqa: BLE001
            row["error"] = str(exc)
        rows.append(row)

    if args.mode == "box":
        summary = summarize_box(rows, args.min_face_mm)
    else:
        summary = summarize_cylinder(rows)
        overlap = _pair_overlap(obj_clouds)
        if overlap:
            summary["object_overlap"] = overlap

    if args.mode == "box":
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
    else:
        print("frame        table(mm)  tilt(deg)  center(mm)              diameter(mm)  height(mm)  points")
        for row in rows:
            if row["ok"]:
                print(f"{row['frame']:<12} {row['table_z_mm']:9.1f} {row['table_tilt_deg']:9.2f}  "
                      f"{np.round(row['center_mm'], 1)!s:<22} {row['diameter_mm']:12.1f} "
                      f"{row['height_mm']:10.1f} {row['points']:7d}")
            else:
                print(f"{row['frame']:<12} FAIL: {row['error']}")
        print(f"完整帧: {summary.get('complete_frames')}")
        if summary.get("complete_frames"):
            print(f"轴心均值 (mm): {np.round(summary['center_mean_mm'], 1)}")
            print(f"轴心跨姿态偏差 (mm): {np.round(summary['center_dev_mm'], 1)}  "
                  f"最大 {summary['center_max_dev_mm']:.1f}")
            print(f"桌面高度范围 (mm): {summary['table_z_range_mm']:.1f}  "
                  f"{np.round(summary['table_z_mm'], 1)}")
            print(f"直径范围 (mm): {np.round(summary['diameter_range_mm'], 1)}  "
                  f"高度范围 (mm): {np.round(summary['height_range_mm'], 1)}")
            ov = summary.get("object_overlap")
            if ov:
                print(f"物体点云两两 NN（{ov['pairs']} 对）中位 mm 最小/中位/最大: "
                      f"{np.round(ov['median_mm'], 2)}")
                print(f"p80 mm 最小/中位/最大: {np.round(ov['p80_mm'], 2)}；"
                      f"<10mm 比例% 最小/中位: {np.round(ov['frac_lt10mm_pct'], 1)}")

    out = args.out or os.path.join(args.dataset, "independent_validation.yaml")
    save_yaml(out, {"mode": args.mode, "extrinsic": os.path.abspath(args.extrinsic),
                    "reference_center_m": ref.tolist(),
                    "frames": rows, "summary": summary})
    print("写入", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
