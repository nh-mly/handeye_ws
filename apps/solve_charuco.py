#!/usr/bin/env python3
"""ChArUco 多姿态求解：AX=XB 求 T_flange_camera_color，并输出一致性指标。"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import cv2
import numpy as np

from handeye import charuco, geometry, schema
from handeye.io import load_yaml, save_yaml


def load_observations(root, board, dictionary, params, min_corners):
    obs = []
    for d in schema.list_captures(root):
        meta = schema.load(d)
        img = cv2.imread(os.path.join(d, "color.png"), cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"[warn] 缺图: {d}")
            continue
        det = charuco.detect(img, board, dictionary, params, min_corners=min_corners)
        if det is None:
            print(f"[warn] 检测失败: {os.path.basename(d)}")
            continue
        K = np.asarray(meta["camera"]["K"], dtype=float).reshape(3, 3)
        D = np.asarray(meta["camera"]["D"], dtype=float).reshape(-1)
        bp = charuco.board_pose(det[0], det[1], board, K, D)
        if bp is None:
            print(f"[warn] 位姿估计失败: {os.path.basename(d)}")
            continue
        obs.append({"name": os.path.basename(d),
                    "image": img,
                    "T_base_flange": np.asarray(meta["robot"]["T_base_flange"], dtype=float),
                    "T_cam_board": bp[0], "rms_px": bp[1]})
    return obs


def main() -> int:
    ap = argparse.ArgumentParser(description="ChArUco 手眼标定（参考基准）")
    ap.add_argument("dataset")
    ap.add_argument("--min-corners", type=int, default=12)
    ap.add_argument("--holdout", action="store_true", help="留最后一帧做外推验证")
    ap.add_argument("--compare", default="", help="点云结果 yaml，用于对比")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    board, dictionary, spec = charuco.make_board()
    params = charuco.detector_params()
    obs = load_observations(args.dataset, board, dictionary, params, args.min_corners)
    print(f"有效姿态 {len(obs)}")
    if len(obs) < 6:
        print("[fail] 少于 6 帧，结果不可靠")
        return 2

    solve_set = obs[:-1] if args.holdout else obs
    r = charuco.solve(solve_set)
    X = r["X"]
    q = geometry.quat_xyzw_from_R(X[:3, :3])
    rpy = np.degrees(geometry.rpy_from_R(X[:3, :3]))

    print(f"\n{'frame':<12}{'rms_px':>8}{'board_dev_mm':>14}{'board_dev_deg':>15}")
    for i, o in enumerate(solve_set):
        print(f"{o['name']:<12}{o['rms_px']:>8.3f}{r['dev_t_mm'][i]:>14.3f}{r['dev_r_deg'][i]:>15.3f}")
    print(f"\n板位置偏差: 中位 {np.mean(r['dev_t_mm']):.2f} mm, 最大 {np.max(r['dev_t_mm']):.2f} mm")
    print(f"板姿态偏差: 中位 {np.mean(r['dev_r_deg']):.3f}°, 最大 {np.max(r['dev_r_deg']):.3f}°")
    print(f"平移 (m): {np.round(X[:3,3], 6)}")
    print(f"四元数: {np.round(q, 6)}   rpy: {np.round(rpy, 2)}")

    out = {
        "meta": {"type": "eye_in_hand_charuco", "dataset": os.path.abspath(args.dataset),
                 "n_poses": len(solve_set), "board": spec},
        "transform": {"parent": "flange_link", "child": "camera_color_optical_frame",
                      "matrix_4x4": X.tolist(),
                      "translation_m": [float(v) for v in X[:3, 3]],
                      "quaternion_xyzw": [float(v) for v in q],
                      "rpy_deg": [float(v) for v in rpy]},
        "metrics": {"board_dev_translation_mm_mean": float(np.mean(r["dev_t_mm"])),
                    "board_dev_translation_mm_max": float(np.max(r["dev_t_mm"])),
                    "board_dev_rotation_deg_max": float(np.max(r["dev_r_deg"])),
                    "reproj_px_mean": float(np.mean([o["rms_px"] for o in solve_set]))},
    }

    if args.holdout:
        last = obs[-1]
        T_bb = r["T_base_board"]
        p_mean = np.array([T[:3, 3] for T in T_bb]).mean(axis=0)
        R_mean = geometry.mean_rotation([T[:3, :3] for T in T_bb])
        pred = last["T_base_flange"] @ X @ last["T_cam_board"]
        dt = np.linalg.norm(pred[:3, 3] - p_mean) * 1000
        dr = geometry.rotation_angle_deg(R_mean.T @ pred[:3, :3])
        print(f"\n留出 {last['name']}: 板位置误差 {dt:.2f} mm, 姿态误差 {dr:.3f}°")
        out["metrics"].update({"holdout_frame": last["name"],
                               "holdout_translation_mm": float(dt),
                               "holdout_rotation_deg": float(dr)})

    if args.compare:
        other = load_yaml(args.compare)["transform"]["matrix_4x4"]
        other = np.asarray(other, dtype=float)
        dt = np.linalg.norm(X[:3, 3] - other[:3, 3]) * 1000
        dr = geometry.rotation_angle_deg(other[:3, :3].T @ X[:3, :3])
        print(f"\n与点云结果对比: 平移差 {dt:.2f} mm, 旋转差 {dr:.2f}°")
        print("（点云结果是深度系；两系平移 0、旋转 0.12°，对比时忽略）")
        out["metrics"].update({"vs_pointcloud_translation_mm": float(dt),
                               "vs_pointcloud_rotation_deg": float(dr)})

    path = args.out or os.path.join(args.dataset, "charuco_result.yaml")
    save_yaml(path, out)
    print("\n写入", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
