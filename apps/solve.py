#!/usr/bin/env python3
"""求解手眼外参：ArmGS calibrate + 自洽性验证。"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np

from handeye import armgs_io, geometry, metrics, solver
from handeye.io import load_yaml, save_yaml


def _initial(args) -> np.ndarray | None:
    if args.initial_yaml:
        return np.asarray(load_yaml(args.initial_yaml)["transform"]["matrix_4x4"])
    if args.initial:
        v = [float(x) for x in args.initial.split(",")]
        if len(v) != 6:
            raise SystemExit("--initial 需要 x,y,z,rx,ry,rz")
        from handeye import initial
        rpy_deg = np.degrees(v[3:])
        out = initial.build(v[:3], initial.rotation_from_rpy_deg(*rpy_deg))
        return np.asarray(out["transform"]["matrix_4x4"])
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="手眼外参求解（ArmGS calibrate）")
    ap.add_argument("dataset", help="ArmGS legacy 数据集目录")
    ap.add_argument("--initial-yaml", default="", help="初值 yaml（transform.matrix_4x4）")
    ap.add_argument("--initial", default="", help="x,y,z,rx,ry,rz（米/弧度）")
    ap.add_argument("--trim", type=float, default=0.8)
    ap.add_argument("--max-distance", type=float, default=0.15)
    ap.add_argument("--binary", default=solver.DEFAULT_BIN)
    ap.add_argument("--out", default="", help="结果 yaml 路径")
    ap.add_argument("--validate", action="store_true", help="跑自洽性验证")
    ap.add_argument("--auto-order", action="store_true",
                    help="按点云重叠度自动重排帧（需先给初值），在 <dataset>_auto 下求解")
    args = ap.parse_args()

    X0 = _initial(args)
    dataset = args.dataset
    if args.auto_order:
        if X0 is None:
            raise SystemExit("--auto-order 需要一个初值（--initial-yaml 或 --initial）")
        order, _ = solver.order_by_overlap(dataset, X0)
        dataset = dataset.rstrip("/") + "_auto"
        solver.write_ordered(args.dataset, dataset, order)
        print("自动重排顺序:", [i + 1 for i in order])

    r = solver.run(dataset, X0, trim=args.trim, max_distance_m=args.max_distance,
                   binary=args.binary)
    X = r["matrix"]
    q = geometry.quat_xyzw_from_R(X[:3, :3])
    rpy = np.degrees(geometry.rpy_from_R(X[:3, :3]))
    print(f"rmse={r.get('rmse_m')} matches={r.get('matches')} iterations={r.get('iterations')}")
    print("平移 (m):", np.round(X[:3, 3], 6))
    print("四元数 (xyzw):", np.round(q, 6))
    print("rpy (deg):", np.round(rpy, 2))

    out = {
        "meta": {"type": "eye_in_hand", "source": "ArmGS calibrate (wrist)",
                 "dataset": os.path.abspath(dataset), "trim": args.trim,
                 "max_distance_m": args.max_distance},
        "transform": {"parent": "flange_link", "child": "camera_depth_optical_frame",
                      "matrix_4x4": X.tolist(),
                      "translation_m": [float(v) for v in X[:3, 3]],
                      "quaternion_xyzw": [float(v) for v in q],
                      "rpy_deg": [float(v) for v in rpy]},
        "metrics": {k: v for k, v in r.items() if k != "matrix"},
    }
    if args.validate:
        poses = armgs_io.load_poses(dataset)
        clouds = armgs_io.load_views(dataset, stride=7)
        ev = metrics.evaluate(poses, clouds, X)
        out["metrics"]["self_median_mm"] = ev["overall_median_mm"]
        for row in ev["views"]:
            print(f"  view{row['view']}: 中位 {row['median_mm']:6.2f} mm  p90 {row['p90_mm']:6.2f}  "
                  f"<10mm {row['frac_10mm']*100:3.0f}%")
        print(f"总体中位 {ev['overall_median_mm']:.2f} mm")

    path = args.out or os.path.join(args.dataset, "handeye_result.yaml")
    save_yaml(path, out)
    print("写入", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
