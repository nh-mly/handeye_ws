#!/usr/bin/env python3
"""留一帧重解验证：每次去掉一帧，用同一初值重解，与全量结果比较。

注意：它衡量的是"稳定性 / 单帧影响"，不是外参的绝对精度。
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np

from handeye import armgs_io, metrics, solver
from handeye.io import save_yaml
from solve import _initial


def run_loo(dataset: str, initial: np.ndarray, work_dir: str, *, mode: str = "wrist",
            trim: float = 0.8, max_distance_m: float = 0.15,
            binary: str = solver.DEFAULT_BIN, limit: int | None = None) -> dict:
    poses = armgs_io.load_poses(dataset)
    n = len(poses)
    if n < 4:
        raise ValueError("至少需要 4 帧才能做留一验证")

    full = solver.run(dataset, initial, mode=mode, trim=trim,
                      max_distance_m=max_distance_m, binary=binary)
    X_ref = np.asarray(full["matrix"], dtype=float)

    os.makedirs(work_dir, exist_ok=True)
    rows = []
    indices = range(n) if limit is None else range(min(limit, n))
    for i in indices:
        order = [j for j in range(n) if j != i]
        subset = os.path.join(work_dir, f"without_{i + 1:02d}")
        solver.write_ordered(dataset, subset, order)
        row = {"removed": i + 1, "ok": False}
        try:
            r = solver.run(subset, initial, mode=mode, trim=trim,
                           max_distance_m=max_distance_m, binary=binary)
            X = np.asarray(r["matrix"], dtype=float)
            row.update(metrics.transform_difference(X_ref, X))
            row.update({
                "ok": True,
                "rmse_m": r.get("rmse_m"),
                "matches": r.get("matches"),
                "condition": r.get("condition"),
                "iterations": r.get("iterations"),
                "matrix": X.tolist(),
            })
        except Exception as exc:  # 例如删帧后相邻帧不重叠：不中止，记为失败
            row["error"] = str(exc)
        rows.append(row)

    return {
        "reference": X_ref.tolist(),
        "reference_rmse_m": full.get("rmse_m"),
        "frames": n,
        "rows": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="留一帧重解验证")
    ap.add_argument("dataset", help="已按重叠度排好序的 ArmGS 数据集")
    ap.add_argument("--initial-yaml", default="", help="初值 yaml")
    ap.add_argument("--initial", default="", help="x,y,z,rx,ry,rz（米/弧度）")
    ap.add_argument("--work-dir", default="", help="中间数据集目录（默认 <dataset>_loo）")
    ap.add_argument("--limit", type=int, default=0, help="只验证前 N 帧（0=全部）")
    ap.add_argument("--trim", type=float, default=0.8)
    ap.add_argument("--max-distance", type=float, default=0.15)
    ap.add_argument("--mode", default="wrist")
    ap.add_argument("--binary", default=solver.DEFAULT_BIN)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    X0 = _initial(args)
    if X0 is None:
        raise SystemExit("留一验证需要初值（--initial-yaml 或 --initial）")
    work_dir = args.work_dir or args.dataset.rstrip("/") + "_loo"

    result = run_loo(args.dataset, X0, work_dir, mode=args.mode, trim=args.trim,
                     max_distance_m=args.max_distance, binary=args.binary,
                     limit=args.limit or None)

    print(f"全量参考 rmse={result['reference_rmse_m']}")
    print("去掉帧  平移差(mm)  旋转差(deg)     rmse  状态")
    for row in result["rows"]:
        if row["ok"]:
            print(f"  {row['removed']:3d}   {row['translation_mm']:10.2f}  "
                  f"{row['rotation_deg']:10.3f}  {row['rmse_m']:>8}  ok")
        else:
            print(f"  {row['removed']:3d}   {'-':>10}  {'-':>10}  {'-':>8}  "
                  f"{row['error']}")
    ok = [row for row in result["rows"] if row["ok"]]
    if ok:
        print(f"平移差 中位 {np.median([r['translation_mm'] for r in ok]):.2f} mm  "
              f"最大 {max(r['translation_mm'] for r in ok):.2f} mm")
        print(f"旋转差 中位 {np.median([r['rotation_deg'] for r in ok]):.3f}°  "
              f"最大 {max(r['rotation_deg'] for r in ok):.3f}°")

    out = args.out or os.path.join(work_dir, "loo_result.yaml")
    save_yaml(out, result)
    print("写入", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
