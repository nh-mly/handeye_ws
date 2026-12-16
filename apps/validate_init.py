#!/usr/bin/env python3
"""初值敏感性验证：在基准初值上施加 ±平移 / ±旋转小扰动，重解并比较结果。

度量的是优化器对初值的敏感度，不是外参的绝对精度。
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
)

import numpy as np

from handeye import metrics, optimization, solver
from handeye.io import save_yaml
from solve import _initial


def _unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def run_init_sensitivity(dataset: str, initial: np.ndarray, work_dir: str, *,
                         multiscale: bool = True, trim: float = 0.8,
                         max_distance_m: float = 0.15, binary: str = solver.DEFAULT_BIN,
                         translation_mm: float = 20.0, rotation_deg: float = 5.0,
                         t_axis=(1.0, 1.0, 0.5), r_axis=(0.5, -0.5, 0.7)) -> dict:
    initial = np.asarray(initial, dtype=float)
    step_t = np.zeros(6)
    step_t[3:] = _unit(t_axis) * translation_mm * 1e-3
    step_r = np.zeros(6)
    step_r[:3] = _unit(r_axis) * np.radians(rotation_deg)

    cases = [
        ("base", np.zeros(6)),
        ("+translation", step_t),
        ("-translation", -step_t),
        ("+rotation", step_r),
        ("-rotation", -step_r),
    ]

    os.makedirs(work_dir, exist_ok=True)
    rows = []
    for name, step in cases:
        X0 = optimization.apply_increment(initial, step)
        row = {"name": name, "ok": False, "step": step.tolist()}
        try:
            if multiscale:
                r = solver.run_multiscale(dataset_dir=dataset,
                                          work_dir=os.path.join(work_dir, name),
                                          initial=X0, binary=binary)
            else:
                r = solver.run(dataset, X0, trim=trim, max_distance_m=max_distance_m,
                               binary=binary)
            X = np.asarray(r["matrix"], dtype=float)
            row.update({"ok": True, "matrix": X.tolist(),
                        "rmse_m": r.get("rmse_m"),
                        "iterations": r.get("iterations")})
        except Exception as exc:  # noqa: BLE001
            row["error"] = str(exc)
        rows.append(row)

    base = next((r for r in rows if r["ok"] and r["name"] == "base"), None)
    if base is not None:
        X_ref = np.asarray(base["matrix"])
        for row in rows:
            if row["ok"]:
                row.update(metrics.transform_difference(X_ref, np.asarray(row["matrix"])))

    return {"dataset": os.path.abspath(dataset), "multiscale": multiscale,
            "translation_mm": translation_mm, "rotation_deg": rotation_deg,
            "initial": initial.tolist(), "rows": rows}


def main() -> int:
    ap = argparse.ArgumentParser(description="初值敏感性验证")
    ap.add_argument("dataset", help="已排序的 ArmGS 数据集")
    ap.add_argument("--initial-yaml", default="")
    ap.add_argument("--initial", default="")
    ap.add_argument("--work-dir", default="")
    ap.add_argument("--multiscale", action="store_true", help="用多尺度流程")
    ap.add_argument("--trim", type=float, default=0.8)
    ap.add_argument("--max-distance", type=float, default=0.15)
    ap.add_argument("--binary", default=solver.DEFAULT_BIN)
    ap.add_argument("--translation-mm", type=float, default=20.0)
    ap.add_argument("--rotation-deg", type=float, default=5.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    X0 = _initial(args)
    if X0 is None:
        raise SystemExit("初值敏感性验证需要基准初值（--initial-yaml 或 --initial）")
    work_dir = args.work_dir or args.dataset.rstrip("/") + "_init_sensitivity"

    result = run_init_sensitivity(
        args.dataset, X0, work_dir, multiscale=args.multiscale, trim=args.trim,
        max_distance_m=args.max_distance, binary=args.binary,
        translation_mm=args.translation_mm, rotation_deg=args.rotation_deg)

    print("扰动      状态  平移差(mm)  旋转差(deg)   rmse")
    for row in result["rows"]:
        if row["ok"]:
            dt = row.get("translation_mm")
            dr = row.get("rotation_deg")
            dt_s = f"{dt:10.2f}" if dt is not None else f"{'-':>10}"
            dr_s = f"{dr:10.3f}" if dr is not None else f"{'-':>10}"
            print(f"{row['name']:<11} ok    {dt_s}  {dr_s}  {row.get('rmse_m')}")
        else:
            print(f"{row['name']:<11} FAIL  {row.get('error')}")

    out = args.out or os.path.join(work_dir, "init_sensitivity.yaml")
    save_yaml(out, result)
    print("写入", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
