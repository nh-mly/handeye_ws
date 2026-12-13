#!/usr/bin/env python3
"""固定外参下的多帧重合检查（不做任何逐帧修正）。"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np

from handeye import metrics, schema, viz
from handeye.io import load_yaml


def main() -> int:
    ap = argparse.ArgumentParser(description="固定外参多帧重合检查")
    ap.add_argument("dataset")
    ap.add_argument("--extrinsic", default="results/adopted_handeye.yaml")
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    X = np.asarray(load_yaml(args.extrinsic)["transform"]["matrix_4x4"])
    dirs = schema.list_captures(args.dataset)
    if len(dirs) < 2:
        raise SystemExit("至少需要 2 帧")

    clouds, poses = [], []
    from handeye import cloud as cl
    for d in dirs:
        meta = schema.load(d)
        T = np.asarray(meta["robot"]["T_base_flange"])
        M = T @ X
        p = cl.read_pcd(os.path.join(d, "cloud.pcd")).astype(np.float64)[:: args.stride]
        clouds.append(p @ M[:3, :3].T + M[:3, 3])
        poses.append(T)

    print(f"{'pair':<16}{'median(mm)':>12}{'p80(mm)':>10}{'<10mm':>8}")
    for i in range(len(clouds)):
        for j in range(i + 1, len(clouds)):
            s = metrics.nn_stats(clouds[i], clouds[j])
            print(f"{os.path.basename(dirs[i])}-{os.path.basename(dirs[j]) :<3}"
                  f"{s['median_mm']:>12.2f}{s['p90_mm']:>10.2f}{s['frac_10mm']*100:>7.0f}%")
    out = args.out or os.path.join(args.dataset, "overlay_fixed.png")
    viz.overlay(args.dataset, X, out)
    print("叠加图:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
