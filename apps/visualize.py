#!/usr/bin/env python3
"""多帧点云叠加图。"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np

from handeye import viz
from handeye.io import load_yaml


def main() -> int:
    ap = argparse.ArgumentParser(description="多帧点云三视图叠加")
    ap.add_argument("dataset")
    ap.add_argument("result")
    ap.add_argument("--out", default="")
    ap.add_argument("--stride", type=int, default=5)
    args = ap.parse_args()
    X = np.asarray(load_yaml(args.result)["transform"]["matrix_4x4"])
    out = args.out or os.path.join(args.dataset, "overlay_views.png")
    viz.overlay(args.dataset, X, out, args.stride)
    print("saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
