#!/usr/bin/env python3
"""把采集目录转成 ArmGS legacy 数据集（viewN.pcd + RobotPoses.dat）。"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from handeye import armgs_io


def main() -> int:
    ap = argparse.ArgumentParser(description="转 ArmGS legacy 数据集")
    ap.add_argument("root", help="采集数据根目录")
    ap.add_argument("out", help="输出目录（会清空重建）")
    ap.add_argument("frames", nargs="*", help="指定帧名，默认全部")
    ap.add_argument("--max-z", type=float, default=0.0, help="只保留相机系 z 小于该值的点")
    args = ap.parse_args()
    names = armgs_io.write_dataset(args.root, args.out, args.frames or None,
                                  args.max_z or None)
    print(f"写出 {args.out}: {len(names)} 帧")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
