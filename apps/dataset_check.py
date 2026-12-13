#!/usr/bin/env python3
"""数据集质量表：逐帧点数/覆盖/抖动/同步/字段校验。"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from handeye import metrics


def main() -> int:
    ap = argparse.ArgumentParser(description="多姿态数据集检查")
    ap.add_argument("root")
    ap.add_argument("--min-points", type=int, default=50000)
    ap.add_argument("--min-coverage", type=float, default=40.0)
    ap.add_argument("--max-jitter", type=float, default=3.0)
    args = ap.parse_args()

    rows = metrics.dataset_table(args.root)
    print(f"{'frame':<12}{'pts':>8}{'cover%':>9}{'jitter':>8}{'fly%':>7}{'sync ms':>9}  status")
    print("-" * 72)
    bad = 0
    for r in rows:
        flags = list(r["problems"])
        if r["points"] < args.min_points:
            flags.append("点少")
        if r["coverage_pct"] < args.min_coverage:
            flags.append("覆盖低")
        if not (r["jitter_mm"] <= args.max_jitter):
            flags.append("抖动大")
        if flags:
            bad += 1
        print(f"{r['name']:<12}{r['points']:>8}{r['coverage_pct']:>9.1f}{r['jitter_mm']:>8.2f}"
              f"{r['flying_pct']:>7.2f}{r['sync_ms']:>9.2f}  {','.join(flags) or 'ok'}")
    print(f"\n共 {len(rows)} 帧，异常 {bad} 帧")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
