#!/usr/bin/env python3
"""场景体检：覆盖率、时间噪声、跳变率、飞点、距离分段。"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np
import rclpy

from handeye import scene
from handeye.config import SceneConfig, Topics
from handeye.io import save_yaml
from handeye.ros_capture import RosCaptureSource


def main() -> int:
    ap = argparse.ArgumentParser(description="标定场景/工作距离体检")
    ap.add_argument("--frames", type=int, default=SceneConfig.frames)
    ap.add_argument("--roi", default="", help="固定平面 ROI: x0,y0,x1,y1")
    ap.add_argument("--max-range", type=float, default=SceneConfig.max_range_m)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    out = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                                   "scene_checks", datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)

    cfg = SceneConfig(frames=args.frames, max_range_m=args.max_range)
    rclpy.init()
    source = RosCaptureSource(Topics())
    try:
        if not source.wait_ready(15):
            print("[fail] 相机未就绪")
            return 2
        clouds, batch = scene.collect_scene(source, cfg)
        info = source.camera_info()
        m = scene.scene_metrics(clouds, info.K, info.width, info.height, cfg)
        poses = [p for p in source.pose_samples()
                 if batch[0].mono <= p.mono <= batch[-1].mono]
        motion = 0.0
        if len(poses) > 5:
            ps = np.array([p.p for p in poses])
            motion = float(np.max(np.linalg.norm(ps - np.median(ps, axis=0), axis=1))) * 1000

        roi = m["roi"]
        if args.roi:
            x0, y0, x1, y1 = [int(v) for v in args.roi.split(",")]
            box = np.zeros_like(roi)
            box[max(0, y0):y1, max(0, x0):x1] = True
            roi = roi & box

        print(f"帧数 {len(clouds)}  分辨率 {info.width}x{info.height}  frame={info.frame_id}")
        print(f"采集期间法兰最大偏移 {motion:.2f} mm" +
              ("  ✓ 静止" if motion <= cfg.max_motion_mm else "  ⚠ 相机在动，数字不可信"))
        print(f"覆盖率 {m['coverage_pct']:.1f}%  深度中位 {m['z_median_m']:.3f} m "
              f"(p5~p95 {m['z_p5_m']:.3f}~{m['z_p95_m']:.3f})")
        print(f"稳定 ROI {roi.sum()} px  MAD {m['mad_median_mm']:.2f} mm (p95 {m['mad_p95_mm']:.2f})  "
              f"std {m['std_median_mm']:.2f} mm  跳变率 {m['jump_rate']*100:.2f}%  "
              f"飞点 {m['flying_ratio']*100:.2f}%")
        for b in m["bands"]:
            print(f"  {b['band']} m: {b['pixels']:>7} px  std中位 {b['std_median_mm']:5.2f} mm  "
                  f"p95 {b['std_p95_mm']:6.2f} mm")
        scene.save_previews(out, m, info.width, info.height)
        save_yaml(os.path.join(out, "scene_report.yaml"),
                  {k: v for k, v in m.items() if k not in ("stack", "roi", "jitter")}
                  | {"motion_mm": motion})
        print(f"预览与报告: {out}")
        return 0
    finally:
        source.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
