#!/usr/bin/env python3
"""实测点云单位与坐标系：把点云投影到深度图，用逐像素比例判断单位。"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np
import rclpy
from sensor_msgs.msg import CameraInfo, Image

from handeye import cloud as cl
from handeye.config import Topics
from handeye.ros_capture import RosCaptureSource


def main() -> int:
    ap = argparse.ArgumentParser(description="点云/深度图单位实测")
    ap.add_argument("--cloud-topic", default=Topics.cloud)
    ap.add_argument("--depth-topic", default="/camera/depth/image_raw")
    ap.add_argument("--info-topic", default=Topics.info)
    args = ap.parse_args()

    rclpy.init()
    source = RosCaptureSource(Topics(cloud=args.cloud_topic, info=args.info_topic))
    depth_msg = {"msg": None}
    source.create_subscription(Image, args.depth_topic, lambda m: depth_msg.update(msg=m), 10)
    try:
        t0 = time.time()
        while (not source.recent_clouds() or source.camera_info() is None
               or depth_msg["msg"] is None) and time.time() - t0 < 15:
            source.spin(0.1)
        if not source.recent_clouds() or depth_msg["msg"] is None:
            print("[fail] 没收到点云/深度图")
            return 2
        info = source.camera_info()
        sample = source.recent_clouds()[-1]
        raw = np.frombuffer(bytes(depth_msg["msg"].data), dtype=np.uint16).reshape(
            depth_msg["msg"].height, depth_msg["msg"].width)
        u, v, z = cl.project(sample.xyz, info.K, info.width, info.height)
        ok = (u < raw.shape[1]) & (v < raw.shape[0])
        u, v, z = u[ok], v[ok], z[ok]
        r = raw[v, u].astype(float)
        keep = r > 0
        ratio = z[keep] / r[keep]
        print(f"点云 frame_id: {sample.frame_id}")
        print(f"深度 frame_id: {depth_msg['msg'].header.frame_id}")
        print(f"z/raw 中位数: {np.median(ratio):.6e} "
              f"(p10 {np.percentile(ratio,10):.3e}, p90 {np.percentile(ratio,90):.3e})")
        for name, s in [("mm", 1e-3), ("0.1mm", 1e-4)]:
            resid = np.abs(z[keep] - r[keep] * s)
            print(f"  假设 raw×{s:g} ({name}): 残差中位 {np.median(resid):.4f} m")
        best = min([("mm", 1e-3), ("0.1mm", 1e-4)], key=lambda s: np.median(np.abs(z[keep] - r[keep] * s[1])))
        print(f"结论: 点云单位=米，深度图单位={best[0]}")
        return 0
    finally:
        source.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
