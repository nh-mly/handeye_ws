#!/usr/bin/env python3
"""ChArUco 参考数据采集：彩色图 + 法兰位姿（空格触发）。"""

from __future__ import annotations

import argparse
import os
import select
import sys
import termios
import time
import tty

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import cv2
import numpy as np
import rclpy

from handeye import geometry, schema
from handeye.config import Topics
from handeye.ros_capture import RosColorSource


def wait_stable(source, window=0.5, max_deg=0.05, timeout=30.0) -> float:
    t0 = time.monotonic()
    since = None
    while time.monotonic() - t0 < timeout:
        source.spin(0.05)
        if source.joints_stable(window, np.radians(max_deg)):
            since = since or time.monotonic()
            if time.monotonic() - since >= window:
                return time.monotonic() - since
        else:
            since = None
    return 0.0


def main() -> int:
    ap = argparse.ArgumentParser(description="ChArUco 多姿态采集")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--pose-topic", default=Topics.pose)
    ap.add_argument("--joint-topic", default=Topics.joints)
    ap.add_argument("--arm-node", default=Topics.arm_node)
    ap.add_argument("--color-topic", default="/camera/color/image_raw")
    ap.add_argument("--color-info-topic", default="/camera/color/camera_info")
    args = ap.parse_args()

    topics = Topics(pose=args.pose_topic, joints=args.joint_topic, arm_node=args.arm_node)
    rclpy.init()
    source = RosColorSource(topics, args.color_topic, args.color_info_topic)
    try:
        if not source.wait_color(20):
            print("[fail] 彩色图/内参/位姿未就绪")
            return 2
        if sys.stdin.isatty():
            fd = sys.stdin.fileno()
            old = termios.tcgetattr(fd)
            try:
                tty.setcbreak(fd)
                print("摆好姿态（板完整入画、无运动模糊）→ 按【空格】采集（q 退出）")
                while True:
                    source.spin(0.02)
                    r, _, _ = select.select([sys.stdin], [], [], 0.02)
                    if not r:
                        continue
                    ch = sys.stdin.read(1)
                    if ch in (" ", "\n", "\r"):
                        break
                    if ch.lower() == "q":
                        return 0
            finally:
                termios.tcsetattr(fd, termios.TCSADRAIN, old)
        else:
            input("摆好姿态后按回车...")

        stable_s = wait_stable(source)
        t_end = time.monotonic() + 0.3
        while time.monotonic() < t_end:
            source.spin(0.02)

        info = source.color_info
        mono, wall, stamp, bgr = source.color
        pose, match = source.pose(stamp, mono)
        T = pose.matrix()
        q = geometry.quat_xyzw_from_R(T[:3, :3])

        out_dir = os.path.join(os.path.abspath(args.out), args.name)
        os.makedirs(out_dir, exist_ok=True)
        cv2.imwrite(os.path.join(out_dir, "color.png"), bgr)
        meta = schema.build_meta(
            name=args.name,
            camera={"topic": info.topic, "frame_id": info.frame_id,
                    "width": info.width, "height": info.height,
                    "K": [float(v) for v in info.K.ravel()],
                    "D": [float(v) for v in info.D],
                    "distortion_model": info.distortion_model,
                    "stamp": stamp, "arrival_wall": wall},
            robot={"stamp": pose.stamp, "arrival_wall": pose.wall,
                   "T_base_flange": T.tolist(), "position_m": pose.p.tolist(),
                   "quaternion_xyzw": q.tolist(), "tcp_offset": [0.0] * 6},
            timing={"stamp_delta_s": float(stamp - pose.stamp),
                    "arrival_delta_ms": float((mono - pose.mono) * 1000),
                    "stable_duration_s": float(stable_s), "pose_match": match},
            quality={"image": "color.png"},
            files={"color": "color.png"},
        )
        schema.save(out_dir, meta)
        print(f"[ok] {out_dir}  stamp={stamp:.3f}  Δt={(stamp-pose.stamp)*1000:+.1f} ms  "
              f"stable={stable_s:.2f}s")
        return 0
    finally:
        source.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
