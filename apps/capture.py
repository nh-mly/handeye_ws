#!/usr/bin/env python3
"""采集一帧配对数据（空格触发）。"""

from __future__ import annotations

import argparse
import os
import select
import sys
import termios
import tty

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import cv2
import rclpy

from handeye.capture import capture_pair
from handeye.config import CaptureConfig, Topics
from handeye.ros_capture import RosCaptureSource, RosColorSource, read_tcp_offset


def main() -> int:
    ap = argparse.ArgumentParser(description="单姿态配对采集（空格触发）")
    ap.add_argument("--out", required=True, help="数据集根目录")
    ap.add_argument("--name", required=True, help="本帧目录名，如 frame_000")
    ap.add_argument("--pose-topic", default=Topics.pose)
    ap.add_argument("--joint-topic", default=Topics.joints)
    ap.add_argument("--cloud-topic", default=Topics.cloud)
    ap.add_argument("--info-topic", default=Topics.info)
    ap.add_argument("--arm-node", default=Topics.arm_node)
    ap.add_argument("--jitter-mm", type=float, default=CaptureConfig.jitter_mm)
    ap.add_argument("--min-coverage", type=float, default=CaptureConfig.min_coverage_pct)
    ap.add_argument("--yes", action="store_true", help="质量不达标也保存")
    ap.add_argument("--show", action="store_true", help="采集后弹窗显示深度预览，按任意键关闭")
    ap.add_argument("--save-color", action="store_true", help="同时保存一张彩色图 color.png")
    args = ap.parse_args()

    tcp = read_tcp_offset(args.arm_node)
    if tcp is None:
        print(f"[fail] 读不到 {args.arm_node} 的 tcp_offset")
        return 2
    if any(abs(v) > 1e-9 for v in tcp):
        print(f"[fail] tcp_offset 不是全 0: {tcp}")
        return 2
    print(f"tcp_offset = {tcp} ✓")

    cfg = CaptureConfig(jitter_mm=args.jitter_mm,
                        min_coverage_pct=args.min_coverage,
                        allow_bad=args.yes)
    topics = Topics(cloud=args.cloud_topic, info=args.info_topic,
                    pose=args.pose_topic, joints=args.joint_topic, arm_node=args.arm_node)

    rclpy.init()
    source = RosColorSource(topics) if args.save_color else RosCaptureSource(topics)
    try:
        if not source.wait_ready(15):
            print("[fail] 相机/机械臂数据未就绪")
            return 3
        out_dir = os.path.join(os.path.abspath(args.out), args.name)

        if sys.stdin.isatty():
            fd = sys.stdin.fileno()
            old = termios.tcgetattr(fd)
            try:
                tty.setcbreak(fd)
                print("摆好姿态 → 按【空格】采集（q 退出）")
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
            input("摆好姿态后按回车采集...")

        meta = capture_pair(source, out_dir, args.name, cfg, tcp)
        if meta and args.save_color and getattr(source, "color", None) is not None:
            img = source.color[3]
            path = os.path.join(out_dir, "color.png")
            cv2.imwrite(path, img)
            grid = img.copy()
            h, w = grid.shape[:2]
            for x in range(0, w, 100):
                cv2.line(grid, (x, 0), (x, h), (0, 255, 0), 1)
                cv2.putText(grid, str(x), (x + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
            for y in range(0, h, 100):
                cv2.line(grid, (0, y), (w, y), (0, 255, 0), 1)
                cv2.putText(grid, str(y), (2, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
            cv2.imwrite(os.path.join(out_dir, "color_grid.png"), grid)
            print("彩色图:", path, "（带网格: color_grid.png）")
        if meta and args.show:
            png = os.path.join(out_dir, "preview_depth.png")
            img = cv2.imread(png)
            if img is not None:
                cv2.imshow(f"capture {args.name}", img)
                print("预览窗口：按任意键关闭")
                cv2.waitKey(0)
                cv2.destroyAllWindows()
        return 0 if meta else 4
    finally:
        source.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
