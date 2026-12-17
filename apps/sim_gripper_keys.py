#!/usr/bin/env python3
"""键盘控制仿真夹爪开合。

按键：
  +  o  →   张开 step（默认 5 mm 开口；MuJoCo 关节 0~0.05，开口=2×值）
  -  c  ←   闭合 step
  0         完全闭合
  9  f      全开
  q         退出

只对 MuJoCo 仿真有效（控制器名 /gripper_controller）。
"""

from __future__ import annotations

import argparse
import os
import select
import sys
import termios
import time
import tty

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import rclpy
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectoryPoint

LIMIT = 0.05


class GripperKey(Node):
    def __init__(self):
        super().__init__("gripper_keyboard")
        self.client = ActionClient(
            self, FollowJointTrajectory, "/gripper_controller/follow_joint_trajectory")
        self.pos = 0.0
        self.create_subscription(JointState, "/joint_states", self.on_js, 10)

    def on_js(self, m):
        for n, p in zip(m.name, m.position):
            if n == "gripper":
                self.pos = float(p)

    def send(self, target):
        target = max(0.0, min(LIMIT, float(target)))
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = ["gripper"]
        pt = JointTrajectoryPoint()
        pt.positions = [target]
        pt.time_from_start.sec = 0
        pt.time_from_start.nanosec = 300_000_000
        goal.trajectory.points = [pt]
        fut = self.client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=2.0)
        gh = fut.result()
        if gh is None or not gh.accepted:
            print("  [x] 夹爪动作被拒绝（gripper_controller 在跑吗？）")
            return False
        rf = gh.get_result_async()
        rclpy.spin_until_future_complete(self, rf, timeout_sec=3.0)
        self.pos = target
        return True


def main() -> int:
    ap = argparse.ArgumentParser(description="键盘控制 MuJoCo 夹爪")
    ap.add_argument("--step", type=float, default=0.0025, help="每次按键的关节增量（米；实际开口变化为 2 倍）")
    args = ap.parse_args()

    rclpy.init()
    node = GripperKey()
    if not node.client.wait_for_server(timeout_sec=10):
        print("找不到 /gripper_controller/follow_joint_trajectory")
        node.destroy_node()
        rclpy.shutdown()
        return 2

    print(__doc__)
    print(f"当前开度: {node.pos*2000:.0f} mm")
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
            r, _, _ = select.select([sys.stdin], [], [], 0.05)
            if not r:
                continue
            ch = sys.stdin.read(1)
            if ch in ("q", "Q", "\x03"):
                break
            target = None
            if ch in ("+", "o", "O"):
                target = node.pos + args.step
            elif ch in ("-", "c", "C"):
                target = node.pos - args.step
            elif ch == "0":
                target = 0.0
            elif ch in ("9", "f", "F", " "):
                target = LIMIT
            if target is not None and node.send(target):
                print(f"  -> {node.pos*2000:.0f} mm")
            else:
                print(f"  当前 {node.pos*1000:.0f} mm")
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
