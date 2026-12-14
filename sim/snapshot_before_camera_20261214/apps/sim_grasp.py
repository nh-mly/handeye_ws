#!/usr/bin/env python3
"""MuJoCo 仿真抓取：用物体位姿 + MoveIt IK 生成轨迹，经 arm_controller 执行。

--dry-run  只算 IK、打印关节角，不发轨迹
--execute  真的发轨迹与夹爪命令（仅仿真！）
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np
import rclpy
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import PoseStamped
from moveit_msgs.srv import GetPositionIK
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.duration import Duration
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectoryPoint

from handeye import geometry
from handeye.io import load_yaml


class SimGrasp(Node):
    def __init__(self, pose_yaml):
        super().__init__("sim_grasp")
        d = load_yaml(pose_yaml)
        self.T_tcp = np.asarray(d["grasp"]["T_base_tcp"])
        self.T_flange = np.asarray(d["grasp"]["T_base_flange"])
        self.T_pre = np.asarray(d["grasp"]["T_base_pregrasp"])
        self.tcp_off = float(d["grasp"]["tcp_offset_m"])
        self.jaw = float(d["grasp"]["jaw_m"])
        self.T_pre_tcp = self.T_pre @ geometry.make_T(np.eye(3), np.array([0, 0, self.tcp_off]))
        self.T_lift = self.T_tcp.copy()
        self.T_lift[2, 3] += 0.08

        self.ik_client = self.create_client(GetPositionIK, "/compute_ik")
        self.arm = ActionClient(self, FollowJointTrajectory, "/arm_controller/follow_joint_trajectory")
        self.grip = ActionClient(self, FollowJointTrajectory, "/gripper_controller/follow_joint_trajectory")
        self.q = None
        self.q_names = None
        self.create_subscription(JointState, "/joint_states", self.on_js, 10)

    def on_js(self, m):
        self.q = np.asarray(m.position, dtype=float)
        self.q_names = list(m.name)

    def wait(self, timeout=20):
        t0 = time.time()
        while self.q is None and time.time() - t0 < timeout:
            rclpy.spin_once(self, timeout_sec=0.1)
        if self.q is None:
            raise SystemExit("没有 /joint_states")
        print("当前关节:", dict(zip(self.q_names, np.round(self.q, 3))))
        print("arm action 就绪:", self.arm.wait_for_server(timeout_sec=10),
              " gripper:", self.grip.wait_for_server(timeout_sec=5),
              " ik:", self.ik_client.wait_for_service(timeout_sec=10))

    def ik(self, T):
        req = GetPositionIK.Request()
        r = req.ik_request
        r.group_name = "arm"
        r.ik_link_name = "tcp_link"
        r.avoid_collisions = False
        ps = PoseStamped()
        ps.header.frame_id = "base_link"
        ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = map(float, T[:3, 3])
        q = geometry.quat_xyzw_from_R(T[:3, :3])
        ps.pose.orientation.x, ps.pose.orientation.y, ps.pose.orientation.z, ps.pose.orientation.w = map(float, q)
        r.pose_stamped = ps
        r.timeout = Duration(seconds=0.2).to_msg()
        if self.q is not None:
            js = JointState()
            js.name = self.q_names
            js.position = [float(v) for v in self.q]
            r.robot_state.joint_state = js
        fut = self.ik_client.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=5.0)
        res = fut.result()
        if res is None or res.error_code.val != 1:
            return None
        js = res.solution.joint_state
        return {n: float(p) for n, p in zip(js.name, js.position)}

    def send(self, client, names, positions, duration):
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = names
        pt = JointTrajectoryPoint()
        pt.positions = [float(v) for v in positions]
        pt.time_from_start.sec = int(duration)
        pt.time_from_start.nanosec = int((duration - int(duration)) * 1e9)
        goal.trajectory.points = [pt]
        fut = client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=5.0)
        gh = fut.result()
        if gh is None or not gh.accepted:
            print("  轨迹被拒绝")
            return False
        rf = gh.get_result_async()
        rclpy.spin_until_future_complete(self, rf, timeout_sec=duration + 10)
        return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose", default="data/box_new/box_000/object_pose.yaml")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--gripper-open", type=float, default=0.08)
    ap.add_argument("--gripper-close", type=float, default=0.02)
    args = ap.parse_args()

    rclpy.init()
    node = SimGrasp(args.pose)
    try:
        node.wait()
        arm_names = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
        cur = [float(node.q[node.q_names.index(n)]) for n in arm_names]

        print("\n--- IK ---")
        q_pre = node.ik(node.T_pre_tcp)
        q_grasp = node.ik(node.T_tcp)
        q_lift = node.ik(node.T_lift)
        for name, q in (("pre-grasp", q_pre), ("grasp", q_grasp), ("lift", q_lift)):
            if q is None:
                print(f"{name}: IK 失败")
                return 2
            print(f"{name}: " + ", ".join(f"{k}={v:.3f}" for k, v in q.items()))

        if not args.execute:
            print("\n[dry-run] 未发送任何轨迹；加 --execute 才执行")
            return 0

        print("\n--- 执行 ---")
        # 1) 张开夹爪
        node.send(node.grip, ["gripper"], [args.gripper_open], 1.0)
        # 2) 到预抓取
        node.send(node.arm, arm_names, [q_pre[n] for n in arm_names], 2.5)
        time.sleep(0.5)
        # 3) 下降到抓取点
        node.send(node.arm, arm_names, [q_grasp[n] for n in arm_names], 2.0)
        time.sleep(0.5)
        # 4) 闭合夹爪
        node.send(node.grip, ["gripper"], [args.gripper_close], 1.0)
        time.sleep(0.5)
        # 5) 抬起
        node.send(node.arm, arm_names, [q_lift[n] for n in arm_names], 2.0)
        print("执行完成")
        return 0
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
