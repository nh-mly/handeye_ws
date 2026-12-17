#!/usr/bin/env python3
"""MuJoCo 绿色线轴（绿色圆柱）自动抓取。

仅用于 MuJoCo 仿真（ROS_DOMAIN_ID=42；先 source ~/107/songlin/scripts/env.sh）。
场景中物体名为 target_cylinder：中间筒身约 62 mm，顶法兰约 82 mm、底法兰约 94 mm，总高 150 mm。

流程：
  复位物体直立 -> 开爪 -> 到物体正上方 -> 分段下降到抓取点
  -> 沿工具轴向前送 --forward（默认 25 mm，让指面真正包住筒身；实测 30 mm 会偏/滑）
  -> 闭合（仿真里用 --close -0.05 增大夹持力） -> 分段抬升
  -> 读取夹爪是否保持（夹住时约 0.03；空了会到 0 附近）

用法：
  source ~/107/songlin/scripts/env.sh
  cd ~/107/handeye_ws
  export PYTHONPATH="$PWD/src:$PYTHONPATH"

  python3 apps/sim_grasp_cylinder.py                    # dry-run，只算 IK
  python3 apps/sim_grasp_cylinder.py --execute          # 执行（默认会复位物体）
  python3 apps/sim_grasp_cylinder.py --execute --no-reset

说明：
  * MuJoCo 里 gripper 关节量程是 0~0.05，实际开口约等于读数的 2 倍；
    --open 0.05 是全开，闭合用 --close -0.05 是为了让位置执行器产生足够夹持力。
  * 真实机器人上不要使用负的闭合目标；这个脚本只针对当前 MuJoCo 仿真。
  * 默认会先把物体 teleport 回直立初始位（0.445, 0.037, 0.075），
    以便重复实验；--no-reset 保留物体当前位置。
  * 执行时会先到上方，再从 TF 读取当时实际的 TCP 姿态，用这个姿态重新规划下降/前送/抬升，
    这样能复现之前成功时的实际倾角。
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import PoseStamped
from moveit_msgs.srv import GetPositionIK
from mujoco_ros2_control_msgs.msg import FreeJointState
from mujoco_ros2_control_msgs.srv import SetFreeJointState
from sensor_msgs.msg import JointState
from tf2_ros import Buffer, TransformListener
from trajectory_msgs.msg import JointTrajectoryPoint

from handeye import geometry

ARM = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]

# 已验证的抓取姿态（xyzw），来自之前 13° 侧抓位姿
R_APPROACH = np.array([-0.003, 0.777, -0.057, 0.627], dtype=float)

# 从 home 到正上方的已验证关节解；仅在 above 的 IK 失败时作为 IK 种子使用
Q_ABOVE_SEED = np.array([0.255, 1.536, -0.683, 0.590, -0.631, -0.517], dtype=float)


class GraspNode(Node):
    def __init__(self):
        super().__init__("sim_grasp_cylinder")
        self.q = None
        self.qn = None
        self.create_subscription(JointState, "/joint_states", self.on_js, 10)
        self.ik_cli = self.create_client(GetPositionIK, "/compute_ik")
        self.arm_cli = ActionClient(self, FollowJointTrajectory,
                                    "/arm_controller/follow_joint_trajectory")
        self.grip_cli = ActionClient(self, FollowJointTrajectory,
                                     "/gripper_controller/follow_joint_trajectory")
        self.reset_cli = self.create_client(
            SetFreeJointState, "/mujoco_ros2_control_node/set_free_joint_state")
        self.tf = Buffer()
        self.tfl = TransformListener(self.tf, self)

    def on_js(self, msg):
        self.q = np.asarray(msg.position, dtype=float)
        self.qn = list(msg.name)

    def wait(self):
        t0 = time.time()
        while self.q is None and time.time() - t0 < 15:
            rclpy.spin_once(self, timeout_sec=0.1)
        if self.q is None:
            raise SystemExit("没有收到 /joint_states（仿真在跑吗？）")
        if not self.ik_cli.wait_for_service(timeout_sec=10):
            raise SystemExit("没有 /compute_ik 服务")
        if not self.arm_cli.wait_for_server(timeout_sec=10):
            raise SystemExit("没有 /arm_controller/follow_joint_trajectory")
        if not self.grip_cli.wait_for_server(timeout_sec=5):
            raise SystemExit("没有 /gripper_controller/follow_joint_trajectory")
        if not self.reset_cli.wait_for_service(timeout_sec=5):
            raise SystemExit("没有 /mujoco_ros2_control_node/set_free_joint_state")

    def ik(self, T, seed=None):
        req = GetPositionIK.Request()
        r = req.ik_request
        r.group_name = "arm"
        r.ik_link_name = "tcp_link"
        r.avoid_collisions = False
        ps = PoseStamped()
        ps.header.frame_id = "base_link"
        ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = map(float, T[:3, 3])
        q = geometry.quat_xyzw_from_R(T[:3, :3])
        ps.pose.orientation.x, ps.pose.orientation.y = float(q[0]), float(q[1])
        ps.pose.orientation.z, ps.pose.orientation.w = float(q[2]), float(q[3])
        r.pose_stamped = ps
        r.timeout = Duration(seconds=0.5).to_msg()
        js = JointState()
        js.name = self.qn
        if seed is None:
            seed_pos = self.q
        elif isinstance(seed, dict):
            seed_pos = np.array([
                float(seed[n]) if n in seed else float(self.q[self.qn.index(n)])
                for n in self.qn
            ])
        else:
            seed_pos = seed
        js.position = [float(v) for v in seed_pos]
        r.robot_state.joint_state = js
        fut = self.ik_cli.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=3.0)
        res = fut.result()
        if res is None or res.error_code.val != 1:
            return None
        sol = res.solution.joint_state
        return {n: float(v) for n, v in zip(sol.name, sol.position)}

    def _send(self, client, names, qs, durations):
        if not isinstance(qs, list):
            qs = [qs]
            durations = [durations]
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = names
        t = 0.0
        for q, d in zip(qs, durations):
            t += d
            pt = JointTrajectoryPoint()
            pt.positions = [float(v) for v in q]
            pt.time_from_start.sec = int(t)
            pt.time_from_start.nanosec = int((t - int(t)) * 1e9)
            goal.trajectory.points.append(pt)
        fut = client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=5.0)
        gh = fut.result()
        if gh is None or not gh.accepted:
            print("  [x] 轨迹被拒绝")
            return False
        rf = gh.get_result_async()
        rclpy.spin_until_future_complete(self, rf, timeout_sec=t + 10.0)
        return True

    def move_arm(self, q, duration=2.0):
        return self._send(self.arm_cli, ARM, [[q[k] for k in ARM]], [duration])

    def move_arm_points(self, qs, duration=0.8):
        return self._send(self.arm_cli, ARM, [[q[k] for k in ARM] for q in qs],
                          [duration] * len(qs))

    def move_grip(self, pos, duration=1.0):
        return self._send(self.grip_cli, ["gripper"], [[float(pos)]], [duration])

    def read_grip(self, duration=0.6):
        t0 = time.time()
        while time.time() - t0 < duration:
            rclpy.spin_once(self, timeout_sec=0.02)
        if self.qn and "gripper" in self.qn:
            return float(self.q[self.qn.index("gripper")])
        return None

    def reset_object(self, xyz):
        req = SetFreeJointState.Request()
        f = FreeJointState()
        f.name = "target_cylinder"
        f.pose.header.frame_id = "world"
        f.pose.pose.position.x, f.pose.pose.position.y = float(xyz[0]), float(xyz[1])
        f.pose.pose.position.z = float(xyz[2])
        f.pose.pose.orientation.w = 1.0
        f.twist.header.frame_id = "world"
        req.free_joints = [f]
        fut = self.reset_cli.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=5.0)
        res = fut.result()
        if res is None or not res.success:
            print("  [x] 复位物体失败:", res.message if res else "无响应")
            return False
        print("  [ok] 物体已复位到", np.round(xyz, 3).tolist())
        return True

    def get_tcp_orientation(self, timeout=5.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            rclpy.spin_once(self, timeout_sec=0.05)
            try:
                t = self.tf.lookup_transform("base_link", "tcp_link", rclpy.time.Time())
                q = t.transform.rotation
                R = geometry.R_from_quat_xyzw([q.x, q.y, q.z, q.w])
                p = np.array([t.transform.translation.x, t.transform.translation.y,
                              t.transform.translation.z])
                return R, p
            except Exception:
                continue
        raise SystemExit("拿不到 base_link -> tcp_link 的 TF")
    def current_seed(self):
        return {n: float(v) for n, v in zip(self.qn, self.q)}


def descent_zs(above_z, grasp_z):
    """与成功流程一致的下降路点：从上方 2cm 起，每 2cm 一点，最后到抓取点。"""
    zs = []
    z = above_z - 0.02
    while z > grasp_z + 0.02 - 1e-9:
        zs.append(round(z, 6))
        z -= 0.02
    zs.append(float(grasp_z))
    return zs


def lift_zs(adv_z, lift_z):
    """与成功流程一致的抬升路点。"""
    zs = []
    z = max(adv_z + 0.03, 0.10)
    while z < lift_z - 1e-9:
        zs.append(round(z, 6))
        z += 0.02
    zs.append(float(lift_z))
    return zs


def plan_above(node, R, args):
    obj_xy = np.array([args.object_x, args.object_y], dtype=float)
    T_above = geometry.make_T(R, [obj_xy[0], obj_xy[1], args.above_z])
    q_above = node.ik(T_above)
    if q_above is None:
        seed = np.array(node.q, copy=True)
        for i, name in enumerate(node.qn):
            if name in ARM:
                seed[i] = Q_ABOVE_SEED[ARM.index(name)]
        q_above = node.ik(T_above, seed=seed)
    return q_above, T_above


def plan_grasp(node, R, args, seed):
    """计算下降/前送/抬升；R 是实际抓取姿态。seed 为第一段下降的 IK 种子（dict 或 None=当前关节）。"""
    obj_xy = np.array([args.object_x, args.object_y], dtype=float)
    descent = []
    s = seed
    for z in descent_zs(args.above_z, args.grasp_z):
        q = node.ik(geometry.make_T(R, [obj_xy[0], obj_xy[1], float(z)]), seed=s)
        if q is None:
            print(f"IK 失败: descent z={z:.3f}")
            return None
        descent.append(q)
        s = q
    q_grasp = descent[-1]
    T_grasp = geometry.make_T(R, [obj_xy[0], obj_xy[1], args.grasp_z])
    T_adv = geometry.make_T(R, T_grasp[:3, 3] + args.forward * R[:, 2])
    q_adv = node.ik(T_adv, seed=q_grasp)
    if q_adv is None:
        print("IK 失败: advance")
        return None
    lift = []
    s = q_adv
    for z in lift_zs(T_adv[2, 3], args.lift_z):
        q = node.ik(geometry.make_T(R, [T_adv[0, 3], T_adv[1, 3], float(z)]), seed=s)
        if q is None:
            print(f"IK 失败: lift z={z:.3f}")
            return None
        lift.append(q)
        s = q
    return {"descent": descent, "grasp": q_grasp, "advance": q_adv,
            "lift": lift, "T_adv": T_adv,
            "lift_zs": lift_zs(T_adv[2, 3], args.lift_z)}


def print_grasp_plan(plan, R, args, prefix=""):
    print(f"{prefix}前送 {args.forward*1000:.0f} mm 后 TCP: {np.round(plan['T_adv'][:3, 3], 4).tolist()}")
    print(f"{prefix}抬升目标 z: {np.round(plan['lift_zs'], 3).tolist()}")
    for name in ("grasp", "advance"):
        print(f"{prefix}IK {name}: " + ", ".join(f"{k}={plan[name][k]:.3f}" for k in ARM))


def main():
    ap = argparse.ArgumentParser(description="MuJoCo 绿色线轴自动抓取")
    ap.add_argument("--execute", action="store_true", help="执行；不加则只打印 IK 计划")
    ap.add_argument("--no-reset", action="store_true", help="不把物体重置回初始直立位")
    ap.add_argument("--object-x", type=float, default=0.445)
    ap.add_argument("--object-y", type=float, default=0.037)
    ap.add_argument("--object-z", type=float, default=0.075)
    ap.add_argument("--above-z", type=float, default=0.20)
    ap.add_argument("--grasp-z", type=float, default=0.075)
    ap.add_argument("--forward", type=float, default=0.025,
                    help="闭爪前沿工具轴向前送的距离（米）")
    ap.add_argument("--lift-z", type=float, default=0.155)
    ap.add_argument("--open", type=float, default=0.05, help="张开目标（MuJoCo 0~0.05）")
    ap.add_argument("--close", type=float, default=-0.05,
                    help="闭合目标（仿真用负值增大夹持力）")
    ap.add_argument("--hold-min", type=float, default=0.02,
                    help="判定夹住的夹爪读数下限")
    ap.add_argument("--settle", type=float, default=2.0, help="抬升后等待并复检秒数")
    ap.add_argument("--quat", nargs=4, type=float, default=R_APPROACH.tolist(),
                    metavar=("QX", "QY", "QZ", "QW"), help="抓取姿态四元数 xyzw")
    args = ap.parse_args()

    if args.above_z <= args.grasp_z + 0.03:
        raise SystemExit("--above-z 必须比 --grasp-z 高至少 3 cm")
    quat = np.asarray(args.quat, dtype=float)
    quat = quat / np.linalg.norm(quat)
    R0 = geometry.R_from_quat_xyzw(quat)

    rclpy.init()
    node = GraspNode()
    try:
        node.wait()
        q_above, T_above = plan_above(node, R0, args)
        if q_above is None:
            print("IK 失败: above")
            return 2
        preview = plan_grasp(node, R0, args, q_above)
        if preview is None:
            return 2
        print(f"模式: {'execute' if args.execute else 'dry-run'}  复位物体: {not args.no_reset}")
        print(f"物体复位位姿: ({args.object_x:.3f}, {args.object_y:.3f}, {args.object_z:.3f})")
        print(f"抓取姿态四元数: {np.round(quat, 4).tolist()}")
        print(f"上方 TCP: {np.round(T_above[:3, 3], 4).tolist()}")
        print(f"抓取 TCP: ({args.object_x:.4f}, {args.object_y:.4f}, {args.grasp_z:.4f})")
        print(f"夹爪 张开 {args.open} / 闭合 {args.close}；判夹阈值 {args.hold_min}")
        print_grasp_plan(preview, R0, args, prefix="[预览] ")
        if not args.execute:
            print("\n[dry-run] 未发送任何轨迹；加 --execute 才执行")
            return 0

        print("\n--- 执行 ---")
        if not args.no_reset:
            node.reset_object([args.object_x, args.object_y, args.object_z])
        if not node.move_grip(args.open):
            return 2
        print("开度:", round(node.read_grip(0.5) or -1, 3))
        if not node.move_arm(q_above, 2.5):
            return 2
        R_actual, p_above = node.get_tcp_orientation()
        print("上方实际 TCP:", np.round(p_above, 4).tolist())
        # 用目标抓取姿态 R0 规划下降；实际姿态只用于打印（实际姿态偏差会使末段 IK 不可达）
        plan = plan_grasp(node, R0, args, seed=None)
        if plan is None:
            print("上方 IK 失败；未继续")
            return 2
        print_grasp_plan(plan, R0, args, prefix="[实际] ")
        print("上方开度:", round(node.read_grip(0.3) or -1, 3))
        if not node.move_arm_points(plan["descent"], 0.8):
            return 2
        print("下降后开度:", round(node.read_grip(0.5) or -1, 3))
        if not node.move_arm(plan["advance"], 0.8):
            return 2
        print("前送后开度:", round(node.read_grip(0.5) or -1, 3))
        if not node.move_grip(args.close):
            return 2
        gv = node.read_grip(0.8)
        print("闭合后开度:", round(gv if gv is not None else -1, 3))
        if gv is None or gv <= args.hold_min:
            print("未夹住，停止（不抬升）")
            return 2
        if not node.move_arm_points(plan["lift"], 0.6):
            return 2
        gv = node.read_grip(args.settle)
        print("抬升后开度:", round(gv if gv is not None else -1, 3))
        if gv is not None and gv > args.hold_min:
            print("抓取成功，物体保持夹住")
            return 0
        print("抬升后脱落")
        return 2
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
