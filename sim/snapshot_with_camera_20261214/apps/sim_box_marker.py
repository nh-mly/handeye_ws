#!/usr/bin/env python3
"""把仿真里的盒子发布到 RViz，并加入 MoveIt 的规划场景（碰撞体）。

用法（与仿真同一 ROS_DOMAIN_ID，通常在 env.sh 的 42 域下）：
    python3 apps/sim_box_marker.py
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import rclpy
from geometry_msgs.msg import Pose
from rclpy.node import Node
from visualization_msgs.msg import Marker

BOX_SIZE = (0.153, 0.050, 0.154)
BOX_POS = (0.436, -0.021, 0.077)
# q = (w x y z) = (0.815633, 0, 0, -0.578570) → ROS (x,y,z,w)
BOX_Q = (0.0, 0.0, -0.578570, 0.815633)


class BoxNode(Node):
    def __init__(self, add_planning: bool):
        super().__init__("sim_box_marker")
        self.pub = self.create_publisher(Marker, "/sim/box_marker", 10)
        self.add_planning = add_planning
        self.done = False
        self.create_timer(0.5, self.publish_marker)

    def publish_marker(self):
        m = Marker()
        m.header.frame_id = "base_link"
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = "sim_box"
        m.id = 0
        m.type = Marker.CUBE
        m.action = Marker.ADD
        m.pose.position.x, m.pose.position.y, m.pose.position.z = BOX_POS
        m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = BOX_Q
        m.scale.x, m.scale.y, m.scale.z = BOX_SIZE
        m.color.r, m.color.g, m.color.b, m.color.a = 0.75, 0.55, 0.25, 1.0
        self.pub.publish(m)

        if self.add_planning and not self.done:
            try:
                from moveit_msgs.msg import CollisionObject, PlanningScene
                from moveit_msgs.srv import ApplyPlanningScene
                from shape_msgs.msg import SolidPrimitive
                if not hasattr(self, "client"):
                    self.client = self.create_client(ApplyPlanningScene, "/apply_planning_scene")
                    self.get_logger().info("等待 /apply_planning_scene ...")
                if self.client.service_is_ready():
                    req = ApplyPlanningScene.Request()
                    sc = PlanningScene(is_diff=True)
                    obj = CollisionObject()
                    obj.id = "sim_target_box"
                    obj.header.frame_id = "base_link"
                    shape = SolidPrimitive()
                    shape.type = SolidPrimitive.BOX
                    shape.dimensions = list(BOX_SIZE)
                    obj.primitives.append(shape)
                    p = Pose()
                    p.position.x, p.position.y, p.position.z = BOX_POS
                    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = BOX_Q
                    obj.primitive_poses.append(p)
                    obj.operation = CollisionObject.ADD
                    sc.world.collision_objects.append(obj)
                    req.scene = sc
                    self.client.call_async(req)
                    self.done = True
                    self.get_logger().info("盒子已加入规划场景")
            except Exception as exc:  # noqa: BLE001
                self.get_logger().warn(f"规划场景加入失败: {exc}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-planning", action="store_true", help="只发 Marker，不加规划场景")
    args = ap.parse_args()
    # 仿真用 sim time；marker 时间戳必须来自 /clock，否则 RViz 里不显示
    rclpy.init(args=['--ros-args', '-p', 'use_sim_time:=true'])
    node = BoxNode(not args.no_planning)
    print("已发布 /sim/box_marker（RViz 里 Add → Marker → Topic /sim/box_marker）")
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
