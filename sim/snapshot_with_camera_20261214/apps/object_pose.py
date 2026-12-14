#!/usr/bin/env python3
"""物体位姿（OBB）+ 抓取计划 + RViz 可视化。

流程：点云 → base → 去桌面 → 目标点 → 2D OBB（minAreaRect）+ 高度
      → T_base_object / T_base_grasp / 预抓取
只计算与发布 Marker/TF，不发任何运动指令。
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import cv2
import numpy as np

from handeye import cloud as cl
from handeye import geometry, schema
from handeye.io import load_yaml, save_yaml


def obb_from_points(obj: np.ndarray, table_z: float):
    rect = cv2.minAreaRect(obj[:, :2].astype(np.float32))
    corners = cv2.boxPoints(rect).astype(np.float64)
    e1 = corners[1] - corners[0]
    e2 = corners[2] - corners[1]
    l1, l2 = np.linalg.norm(e1), np.linalg.norm(e2)
    if l1 >= l2:
        X = np.r_[e1 / l1, 0.0]; Y = np.r_[e2 / l2, 0.0]
    else:
        X = np.r_[e2 / l2, 0.0]; Y = np.r_[e1 / l1, 0.0]
    Z = np.array([0.0, 0.0, 1.0])
    if np.dot(np.cross(X, Y), Z) < 0:
        Y = -Y
    center_xy = corners.mean(axis=0)
    zmin, zmax = float(obj[:, 2].min()), float(obj[:, 2].max())
    center = np.array([center_xy[0], center_xy[1], (zmin + zmax) / 2])
    size = np.array([max(l1, l2), min(l1, l2), zmax - zmin])
    R = np.column_stack([X, Y, Z])
    return geometry.make_T(R, center), size, zmax


def main() -> int:
    ap = argparse.ArgumentParser(description="物体 OBB 位姿 + 抓取计划 + RViz Marker")
    ap.add_argument("frame_dir")
    ap.add_argument("--extrinsic", default="results/adopted_handeye.yaml")
    ap.add_argument("--roi-px", required=True, help="图像 ROI: x0,y0,x1,y1")
    ap.add_argument("--max-radius", type=float, default=0.4)
    ap.add_argument("--table-clear", type=float, default=0.02)
    ap.add_argument("--tcp", type=float, default=0.1425, help="法兰→夹持中心（米）")
    ap.add_argument("--pregrasp", type=float, default=0.08)
    ap.add_argument("--jaw-margin", type=float, default=0.01)
    ap.add_argument("--grasp-depth", type=float, default=0.03, help="抓取点在顶面下多少米")
    ap.add_argument("--out", default="")
    ap.add_argument("--publish", action="store_true", help="发布 Marker/TF 到 RViz")
    args = ap.parse_args()

    X = np.asarray(load_yaml(args.extrinsic)["transform"]["matrix_4x4"])
    meta = schema.load(args.frame_dir)
    T = np.asarray(meta["robot"]["T_base_flange"])
    pts = cl.read_pcd(os.path.join(args.frame_dir, "cloud.pcd")).astype(np.float64)

    K = np.asarray(meta["camera"]["K"], dtype=float).reshape(3, 3)
    x0, y0, x1, y1 = [int(v) for v in args.roi_px.split(",")]
    zc = pts[:, 2]
    fu = np.round(K[0, 0] * pts[:, 0] / zc + K[0, 2]).astype(int)
    fv = np.round(K[1, 1] * pts[:, 1] / zc + K[1, 2]).astype(int)
    pts = pts[(fu >= x0) & (fu < x1) & (fv >= y0) & (fv < y1)]

    M = T @ X
    P = pts @ M[:3, :3].T + M[:3, 3]
    P = P[np.linalg.norm(P - M[:3, 3], axis=1) < args.max_radius]

    zlow = np.percentile(P[:, 2], 3)
    seed = P[np.abs(P[:, 2] - zlow) < 0.02]
    table_z = float(np.median(seed[:, 2]))
    obj = P[P[:, 2] > table_z + args.table_clear]
    if len(obj) < 500:
        raise SystemExit("目标点太少，检查 ROI")
    print(f"ROI {len(pts)} 点，目标 {len(obj)} 点，桌面 z={table_z*1000:.0f} mm")

    T_obj, size, top = obb_from_points(obj, table_z)
    R = T_obj[:3, :3]
    yaw = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    print(f"物体中心 (mm): {np.round(T_obj[:3,3]*1000,1)}")
    print(f"OBB 尺寸 (mm): {np.round(size*1000,1)}  (X 长, Y 短, Z 高)")
    print(f"朝向 yaw: {yaw:.1f}°   顶面离桌: {(top-table_z)*1000:.0f} mm")

    # ---- 顶部抓取：夹爪 Y = 短边方向，接近方向竖直向下
    short_axis = R[:, 1]
    Zf = np.array([0.0, 0.0, -1.0])
    Yf = short_axis / np.linalg.norm(short_axis)
    Xf = np.cross(Yf, Zf)
    Rf = np.column_stack([Xf, Yf, Zf])
    tcp = np.array([T_obj[0, 3], T_obj[1, 3], top - args.grasp_depth])
    T_tcp = geometry.make_T(Rf, tcp)
    T_flange = T_tcp @ geometry.make_T(np.eye(3), np.array([0, 0, -args.tcp]))
    # 预抓取 = 沿接近方向的反方向退 args.pregrasp（Z 朝下，所以是 -Z）
    T_pre = T_flange @ geometry.make_T(np.eye(3), np.array([0, 0, -args.pregrasp]))
    T_pre_tcp = T_pre @ geometry.make_T(np.eye(3), np.array([0, 0, args.tcp]))
    jaw = float(size[1] + args.jaw_margin)

    qf = geometry.quat_xyzw_from_R(Rf)
    print(f"\n抓取点 TCP (mm): {np.round(tcp*1000,1)}")
    print(f"抓取法兰 (mm): {np.round(T_flange[:3,3]*1000,1)}  四元数 {np.round(qf,6)}")
    print(f"预抓取 TCP (mm): {np.round(T_pre_tcp[:3,3]*1000,1)}")
    print(f"预抓取法兰 (mm): {np.round(T_pre[:3,3]*1000,1)}")
    print(f"夹爪开度: {jaw*1000:.0f} mm" + ("  ⚠ 超过 100 mm 行程" if jaw > 0.10 else ""))
    print(f"物体轴 Z(共 3 轴): X={np.round(R[:,0],3)} Y={np.round(R[:,1],3)} Z={np.round(R[:,2],3)}")

    out = args.out or os.path.join(args.frame_dir, "object_pose.yaml")
    save_yaml(out, {
        "object": {"T_base_object": T_obj.tolist(), "size_m": size.tolist(),
                   "yaw_deg": float(yaw), "table_z_m": table_z},
        "grasp": {"T_base_tcp": T_tcp.tolist(),
                  "T_base_flange": T_flange.tolist(),
                  "T_base_pregrasp": T_pre.tolist(),
                  "quaternion_xyzw": qf.tolist(), "jaw_m": jaw,
                  "tcp_offset_m": args.tcp},
    })
    print("写入", out)

    if args.publish:
        publish(T_obj, size, T_tcp, T_flange, T_pre, T_pre_tcp, obj, table_z, jaw)
    return 0


def publish(T_obj, size, T_tcp, T_flange, T_pre, T_pre_tcp, obj, table_z, jaw):
    import rclpy
    from geometry_msgs.msg import Point
    from rclpy.node import Node
    from visualization_msgs.msg import Marker, MarkerArray
    from tf2_ros import StaticTransformBroadcaster
    from geometry_msgs.msg import TransformStamped

    class Vis(Node):
        def __init__(self):
            super().__init__("object_pose_vis")
            self.pub = self.create_publisher(MarkerArray, "/object_pose/markers", 10)
            self.tf = StaticTransformBroadcaster(self)
            self.publish_all()
            self.create_timer(1.0, self.publish_all)

        def publish_all(self):
            arr = MarkerArray()
            c = T_obj[:3, 3]
            R = T_obj[:3, :3]

            pts = obj[::20]
            m = Marker(); m.header.frame_id = "base_link"; m.ns = "object"; m.id = 0
            m.type = Marker.POINTS; m.action = Marker.ADD; m.scale.x = m.scale.y = 0.003
            m.color.r, m.color.g, m.color.b, m.color.a = 0.2, 0.9, 0.2, 1.0
            m.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in pts]
            arr.markers.append(m)

            edges = [(0, 1), (2, 3), (0, 2), (1, 3),
                     (4, 5), (6, 7), (4, 6), (5, 7),
                     (0, 4), (1, 5), (2, 6), (3, 7)]
            corners = []
            for sz in (-0.5, 0.5):
                for sy in (-0.5, 0.5):
                    for sx in (-0.5, 0.5):
                        corners.append(c + R @ np.array([sx * size[0], sy * size[1], sz * size[2]]))
            m = Marker(); m.header.frame_id = "base_link"; m.ns = "obb"; m.id = 1
            m.type = Marker.LINE_LIST; m.action = Marker.ADD; m.scale.x = 0.004
            m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 1.0, 0.0, 1.0
            for a, b in edges:
                m.points += [Point(x=float(corners[a][0]), y=float(corners[a][1]), z=float(corners[a][2])),
                             Point(x=float(corners[b][0]), y=float(corners[b][1]), z=float(corners[b][2]))]
            arr.markers.append(m)

            m = Marker(); m.header.frame_id = "base_link"; m.ns = "center"; m.id = 2
            m.type = Marker.SPHERE; m.action = Marker.ADD; m.scale.x = m.scale.y = m.scale.z = 0.02
            m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.0, 0.0, 1.0
            m.pose.position.x, m.pose.position.y, m.pose.position.z = map(float, c)
            arr.markers.append(m)

            for i, (col, axis) in enumerate([((1, 0, 0), R[:, 0]), ((0, 1, 0), R[:, 1]),
                                             ((0, 0, 1), R[:, 2])]):
                mk = Marker(); mk.header.frame_id = "base_link"; mk.ns = "axes"; mk.id = 10 + i
                mk.type = Marker.ARROW; mk.action = Marker.ADD
                mk.scale.x = 0.005; mk.scale.y = 0.012; mk.scale.z = 0.02
                mk.color.r, mk.color.g, mk.color.b, mk.color.a = float(col[0]), float(col[1]), float(col[2]), 1.0
                mk.points = [Point(x=float(c[0]), y=float(c[1]), z=float(c[2])),
                             Point(x=float(c[0] + axis[0] * 0.1), y=float(c[1] + axis[1] * 0.1),
                                   z=float(c[2] + axis[2] * 0.1))]
                arr.markers.append(mk)

            # 抓取点 / 预抓取 / 接近方向
            for i, (pos, rgb, ns) in enumerate([
                    (T_tcp[:3, 3], (1, 0, 1), "grasp"),
                    (T_pre_tcp[:3, 3], (0, 1, 1), "pregrasp")]):
                mk = Marker(); mk.header.frame_id = "base_link"; mk.ns = ns; mk.id = 20 + i
                mk.type = Marker.SPHERE; mk.action = Marker.ADD
                mk.scale.x = mk.scale.y = mk.scale.z = 0.015
                mk.color.r, mk.color.g, mk.color.b, mk.color.a = float(rgb[0]), float(rgb[1]), float(rgb[2]), 1.0
                mk.pose.position.x, mk.pose.position.y, mk.pose.position.z = map(float, pos)
                arr.markers.append(mk)

            mk = Marker(); mk.header.frame_id = "base_link"; mk.ns = "approach"; mk.id = 30
            mk.type = Marker.ARROW; mk.action = Marker.ADD
            mk.scale.x = 0.008; mk.scale.y = 0.02; mk.scale.z = 0.03
            mk.color.r, mk.color.g, mk.color.b, mk.color.a = 1.0, 0.5, 0.0, 1.0
            mk.points = [Point(x=float(T_pre_tcp[0, 3]), y=float(T_pre_tcp[1, 3]), z=float(T_pre_tcp[2, 3])),
                         Point(x=float(T_tcp[0, 3]), y=float(T_tcp[1, 3]), z=float(T_tcp[2, 3]))]
            arr.markers.append(mk)

            # 桌面（一块平板）
            mk = Marker(); mk.header.frame_id = "base_link"; mk.ns = "table"; mk.id = 40
            mk.type = Marker.CUBE; mk.action = Marker.ADD
            mk.scale.x = 1.0; mk.scale.y = 1.0; mk.scale.z = 0.004
            mk.color.r, mk.color.g, mk.color.b, mk.color.a = 0.6, 0.6, 0.6, 0.4
            mk.pose.position.x = 0.5; mk.pose.position.y = 0.0; mk.pose.position.z = table_z - 0.002
            arr.markers.append(mk)

            self.pub.publish(arr)

            # 物体坐标系与抓取法兰的静态 TF
            tf = TransformStamped()
            tf.header.frame_id = "base_link"
            tf.child_frame_id = "object_obb"
            tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = map(float, c)
            q = geometry.quat_xyzw_from_R(R)
            tf.transform.rotation.x, tf.transform.rotation.y, tf.transform.rotation.z, tf.transform.rotation.w = map(float, q)
            self.tf.sendTransform(tf)
            tf2 = TransformStamped()
            tf2.header.frame_id = "base_link"
            tf2.child_frame_id = "grasp_flange"
            tf2.transform.translation.x, tf2.transform.translation.y, tf2.transform.translation.z = map(float, T_flange[:3, 3])
            q2 = geometry.quat_xyzw_from_R(T_flange[:3, :3])
            tf2.transform.rotation.x, tf2.transform.rotation.y, tf2.transform.rotation.z, tf2.transform.rotation.w = map(float, q2)
            self.tf.sendTransform(tf2)

    rclpy.init()
    node = Vis()
    print("已发布 /object_pose/markers 与 TF object_obb、grasp_flange（Ctrl-C 退出）")
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
