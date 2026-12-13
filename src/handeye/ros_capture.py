"""ROS 2 设备适配：把 /camera/depth/points 与 /feedback/* 变成 CaptureSource。

订阅在回调里就把消息解析成 numpy/dataclass，会话层不再接触 ROS 消息。
"""

from __future__ import annotations

import re
import subprocess
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo as CameraInfoMsg
from sensor_msgs.msg import Image, JointState, PointCloud2

from . import cloud as cl
from . import image as img
from .capture import CameraInfo, CloudSample, PoseSample
from .config import Topics

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _run(args: list[str]) -> str:
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=5)
        return ANSI.sub("", r.stdout + r.stderr).strip()
    except Exception:
        return ""


def read_tcp_offset(node_name: str) -> list[float] | None:
    text = _run(["ros2", "param", "get", node_name, "tcp_offset"])
    m = re.search(r"values are:\s*\[([^\]]*)\]", text) or re.search(r"\[([-+0-9.eE, ]+)\]", text)
    if not m:
        return None
    try:
        return [float(x) for x in m.group(1).split(",") if x.strip()]
    except ValueError:
        return None


def read_serial() -> str:
    s = _run(["ros2", "param", "get", "/camera/camera", "serial_number"]).strip()
    if not s or s.endswith("is:") or "not found" in s.lower():
        s = _run(["lsusb", "-d", "2bc5:0840"]).strip()
    return s or "unknown"


class RosCaptureSource(Node):
    def __init__(self, topics: Topics):
        super().__init__("handeye_capture")
        self.topics = topics
        self.info: CameraInfo | None = None
        self._clouds: list[CloudSample] = []
        self._poses: list[PoseSample] = []
        self._joints: list[tuple[float, np.ndarray]] = []
        self.create_subscription(PointCloud2, topics.cloud, self._on_cloud, 20)
        self.create_subscription(CameraInfoMsg, topics.info, self._on_info, 10)
        self.create_subscription(PoseStamped, topics.pose, self._on_pose, 50)
        self.create_subscription(JointState, topics.joints, self._on_joints, 50)

    # ---------------- 回调 ----------------
    def _on_info(self, m):
        self.info = CameraInfo(width=m.width, height=m.height,
                               K=np.asarray(m.k, dtype=float).reshape(3, 3),
                               D=np.asarray(m.d, dtype=float),
                               frame_id=m.header.frame_id,
                               distortion_model=m.distortion_model,
                               topic=self.topics.cloud)

    def _on_cloud(self, m):
        stamp = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        self._clouds.append(CloudSample(time.monotonic(), time.time(), stamp,
                                        cl.pc_to_xyz(m), m.header.frame_id,
                                        m.width, m.height))
        if len(self._clouds) > 120:
            self._clouds = self._clouds[-120:]

    def _on_pose(self, m):
        stamp = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        p = np.array([m.pose.position.x, m.pose.position.y, m.pose.position.z])
        q = np.array([m.pose.orientation.x, m.pose.orientation.y,
                      m.pose.orientation.z, m.pose.orientation.w])
        self._poses.append(PoseSample(time.monotonic(), time.time(), stamp, p, q))
        if len(self._poses) > 4000:
            self._poses = self._poses[-4000:]

    def _on_joints(self, m):
        self._joints.append((time.monotonic(), np.asarray(m.position, dtype=float)))
        if len(self._joints) > 4000:
            self._joints = self._joints[-4000:]

    # ---------------- CaptureSource ----------------
    def spin(self, timeout: float = 0.05) -> None:
        rclpy.spin_once(self, timeout_sec=timeout)

    def ready(self) -> bool:
        return self.info is not None and bool(self._clouds) and bool(self._poses) and bool(self._joints)

    def camera_info(self) -> CameraInfo | None:
        return self.info

    def recent_clouds(self) -> list[CloudSample]:
        return list(self._clouds)

    def joints_stable(self, window_s: float, max_delta_rad: float) -> bool:
        now = time.monotonic()
        hist = [j for t, j in self._joints if t >= now - window_s]
        if len(hist) < 20:
            return False
        return bool(np.all(np.max(np.abs(np.asarray(hist) - hist[-1]), axis=0) <= max_delta_rad))

    def pose(self, stamp: float, mono: float) -> tuple[PoseSample, str]:
        valid = [p for p in self._poses if p.stamp > 1e6]
        if valid and stamp > 1e6:
            return min(valid, key=lambda p: abs(p.stamp - stamp)), "stamp"
        return min(self._poses, key=lambda p: abs(p.mono - mono)), "arrival"

    def pose_count(self) -> int:
        return len(self._poses)

    def pose_samples(self) -> list[PoseSample]:
        return list(self._poses)

    def wait_ready(self, timeout_s: float = 15.0) -> bool:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            self.spin(0.1)
            if self.ready():
                return True
        return False


class RosColorSource(RosCaptureSource):
    """在深度源基础上增加彩色图像与彩色内参（ChArUco 用）。"""

    def __init__(self, topics: Topics, color_topic: str = "/camera/color/image_raw",
                 color_info_topic: str = "/camera/color/camera_info"):
        super().__init__(topics)
        self.color: tuple[float, float, float, np.ndarray] | None = None
        self.color_info: CameraInfo | None = None
        self.create_subscription(Image, color_topic, self._on_color, 5)
        self.create_subscription(CameraInfoMsg, color_info_topic, self._on_color_info, 5)

    def _on_color(self, m):
        bgr = img.to_bgr(m)
        if bgr is None:
            return
        stamp = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        self.color = (time.monotonic(), time.time(), stamp, bgr)

    def _on_color_info(self, m):
        self.color_info = CameraInfo(width=m.width, height=m.height,
                                     K=np.asarray(m.k, dtype=float).reshape(3, 3),
                                     D=np.asarray(m.d, dtype=float),
                                     frame_id=m.header.frame_id,
                                     distortion_model=m.distortion_model,
                                     topic="/camera/color/image_raw")

    def ready_color(self) -> bool:
        return self.color is not None and self.color_info is not None and bool(self._poses)

    def wait_color(self, timeout_s: float = 15.0) -> bool:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            self.spin(0.1)
            if self.ready_color():
                return True
        return False
