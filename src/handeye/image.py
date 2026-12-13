"""ROS 图像消息解码（YUYV / RGB / BGR / 灰度 / 压缩）。"""

from __future__ import annotations

import cv2
import numpy as np


def to_bgr(msg) -> np.ndarray | None:
    if hasattr(msg, "format"):  # CompressedImage
        return cv2.imdecode(np.frombuffer(bytes(msg.data), dtype=np.uint8), cv2.IMREAD_COLOR)

    h, w, step = msg.height, msg.width, msg.step
    enc = msg.encoding.lower()
    buf = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    if enc in ("yuv422_yuy2", "yuyv", "yuv422"):
        rows = buf.reshape(h, step)[:, : w * 2].reshape(h, w, 2)
        return cv2.cvtColor(np.ascontiguousarray(rows), cv2.COLOR_YUV2BGR_YUY2)
    if enc in ("bgr8", "bgr"):
        return buf.reshape(h, step)[:, : w * 3].reshape(h, w, 3).copy()
    if enc in ("rgb8", "rgb"):
        rows = buf.reshape(h, step)[:, : w * 3].reshape(h, w, 3)
        return cv2.cvtColor(np.ascontiguousarray(rows), cv2.COLOR_RGB2BGR)
    if enc in ("rgba8", "bgra8"):
        rows = buf.reshape(h, step)[:, : w * 4].reshape(h, w, 4)
        code = cv2.COLOR_RGBA2BGR if enc.startswith("rgba") else cv2.COLOR_BGRA2BGR
        return cv2.cvtColor(np.ascontiguousarray(rows), code)
    if enc in ("mono8", "8uc1"):
        return cv2.cvtColor(buf.reshape(h, step)[:, :w].reshape(h, w), cv2.COLOR_GRAY2BGR)
    return None
