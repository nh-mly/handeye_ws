"""固定外参物体级验证脚本的单元测试（不需要相机数据）。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "apps"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import validate_object  # noqa: E402


def test_ransac_plane_horizontal():
    rng = np.random.default_rng(0)
    xy = rng.uniform(-0.5, 0.5, size=(200, 2))
    pts = np.column_stack([xy, np.full(200, 1.0)])
    cnt, n, d = validate_object._ransac_plane(pts, rng, horizontal=True)
    assert cnt >= 190
    assert abs(abs(n[2]) - 1.0) < 1e-6
    assert abs(1.0 + d) < 1e-6  # n·p + d = 0 -> d = -1


def test_summarize_with_partial_frame():
    rows = [
        {"frame": "a", "ok": True, "center_mm": [0.0, 0.0, 0.0],
         "size_mm": [150.0, 150.0], "table_z_mm": -5.0, "normal": [0.0, 0.0, 1.0]},
        {"frame": "b", "ok": True, "center_mm": [3.0, 0.0, 0.0],
         "size_mm": [150.0, 150.0], "table_z_mm": -8.0, "normal": [0.0, 0.0, 1.0]},
        {"frame": "c", "ok": True, "center_mm": [99.0, 0.0, 0.0],
         "size_mm": [150.0, 100.0], "table_z_mm": -50.0, "normal": [0.0, 0.0, 1.0]},
    ]
    s = validate_object.summarize(rows, min_face_mm=130.0)
    assert s["complete_frames"] == ["a", "b"]
    assert abs(s["center_max_dev_mm"] - 1.5) < 1e-9
    assert abs(s["table_z_range_mm"] - 3.0) < 1e-9
    assert s["normal_max_dev_deg"] < 1e-9
