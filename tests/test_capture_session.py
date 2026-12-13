"""采集会话测试：用假设备验证流程与拒收规则，不依赖硬件。"""

import numpy as np
import pytest

from handeye import geometry
from handeye.capture import CameraInfo, CloudSample, PoseSample, capture_pair
from handeye.config import CaptureConfig

K = np.array([[100.0, 0, 50], [0, 100, 40], [0, 0, 1]])
W, H = 100, 80


def make_cloud(z=0.4):
    from handeye import cloud
    return cloud.grid_to_cloud(np.full((H, W), z, np.float32), K)


class FakeSource:
    def __init__(self, stable=True, frames=7):
        pts = make_cloud()
        self._clouds = [CloudSample(mono=float(i), wall=1000.0 + i, stamp=1.0 + i * 0.03,
                                    xyz=pts, frame_id="camera_depth_optical_frame",
                                    width=W, height=H) for i in range(frames)]
        self._poses = [PoseSample(mono=1.0 + i * 0.03, wall=1000.0, stamp=1.0 + i * 0.03,
                                  p=np.array([0.1, 0.0, 0.2]),
                                  q=np.array([0.0, 0.0, 0.0, 1.0])) for i in range(frames)]
        self._stable = stable

    def spin(self, timeout=0.05):
        return None

    def ready(self):
        return True

    def camera_info(self):
        return CameraInfo(width=W, height=H, K=K, D=np.zeros(5),
                          frame_id="camera_depth_optical_frame", topic="/camera/depth/points")

    def recent_clouds(self):
        return list(self._clouds)

    def joints_stable(self, window_s, max_delta_rad):
        return self._stable

    def pose(self, stamp, mono):
        return min(self._poses, key=lambda p: abs(p.stamp - stamp)), "stamp"

    def pose_count(self):
        return len(self._poses)


def cfg(**kw):
    base = dict(frames=6, discard=1, hold_s=0.0, stable_window_s=0.01,
                min_points=100, jitter_mm=10.0, min_coverage_pct=50.0)
    base.update(kw)
    return CaptureConfig(**base)


def test_capture_writes_complete_pair(tmp_path):
    out = tmp_path / "frame_000"
    meta = capture_pair(FakeSource(), str(out), "frame_000", cfg(), [0.0] * 6)
    assert meta is not None
    for name in ("cloud.pcd", "cloud_raw.pcd", "robot_pose.txt", "meta.yaml",
                 "preview_depth.png"):
        assert (out / name).exists(), name
    from handeye import schema
    assert schema.validate(meta) == []
    assert meta["quality"]["coverage_pct"] > 50


def test_capture_rejects_when_not_stable(tmp_path):
    out = tmp_path / "frame_000"
    meta = capture_pair(FakeSource(stable=False), str(out), "frame_000", cfg(), [0.0] * 6)
    assert meta is None
    assert not out.exists()


def test_capture_rejects_existing_directory(tmp_path):
    out = tmp_path / "frame_000"
    out.mkdir()
    (out / "cloud.pcd").write_text("x")
    with pytest.raises(FileExistsError):
        capture_pair(FakeSource(), str(out), "frame_000", cfg(), [0.0] * 6)


def test_pose_matrix_is_valid_rotation(tmp_path):
    meta = capture_pair(FakeSource(), str(tmp_path / "f"), "f", cfg(), [0.0] * 6)
    T = np.asarray(meta["robot"]["T_base_flange"])
    assert np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-9)
