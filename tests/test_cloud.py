"""点云工具单元测试（不需要 ROS/相机）。"""

import numpy as np

from handeye import cloud

K = np.array([[100.0, 0, 50], [0, 100, 40], [0, 0, 1]])
W, H = 100, 80


def test_pcd_roundtrip(tmp_path):
    pts = np.random.default_rng(0).uniform(-1, 1, (1234, 3)).astype(np.float32)
    p = tmp_path / "a.pcd"
    cloud.write_pcd(str(p), pts)
    back = cloud.read_pcd(str(p))
    assert back.shape == pts.shape
    assert np.allclose(back, pts)


def test_median_fusion_of_static_plane():
    grid = np.full((H, W), 0.4, np.float32)
    pts = cloud.grid_to_cloud(grid, K)
    fused, _ = cloud.fuse_median([pts] * 5, K, W, H, min_ratio=0.6)
    assert len(fused) > 0.9 * H * W
    assert np.allclose(fused[:, 2], 0.4, atol=1e-6)


def test_fusion_removes_single_frame_outlier():
    base = cloud.grid_to_cloud(np.full((H, W), 0.4, np.float32), K)
    bad = base.copy()
    bad[: len(bad) // 10, 2] = 1.0
    fused, _ = cloud.fuse_median([base, base, bad, base, base], K, W, H, min_ratio=0.6)
    assert np.isclose(np.median(fused[:, 2]), 0.4, atol=1e-6)


def test_temporal_roi_excludes_edges():
    stack = np.full((4, H, W), np.nan, np.float32)
    stack[:, :, : W // 2] = 0.4
    stack[:, :, W // 2:] = 1.0
    roi, _ = cloud.temporal_roi(stack, max_range=1.5, grad_thresh=0.01)
    assert roi[:, : W // 2 - 2].any()
    assert not roi[:, W // 2 - 1: W // 2 + 1].any()
