"""ArmGS 数据集读写测试。"""

import numpy as np

from handeye import armgs_io, cloud, geometry, schema


def make_capture(root, name, T, pts):
    d = root / name
    d.mkdir()
    cloud.write_pcd(str(d / "cloud.pcd"), pts)
    cloud.write_pcd(str(d / "cloud_raw.pcd"), pts)
    (d / "robot_pose.txt").write_text("")
    meta = schema.build_meta(
        name=name,
        camera={"frame_id": "camera_depth_optical_frame", "width": 100, "height": 80,
                "K": [1.0] * 9, "D": [0.0] * 5, "stamp": 1.0},
        robot={"T_base_flange": T.tolist(), "position_m": T[:3, 3].tolist(),
               "quaternion_xyzw": geometry.quat_xyzw_from_R(T[:3, :3]).tolist(),
               "tcp_offset": [0.0] * 6},
        timing={"stamp_delta_s": 0.0, "arrival_delta_ms": 1.0, "stable_duration_s": 0.6},
        quality={"points_fused": len(pts)}, files={})
    schema.save(str(d), meta)


def test_write_dataset_format(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    pts = np.random.default_rng(0).uniform(-0.5, 0.5, (100, 3))
    poses = []
    for i, rz in enumerate((0.0, 0.3, 0.6)):
        T = geometry.make_T(np.array([[np.cos(rz), -np.sin(rz), 0],
                                      [np.sin(rz), np.cos(rz), 0], [0, 0, 1]]),
                            np.array([0.1 * i, 0.0, 0.2]))
        poses.append(T)
        make_capture(root, f"frame_{i:03d}", T, pts)

    out = tmp_path / "armgs"
    names = armgs_io.write_dataset(str(root), str(out))
    assert names == ["frame_000", "frame_001", "frame_002"]
    for i in (1, 2, 3):
        assert (out / f"view{i}.pcd").exists()
    loaded = armgs_io.load_poses(str(out))
    assert len(loaded) == 3
    for T0, T1 in zip(poses, loaded):
        assert np.allclose(T0, T1, atol=1e-6)
    views = armgs_io.load_views(str(out))
    assert len(views) == 3 and len(views[0]) == 100
