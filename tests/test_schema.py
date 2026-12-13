"""数据契约测试：meta.yaml 结构与校验规则。"""

import numpy as np

from handeye import geometry, schema


def valid_meta():
    T = geometry.make_T(np.eye(3), np.array([0.1, 0.2, 0.3]))
    return schema.build_meta(
        name="frame_000",
        camera={"frame_id": "camera_depth_optical_frame", "width": 848, "height": 530,
                "K": [1.0] * 9, "D": [0.0] * 5, "stamp": 1.0},
        robot={"T_base_flange": T.tolist(), "position_m": [0.1, 0.2, 0.3],
               "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0], "tcp_offset": [0.0] * 6},
        timing={"stamp_delta_s": 0.0, "arrival_delta_ms": 1.0, "stable_duration_s": 0.6},
        quality={"points_fused": 1000},
        files={},
    )


def test_valid_meta_passes():
    assert schema.validate(valid_meta()) == []


def test_missing_field_fails():
    m = valid_meta()
    del m["timing"]["stable_duration_s"]
    assert any("stable_duration_s" in p for p in schema.validate(m))


def test_bad_quaternion_fails():
    m = valid_meta()
    m["robot"]["quaternion_xyzw"] = [0.0, 0.0, 0.0, 0.5]
    assert any("四元数" in p for p in schema.validate(m))


def test_bad_transform_fails():
    m = valid_meta()
    m["robot"]["T_base_flange"][3] = [0, 0, 0, 2]
    assert any("最后一行" in p for p in schema.validate(m))


def test_color_frame_fails():
    m = valid_meta()
    m["camera"]["frame_id"] = "camera_color_optical_frame"
    assert any("深度" in p for p in schema.validate(m))
