# 相机加入之前的仿真快照（2026-12-14）

状态：有盒子 target_box（scene.xml），**没有** camera_depth 相机和 camera_link。

## 恢复（把仿真模型切回这一版）

```bash
SRC=~/107/songlin/src/piper_mujoco
SNAP=~/107/handeye_ws/sim/snapshot_before_camera_20261214
cp "$SNAP/mjcf/piper.xml"         "$SRC/mjcf/piper.xml"
cp "$SNAP/urdf/piper_mj.urdf.xacro" "$SRC/urdf/piper_mj.urdf.xacro"
# scene.xml 本来就相同（含盒子），无需恢复
```

## 切回带相机版

当前带相机版本在：

- `~/107/songlin/src/piper_mujoco/mjcf/piper.xml`（相机 camera_depth）
- `~/107/songlin/src/piper_mujoco/urdf/piper_mj.urdf.xacro`（camera_link + camera_depth_optical_frame）

改动前的原始备份分别是 `.bak-camera`。

改完模型后重启 launch 生效。
