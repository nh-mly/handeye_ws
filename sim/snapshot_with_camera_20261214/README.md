# 带相机的仿真模型快照（2026-12-14）

状态：有盒子 target_box + 有相机。

- `mjcf/scene.xml`：target_box（153×50×154 mm 立放，中心 0.436,-0.021,0.077，yaw -70.7°）
- `mjcf/piper.xml`：link6 下 `camera_depth`，pos=-0.064983,0.007255,0.058160 m，
  quat(w x y z)=0.002968,-0.713323,0.700829,-0.000377，fovy=65.67°
- `urdf/piper_mj.urdf.xacro`：flange_link → camera_link → camera_depth_optical_frame
  （相机外参 = results/adopted_handeye.yaml 的 T_flange_camera_depth）

相机尚未接 ROS 图像话题；MuJoCo 里可展开 Rendering → Camera 选 camera_depth 查看视角
（或按 `]` 循环固定相机，Esc 回自由相机）。

## 恢复（切回带相机版）

```bash
SRC=~/107/songlin/src/piper_mujoco
SNAP=~/107/handeye_ws/sim/snapshot_with_camera_20261214
cp "$SNAP/mjcf/piper.xml"           "$SRC/mjcf/piper.xml"
cp "$SNAP/urdf/piper_mj.urdf.xacro" "$SRC/urdf/piper_mj.urdf.xacro"
# scene.xml 相同，无需恢复
```
