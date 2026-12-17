# 手眼标定 · 从零开始命令手册

> 项目：`~/107/handeye_ws`
> 机器人：PiPER（CAN 1 Mbit）　相机：Orbbec Gemini 305
> 结果约定：\(T_{flange\leftarrow camera\_depth}\)，单位米，深度光学系

---

## 0. 一页纸流程

```
CAN 拉起 → 相机 → 机械臂驱动(只读) → RSP(TF) → 外参 TF
   → 采集 12~18 帧 → 质量表 → 转 ArmGS 格式 → 求解 → 验证
   → 物体测量（可选）
```

---

## 1. 环境准备

```bash
source /opt/ros/jazzy/setup.bash
cd ~/107/handeye_ws
export PYTHONPATH=$PWD/src
source ~/107/songlin/scripts/teleop_env.sh     # 设 ROS_DOMAIN_ID=66
```

都应是 `ROS_DOMAIN_ID=66`：

```bash
echo $ROS_DOMAIN_ID
```

依赖：numpy、scipy、opencv（4.6 legacy aruco）、PyYAML、matplotlib；求解器二进制：

```bash
make build-calibrate            # 生成 tools/armgs_calibrate
```

> 求解器源码已 vendor 到 `vendor/armgs/`（ArmGS `f5f7af6` 的最小子集）；
> `tools/build_calibrate.sh` 默认从这里编译，不再引用外部 `~/107/ArmGS`（要改源码就改 `vendor/armgs/`）。

测试（不需要硬件）：

```bash
make test           # Python 测试
make test-cpp       # C++ 数值雅可比测试（需先跑过 build-calibrate 生成 .cache）
```

---

## 2. 四个常驻终端

### 终端 A：CAN + 机械臂驱动（只读）

```bash
# CAN 必须是 UP；重启后需要重新拉起
ip -br link show can0
sudo ~/107/songlin/scripts/can_up.sh

source ~/107/songlin/scripts/teleop_env.sh
ros2 launch agx_arm_ctrl start_single_agx_arm.launch.py \
  arm_type:=piper can_port:=can0 \
  auto_enable:=false control_enabled:=false \
  tcp_offset:='[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]'
```

期望日志：`tcp_offset: [0.0, ...]`、`fw_version: v189`、`Agx_arm feedback is ready`。
**不启动 MoveIt，不发任何 `/control/*`。**

### 终端 B：相机

```bash
source ~/107/songlin/scripts/teleop_env.sh
ros2 launch orbbec_camera gemini_330_series.launch.py
```

### 终端 C：RSP（提供 base_link → flange_link）

```bash
source ~/107/songlin/scripts/teleop_env.sh

xacro ~/107/songlin/install/agx_arm_description/share/agx_arm_description/agx_arm_urdf/piper/urdf/piper_with_gripper_description.xacro > /tmp/piper.urdf

python3 - <<'PY'
import yaml
urdf = open('/tmp/piper.urdf', encoding='utf-8').read()
yaml.safe_dump({'/**': {'ros__parameters': {'robot_description': urdf}}},
               open('/tmp/rsp.yaml', 'w', encoding='utf-8'),
               allow_unicode=True, width=10**9)
PY

ros2 run robot_state_publisher robot_state_publisher \
  --ros-args --params-file /tmp/rsp.yaml \
  -r joint_states:=/feedback/joint_states
```

### 终端 D：外参 TF（flange_link → camera_link）

```bash
cd ~/107/handeye_ws
source ~/107/songlin/scripts/teleop_env.sh
ros2 launch launch/handeye_tf.launch.py
```

> 注意：驱动已经发布 `camera_link → camera_depth_frame → camera_depth_optical_frame`，
> 这里只把 `camera_link` 挂到 `flange_link`，**不要**再给深度光学系加父节点。

---

## 3. 检查（30 秒）

```bash
# 位姿与关节
ros2 param get /agx_arm_ctrl_single_node tcp_offset          # 必须全 0
ros2 topic echo /feedback/tcp_pose --once
ros2 topic echo /feedback/joint_states --once

# TF 链
ros2 run tf2_ros tf2_echo base_link camera_depth_optical_frame
ros2 run tf2_tools view_frames        # 确认每个 frame 只有一个父节点
```

---

## 4. 场景体检（只依赖相机）

```bash
cd ~/107/handeye_ws
export PYTHONPATH=$PWD/src

python3 apps/scene_check.py --frames 60
```

判读：

| 指标 | 好 | 不可用 |
|---|---|---|
| 覆盖率 | > 70% | < 60% |
| MAD | < 2 mm | > 3 mm |
| 飞点 | < 2% | > 3% |
| 采集期间法兰偏移 | 0 mm | > 0.5 mm |

预览：`scene_checks/<时间>/depth_grid.png`（带 100 px 网格）。

---

## 5. 采集

### 5.1 采集函数

```bash
cap() {
  python3 ~/107/handeye_ws/apps/capture.py \
    --out ~/107/handeye_ws/data/calib \
    --name "$1" --jitter-mm 6 --min-coverage 72 --show
}
```

加 `--save-color` 会同时保存 `color.png` 和带网格的 `color_grid.png`。

### 5.2 每帧操作

1. 手摆机械臂，停稳；
2. `cap frame_000`；
3. 看到 `摆好姿态 → 按【空格】采集` 后按**空格**；
4. 等 `[ok]`，按任意键关闭预览；
5. 摆下一帧。

### 5.3 姿态计划（12~18 帧）

| # | 动作 |
|---|---|
| 000 | 基准：目标完整入画、占画面 1/3 以上 |
| 001–002 | 绕光轴滚 +15°、+30° |
| 003–004 | 回中，滚 −15°、−30° |
| 005–006 | 抬高 20°、40°（俯视） |
| 007 | 降低 20°（仰视） |
| 008–009 | 左移 50 mm + 转 10°，右移 50 mm + 转 10° |
| 010–011 | 左前 45°、右前 45°（略低头） |
| 012–014 | 组合视角（滚 + 俯仰） |

原则：**相邻步长 10~15° / 30~50 mm**，不要一次 60° 以上；每个姿态都看到同一目标。

### 5.4 数据集质量

```bash
python3 apps/dataset_check.py data/calib --min-coverage 70 --max-jitter 6
```

异常帧删掉再求解，不要凑数。

---

## 6. 求解

```bash
# 1) 转 ArmGS 格式（只保留相机系 0.7 m 内的点）
python3 apps/to_armgs.py data/calib build/calib --max-z 0.7

# 2) 用上一版外参作初值，自动按重叠度重排后求解
python3 apps/solve.py build/calib \
  --initial-yaml results/adopted_handeye.yaml \
  --auto-order --validate \
  --trim 0.8 --max-distance 0.15
```

输出：

```
rmse=... matches=... iterations=...
平移 (m): [...]
四元数 (xyzw): [...]
rpy (deg): [...]
view1: 中位 .. mm  p90 .. mm  <10mm ..%
...
写入 build/calib/handeye_result.yaml
```

判读：

| 指标 | 好 | 说明 |
|---|---|---|
| 逐帧中位 | < 3 mm | 相邻帧点云重合 |
| 自洽总体中位 | < 2 mm | 全部帧到其余帧 |
| rmse | 2~8 mm | 含桌面/背景，不是精度指标 |

求解失败常见原因：

- `insufficient overlap`：相邻帧跨度太大 → `--auto-order`；仍失败则删掉该对中的一帧；
- 结果与上一版差 > 1 cm：大概率局部最优，**不要采用**，检查姿态和场景。

### 6.1 多尺度求解（可选）

三级体素金字塔：粗 10 mm → 中 5 mm → 细 2.5 mm；trim 统一 0.70，max_distance 80/40/20 mm。

```bash
python3 apps/solve.py build/calib \
  --initial-yaml results/adopted_handeye.yaml \
  --auto-order --multiscale --validate
```

- 仍需要初值；
- 中间数据集写到 `<dataset>_auto_pyramid/{coarse,medium,fine}`；
- `--trim` / `--max-distance` 只对单尺度生效；
- 阈值是按 `calib6_clean_auto` 最弱一对（ordered 16–17，p70≈52/30/9 mm）定的，换数据集若报
  `insufficient overlap`，先看是哪一级再查重叠分位数；
- 多尺度的 rmse/matches 因降采样不能和单尺度直接比，要比较最终外参和 `--validate` 的中位误差。

### 6.2 鲁棒核与自适应 LM（ch6）

`vendor/armgs` 的求解器新增两个可选参数（`calibrate` 第 7/8 个参数）：

| 参数 | 默认 | 含义 |
|---|---|---|
| `huber_delta_m` | 0.01 | >0 启用 Huber；<=0 退化为平方损失 |
| `lm_lambda` | 1e-3 | >0 启用自适应 LM；<=0 退回旧 GN + 回溯 |

`apps/solve.py` 仍按 6 个参数调用，所以默认使用 Huber(10 mm) + LM。
A/B 对比旧模式时直接调二进制：

```bash
tools/armgs_calibrate build/calib wrist \
  "<x,y,z,rx,ry,rz>" 0.8 0.15 0 0     # 最后两个 0 = 关闭 Huber / LM
```

- 合成离群点测试：`vendor/armgs/tests/robust.cpp`，包含在 `make test-cpp`；
- 干净数据上旧模式、Huber、LM 的结果差 < 1 mm（见 `docs/validation.md` §5.6）。

---

## 7. 验证与可视化


```bash
# 多帧叠加（固定外参，不逐帧修正）
python3 apps/check_overlay.py data/calib \
  --extrinsic results/adopted_handeye.yaml
# 生成 data/calib/overlay_fixed.png

# 3D 叠加图
python3 apps/visualize.py data/calib build/calib/handeye_result.yaml
```

### 7.1 留一帧重解（稳定性）

```bash
python3 apps/validate_loo.py build/calib_auto \
  --initial-yaml results/adopted_handeye.yaml \
  --limit 2            # 0=全部；先用 2 帧冒烟
```

输出每帧的平移差/旋转差；`--work-dir` 默认 `<dataset>_loo`。
它衡量的是稳定性和单帧影响，不是绝对精度。


### 7.2 初值敏感性

```bash
python3 apps/validate_init.py build/calib_auto \
  --initial-yaml results/adopted_handeye.yaml --multiscale
```

默认 5 组：基准、±20 mm 平移、±5° 旋转，输出相对基准的平移/旋转差。

### 7.3 独立姿态（物体级）

```bash
python3 apps/validate_object.py data/calib_val \
  --extrinsic results/candidate_2026-12-16_multiscale_ch6.yaml \
  --reference-center 0.412,-0.040,0.069
```

固定外参（不做逐帧修正），输出每个姿态的盒心、桌面高度、法向、面尺寸与跨姿态离散度。

绿色圆柱（带 `--save-color` 采集）：

```bash
python3 apps/validate_object.py data/calib_val_cyl \
  --mode cylinder --green-mask \
  --extrinsic results/candidate_2026-12-16_multiscale_ch6.yaml
```

用 color.png 的绿色掩膜选点；输出轴心、高度/直径、桌面高度，以及物体点云的两两最近邻。

---

## 8. 当前采用的外参

`results/adopted_handeye.yaml`：

```
平移  (-64.98, 7.26, 58.16) mm
四元数 (0.002968, -0.000377, -0.700829, 0.713323)
rpy   (0.27°, 0.21°, -88.99°)
rmse 2.30 mm，自洽 1.72 mm
不确定度 ±10 mm / ±2~3°
```

发布：

```bash
ros2 run tf2_ros static_transform_publisher \
  --x -0.064983 --y 0.007255 --z 0.058160 \
  --qx 0.002968 --qy -0.000377 --qz -0.700829 --qw 0.713323 \
  --frame-id flange_link --child-frame-id camera_depth_optical_frame
```

> 新标定完成且验证更好时，复制到 `results/adopted_handeye.yaml` 并在
> `docs/validation.md` 记一笔（代码版本、数据集、参数、指标）。

---

## 9. 物体测量（可选）

### 9.1 采集带彩色图

```bash
cap_obj() {
  python3 ~/107/handeye_ws/apps/capture.py \
    --out ~/107/handeye_ws/data/items \
    --name "$1" --jitter-mm 6 --min-coverage 72 --show --save-color
}
cap_obj item_000
```

### 9.2 读 ROI

打开 `data/items/item_000/color_grid.png`，用 100 px 网格读物体左上/右下角像素：`x0,y0,x1,y1`。

### 9.3 测量

```bash
# 通用物体（毛绒、圆柱、瓶子）
python3 apps/measure_object.py data/items/item_000 \
  --extrinsic results/adopted_handeye.yaml \
  --roi-px 300,220,430,465 \
  --max-radius 0.4 --table-clear 0.005

# 有明确大平面的物体（盒子、板）
python3 apps/target_leaning_box.py data/items/item_000 \
  --extrinsic results/adopted_handeye.yaml \
  --roi-px 390,205,660,455 \
  --thickness 0.05
```

输出中心、尺寸、离桌高度，写入同目录 yaml。

判读经验（已实测）：

| 物体 | 结果 |
|---|---|
| 哑光盒子 | 尺寸误差 ~4%，高度 2 mm |
| 哑光圆柱 | 高度 2 mm；直径受底座法兰影响 |
| 半透明瓶 | 直径 0.4 mm、高度 2 mm |
| 透明水瓶 | 高度 0.5 mm；**直径不可用**（深度外扩） |

---

## 10. 排错

| 现象 | 原因 / 处理 |
|---|---|
| `Device is DOWN` / 固件版本失败 | `can0` 没 UP，或机械臂没上电/急停 |
| `base_link 不存在` | 没起 RSP（终端 C） |
| `frame does not exist` 且是 camera 链 | 相机驱动没起，或外参 TF 没起 |
| `insufficient overlap` | 相邻帧跨度大 → `--auto-order`；或剔除坏帧 |
| 求解结果 z 为负 / 偏离 1 cm 以上 | 局部最优，作废该轮 |
| 覆盖率低 / 抖动大 | 目标太小、太斜、反光；调整姿态后重采 |
| `tcp_offset` 解析失败 | 参数是 int 数组；必须写成 `[0.0, ...]` |

---

## 11. 目录

```
handeye_ws/
├── apps/          命令行入口（capture / scene_check / solve / target…）
├── src/handeye/   库（几何、点云、契约、ROS 适配、求解封装）
├── tests/         无硬件测试（make test）
├── launch/        handeye_tf.launch.py
├── tools/         build_calibrate.sh、armgs_calibrate
├── results/       定稿外参
├── docs/          架构、数据契约、项目计划、验证记录
└── data/          采集数据（不入库）
```

## 12. 仿真抓取绿色线轴（MuJoCo）

`apps/sim_grasp_cylinder.py` 是这次验证通过的绿色线轴抓取脚本。
前置：停掉真机驱动/相机；在 `~/107/songlin/scripts/env.sh`（域 42）下启动：

```bash
source ~/107/songlin/scripts/env.sh
ros2 launch piper_mujoco mujoco_moveit.launch.py
```

场景里的物体名是 `target_cylinder`：中间筒身约 62 mm，顶法兰约 82 mm、底法兰约 94 mm，总高 150 mm。
脚本默认会把它重置回直立初始位 `(0.445, 0.037, 0.075)` 以便重复实验；用 `--no-reset` 可以保留物体当前位置。

```bash
source ~/107/songlin/scripts/env.sh
cd ~/107/handeye_ws
export PYTHONPATH="$PWD/src:$PYTHONPATH"

# 只算 IK，不动机器人（推荐先跑）
python3 apps/sim_grasp_cylinder.py

# 执行：复位物体 -> 张开 -> 到上方 -> 分段下降 -> 前送 25 mm -> 闭合 -> 分段抬升
python3 apps/sim_grasp_cylinder.py --execute
```

关键参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--forward` | 0.025 | 闭爪前沿工具轴前送距离（米）；夹爪指面在 TCP 后方约 1 cm，前送后能包住筒身。实测 20/25 mm 可夹稳，30 mm 会夹偏或滑落 |
| `--close` | -0.05 | 仿真里用负目标增大夹持力；真实机器人不要用负值 |
| `--open` | 0.05 | MuJoCo `gripper` 关节全开（读数 0~0.05，实际开口约为读数 2 倍） |
| `--hold-min` | 0.02 | 判夹阈值；夹住 62 mm 筒身时读数约 0.03，空了会到 0 附近 |
| `--settle` | 2.0 | 抬升后等待并复检秒数 |
| `--quat` | `-0.003 0.777 -0.057 0.627` | 已验证的倾角侧抓姿态 xyzw |
| `--no-reset` | — | 不复位物体（需自己把物体放在目标位置） |

执行成功的判据（实测）：

```
闭合后开度约 0.032
抬升后开度约 0.030
等待 2 s 后仍在 0.03 左右 -> 抓取成功，物体保持夹住
```

手动开合夹爪（键盘，仅仿真）：

```bash
python3 apps/sim_gripper_keys.py
```

`o`/`+` 张开 5 mm，`c`/`-` 闭合 5 mm，`9`/`f`/空格全开（0.05），`0` 全闭，`q` 退出。
键盘脚本的显示和步长已按 MuJoCo 量程改正。

如果换了场景或物体形状：旧 94 mm 直筒场景备份在 `~/107/songlin/src/piper_mujoco/mjcf/scene.xml.bak-cylinder94`；
当前线轴场景顶法兰为 82 mm（`scene.xml.bak-spool-top94` 是顶法兰仍为 94 mm 的中间版本）。
