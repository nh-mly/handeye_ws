# 数据契约

所有模块共享下面这些约定。改约定等于改接口，生产和消费双方必须一起评审。

## 1. 坐标系与变换

```
T_a_b ：b 在 a 中的位姿，p_a = R_ab · p_b + t_ab
T_base_flange   机械臂反馈，base_link 下法兰（= link6）位姿
X = T_flange_camera_depth   待求外参
T_base_camera = T_base_flange · X
```

| 项 | 约定 |
|---|---|
| 基座 | `base_link` |
| 末端参考点 | 法兰（`tcp_offset` 必须全 0，采集前断言） |
| 相机坐标系 | **`camera_depth_optical_frame`**（点云来自 `/camera/depth/points`） |
| 输出方向 | `parent=flange_link`，`child=camera_depth_optical_frame` |

## 2. 单位与角度

| 量 | 单位 |
|---|---|
| 平移（库内部、文件） | 米 |
| 四元数 | 归一化，`(x, y, z, w)` |
| 欧拉角（仅显示/传给 ArmGS） | 弧度；组合顺序 `R = Rz(rz)·Ry(ry)·Rx(rx)` |
| 点云 | 米（已实测，禁止再乘 `coordinateValueScale`） |
| 深度图 | 毫米（`raw × 1e-3`，禁止乘 0.1） |

## 3. 时间

| 字段 | 含义 |
|---|---|
| `camera.stamp` | 点云 ROS 头时间戳（epoch 时钟域） |
| `camera.arrival_wall` | 本机收到点云的墙钟时间 |
| `robot.stamp` | 法兰反馈时间戳（同为 epoch） |
| `robot.arrival_wall` | 本机收到位姿的墙钟时间 |
| `timing.stamp_delta_s` | 相机 stamp − 位姿 stamp |
| `timing.arrival_delta_ms` | 两路到达时间差 |
| `timing.stable_duration_s` | 采集前关节已稳定的时长 |

位姿匹配优先按 stamp（同 epoch，实测差 −2~+2 ms）；stamp 无效时退回到达时间。相机链路有 30~170 ms 排队延迟，所以"到达时间差"不能当作曝光同步误差。

## 4. 采集目录结构

```
data/<dataset>/frame_000/
├── cloud.pcd          融合点云（30 帧中值，米，相机光学系）
├── cloud_raw.pcd      中间单帧（对照用）
├── robot_pose.txt     T_base_flange 4x4 + 四元数 + stamp + tcp_offset
├── meta.yaml          见下
└── preview_depth.png  伪彩预览 + 100 px 网格
```

`meta.yaml` 必填字段（`schema.validate` 强制）：

| 路径 | 说明 |
|---|---|
| `camera.frame_id` | 必须含 `depth` |
| `camera.width/height/K/D` | 深度内参（D 可能全 0） |
| `camera.stamp` | 点云时间戳 |
| `robot.T_base_flange` | 4×4，末行 `[0,0,0,1]`，旋转正交 |
| `robot.position_m` / `quaternion_xyzw` | 冗余校验 |
| `robot.tcp_offset` | 必须全 0 |
| `timing.stamp_delta_s` / `arrival_delta_ms` / `stable_duration_s` | 同步与静止证据 |
| `quality.points_fused` | 融合后点数 |

## 5. 结果文件

`handeye_result.yaml`：

```yaml
transform:
  parent: flange_link
  child: camera_depth_optical_frame
  matrix_4x4: [[...]]
  translation_m: [x, y, z]
  quaternion_xyzw: [x, y, z, w]
  rpy_deg: [r, p, y]
metrics: {rmse_m, matches, iterations, self_median_mm, ...}
```

## 6. ArmGS legacy 数据集

```
RobotPoses.dat   每行 rx,ry,rz,tx,ty,tz —— 弧度、毫米
viewN.pcd        N 从 1 连续，FIELDS x y z，米
```

## 7. 失败处理

| 场景 | 行为 |
|---|---|
| 关节不稳定 / 静止不足 | `capture_pair` 返回 `None`，不创建目录 |
| 点数不足 / 抖动超限 / 覆盖不足 | 返回 `None`，打印原因；`--yes` 可强制保存 |
| 相机超时、位姿缺失 | 抛 `RuntimeError`，不产生"伪完整"数据 |
| meta 校验失败 | 抛错，不落盘 |
| 求解失败/重叠不足 | 非零退出，保留已有结果文件 |
