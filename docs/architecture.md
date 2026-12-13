# 架构与模块边界

参考 ArmGS 的做法：**核心能力做成可复用库，命令行入口保持很薄，设备细节被限制在适配层内，测试可以替换设备。**

## 模块图

```mermaid
flowchart TD
    subgraph apps["apps/ 命令行入口"]
        A1[capture.py]
        A2[scene_check.py]
        A3[dataset_check.py]
        A4[probe_units.py]
        A5[initial_guess.py]
        A6[to_armgs.py]
        A7[solve.py]
        A8[visualize.py]
    end

    subgraph core["src/handeye 核心库"]
        C1["capture.py<br/>CaptureSession"]
        C2["scene.py<br/>场景指标"]
        C3["metrics.py<br/>重合度/质量表"]
        C4["armgs_io.py<br/>数据集读写"]
        C5["solver.py<br/>调用 calibrate"]
        C6["schema.py<br/>数据契约"]
        C7["cloud.py / geometry.py / board.py"]
        C8["initial.py / viz.py / io.py / config.py"]
    end

    subgraph dev["设备适配层"]
        D1["ros_capture.py<br/>RosCaptureSource"]
        D2["ArmGS calibrate<br/>（外部二进制）"]
    end

    A1 --> C1
    A2 --> C2
    A3 --> C3
    A4 --> D1
    A5 --> C8
    A6 --> C4
    A7 --> C5
    A7 --> C3
    A8 --> C8

    C1 --> C7
    C1 --> C6
    C2 --> C7
    C3 --> C6
    C4 --> C6
    C4 --> C7
    C5 --> D2
    C1 -. "CaptureSource 接口" .-> D1
    A1 -.-> D1
    A2 -.-> D1
```

## 依赖规则

1. `apps/` 只做参数解析、调用库、打印；不放算法。
2. 核心库不 import ROS。ROS 消息只在 `ros_capture.py` 里解析成 dataclass：
   - `CameraInfo(width, height, K, D, frame_id, topic)`
   - `CloudSample(mono, wall, stamp, xyz, ...)`
   - `PoseSample(mono, wall, stamp, p, q)`
3. `capture.py` 只依赖 `CaptureSource` 协议，因此测试可以注入 `FakeSource`。
4. 数据契约集中在 `schema.py`：写之前 `validate`，读回来也 `validate`。

## 外部依赖

| 依赖 | 用途 | 说明 |
|---|---|---|
| Orbbec 相机驱动 | `/camera/depth/points` | 只消费话题，不直接调 SDK |
| PiPER ROS 驱动 | `/feedback/tcp_pose`、`/feedback/joint_states` | 只读，不发任何控制 |
| ArmGS `calibrate` | 共享外参 AA-ICP 求解 | 二进制路径由 `ARMGS_CALIBRATE` 或 `apps/solve.py --binary` 指定 |

`calibrate` 的最小构建（不装 Bazel）：

```bash
g++ -std=c++20 -O2 -I<ArmGS>/include -I/usr/include/eigen3 -I<nanoflann父目录> \
    <ArmGS>/apps/calibrate.cpp <ArmGS>/src/calibration_io.cpp <ArmGS>/src/hand_eye.cpp \
    -o tools/armgs_calibrate
```

## 关键接口

| 接口 | 输入 | 输出 | 失败方式 |
|---|---|---|---|
| `CaptureSource.spin/recent_clouds/pose` | — | 带时间戳的 `CloudSample`/`PoseSample` | 超时返回未就绪 |
| `capture_pair(...)` | source、目录、配置、tcp_offset | `meta` dict + 5 个文件 | 质量不达标返回 `None`，不落盘 |
| `schema.validate(meta)` | meta dict | 问题列表 | 空列表=通过 |
| `solver.run(...)` | 数据集目录、初值 | 矩阵 + rmse/匹配数 | 非零退出抛 `RuntimeError` |
| `metrics.evaluate(...)` | 位姿、点云、X | 逐帧重合度 | — |
