# handeye_ws —— 机械臂手眼标定（眼在手上，点云方法）

按 ArmGS 的组织方式重构：**模块化库 + 薄命令行入口 + 明确的数据契约 + 可离线验证的测试**。

```
apps/                 命令行入口（只解析参数、调库、打印）
src/handeye/          库：几何、点云、采集会话、数据集 IO、求解、指标、可视化
tests/                无硬件可跑的单元测试
docs/                 架构、数据契约、项目计划、验证记录
```

## 快速开始

```bash
cd handeye_ws
export PYTHONPATH=$PWD/src

# 1) 只读启动驱动（另开终端）与相机，确认 ROS_DOMAIN_ID=66
# 2) 场景体检
python3 apps/probe_units.py            # 复核点云单位/坐标系
python3 apps/scene_check.py --frames 60

# 3) 采集 10~12 帧（每次摆好按空格）
python3 apps/capture.py --out data/calib --name frame_000

# 4) 质量表
python3 apps/dataset_check.py data/calib --min-coverage 60

# 5) 转 ArmGS 格式并求解
python3 apps/to_armgs.py data/calib build/calib --max-z 0.7
python3 apps/solve.py build/calib --initial-yaml initial_F_C.yaml --validate

# 6) 叠加图
python3 apps/visualize.py data/calib build/calib/handeye_result.yaml
```

## 依赖

- ROS 2 Jazzy（仅采集相关模块需要）
- Python: numpy、scipy、opencv-python（`cv2.aruco` 需 4.6 legacy API）、PyYAML、matplotlib
- 求解器：ArmGS `calibrate` 二进制（见 `docs/architecture.md` 的“外部依赖”）

## 文档

- [架构与模块边界](docs/architecture.md)
- [数据契约（坐标/单位/时间/文件）](docs/data_contract.md)
- [项目计划：里程碑与任务卡](docs/project_plan.md)
- [验证记录](docs/validation.md)
