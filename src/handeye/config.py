"""配置：话题、采集阈值、场景检查参数。

所有"魔法数字"集中在这里，便于评审与复现。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Topics:
    cloud: str = "/camera/depth/points"
    info: str = "/camera/depth/camera_info"
    pose: str = "/feedback/tcp_pose"
    joints: str = "/feedback/joint_states"
    arm_node: str = "/agx_arm_ctrl_single_node"


@dataclass(frozen=True)
class CaptureConfig:
    frames: int = 30
    discard: int = 5
    hold_s: float = 0.7                 # 稳定后再等
    stable_window_s: float = 0.5        # 判定静止的窗口
    stable_max_deg: float = 0.05        # 单关节最大变化
    jitter_mm: float = 3.0              # ROI 时间抖动上限
    max_range_m: float = 1.5            # ROI 与抖动统计的距离上限
    edge_grad_m: float = 0.01           # 深度边缘阈值（m/px）
    min_points: int = 50000             # 单帧最少点数
    min_coverage_pct: float = 0.0       # 有效像素比例下限，0 表示不检查
    allow_bad: bool = False             # 质量不达标也保存


@dataclass(frozen=True)
class SceneConfig:
    frames: int = 60
    max_range_m: float = 1.5
    edge_grad_m: float = 0.01
    max_motion_mm: float = 0.5          # 采集期间法兰允许的最大偏移
