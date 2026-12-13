"""可视化：多帧点云按外参变换到 base 的三视图叠加。"""

from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import cloud as cl
from . import schema


def overlay(dataset_dir: str, X: np.ndarray, out_path: str, stride: int = 5) -> str:
    dirs = schema.list_captures(dataset_dir)
    clouds = []
    for d in dirs:
        meta = schema.load(d)
        T = np.asarray(meta["robot"]["T_base_flange"], dtype=float)
        pts = cl.read_pcd(os.path.join(d, "cloud.pcd")).astype(np.float64)[::stride]
        M = T @ X
        clouds.append(pts @ M[:3, :3].T + M[:3, 3])
    if not clouds:
        raise ValueError("没有可画的数据")

    allp = np.vstack(clouds)
    near = allp[(allp[:, 0] > 0.1) & (allp[:, 0] < 2.0) & (np.abs(allp[:, 1]) < 1.2)]
    lo = np.percentile(near, 1, axis=0) - 0.05
    hi = np.percentile(near, 99, axis=0) + 0.05
    colors = plt.cm.tab20(np.linspace(0, 1, len(clouds)))

    views = [("Top  X-Y", 0, 1), ("Front  X-Z", 0, 2), ("Side  Y-Z", 1, 2)]
    fig, axes = plt.subplots(1, 3, figsize=(21, 7))
    for ax, (title, i, j) in zip(axes, views):
        for k, c in enumerate(clouds):
            ax.scatter(c[:, i], c[:, j], s=0.15, color=colors[k], alpha=0.35, linewidths=0)
        ax.set_title(f"{title}   ({len(clouds)} frames)", fontsize=14)
        ax.set_xlabel("xyz"[i] + " (m)")
        ax.set_ylabel("xyz"[j] + " (m)")
        ax.set_xlim(lo[i], hi[i])
        ax.set_ylim(lo[j], hi[j])
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
    fig.suptitle("Multi-view clouds in base_link after applying extrinsic", fontsize=16)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path
