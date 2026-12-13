#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成“法兰→相机安装偏移”测量示意图（docs/measure_mount.png）。"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

plt.rcParams["font.family"] = ["Noto Sans CJK JP", "Droid Sans Fallback", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def arrow(ax, xy1, xy2, text, offset=(0, 0), color="crimson", rad=0.0):
    ax.add_patch(FancyArrowPatch(xy1, xy2, arrowstyle="<->", mutation_scale=14,
                                 color=color, lw=1.6,
                                 connectionstyle=f"arc3,rad={rad}"))
    ax.text((xy1[0] + xy2[0]) / 2 + offset[0], (xy1[1] + xy2[1]) / 2 + offset[1],
            text, color=color, fontsize=12, ha="center", va="center",
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.2))

# ---------------- 侧视图 ----------------
ax1.set_xlim(-0.6, 3.6)
ax1.set_ylim(-1.6, 1.6)
ax1.set_aspect("equal")
ax1.axis("off")
ax1.set_title("侧视：量 dz、dy", fontsize=15)

# 法兰端面
ax1.plot([0, 0], [-1.2, 1.2], color="black", lw=4)
for y in (-1.2, 1.2):
    ax1.plot([0, -0.12], [y, y + 0.12], color="black", lw=1)
ax1.text(-0.12, 1.42, "法兰端面", fontsize=12, ha="left")

# 工具轴
ax1.annotate("", xy=(2.9, 0), xytext=(0, 0),
             arrowprops=dict(arrowstyle="->", color="tab:blue", lw=2))
ax1.text(2.85, 0.12, "+Z_F（工具轴）", color="tab:blue", fontsize=12)
ax1.text(0.06, -0.16, "法兰中心", fontsize=10, color="tab:blue")

# 相机（镜头朝右，玻璃面在 x=dz）
dz, dy = 2.15, -0.62
ax1.add_patch(Rectangle((dz - 0.95, dy - 0.42), 0.95, 0.84, fc="#dbeafe", ec="#1d4ed8", lw=2))
ax1.add_patch(Circle((dz, dy), 0.2, fc="#93c5fd", ec="#1d4ed8", lw=1.5))
ax1.text(dz - 0.5, dy - 0.62, "相机", fontsize=12, color="#1d4ed8", ha="center")
ax1.annotate("", xy=(dz + 0.55, dy), xytext=(dz + 0.22, dy),
             arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=2))
ax1.text(dz + 0.62, dy + 0.22, "+Z_C（光轴）", color="#1d4ed8", fontsize=11)
ax1.text(dz + 0.02, dy - 0.55, "前玻璃", color="#1d4ed8", fontsize=10, ha="center")

# dz / dy
ax1.plot([0, 3.3], [-1.35, -1.35], color="gray", lw=0.8, ls=":")
arrow(ax1, (0, -1.35), (dz, -1.35), "dz", offset=(0, -0.16))
ax1.plot([dz, dz], [-1.35, dy - 0.42], color="gray", lw=0.8, ls=":")
arrow(ax1, (dz + 1.25, 0), (dz + 1.25, dy), "dy", offset=(0.18, 0))
ax1.plot([0, 3.3], [0, 0], color="gray", lw=0.8, ls=":")

# ---------------- 正视图 ----------------
ax2.set_xlim(-1.6, 2.0)
ax2.set_ylim(-1.6, 1.8)
ax2.set_aspect("equal")
ax2.axis("off")
ax2.set_title("正视（沿 +Z_F 看过去）：量 dx、dy", fontsize=15)

ax2.add_patch(Circle((0, 0), 0.85, fc="#f3f4f6", ec="black", lw=3))
for ang in (45, 135, 225, 315):
    import numpy as np
    ax2.add_patch(Circle((0.62 * np.cos(np.radians(ang)), 0.62 * np.sin(np.radians(ang))),
                         0.07, color="black"))
ax2.annotate("", xy=(1.45, 0), xytext=(0, 0),
             arrowprops=dict(arrowstyle="->", color="tab:blue", lw=2))
ax2.text(1.5, -0.1, "+X_F", color="tab:blue", fontsize=12)
ax2.annotate("", xy=(0, 1.45), xytext=(0, 0),
             arrowprops=dict(arrowstyle="->", color="tab:blue", lw=2))
ax2.text(0.08, 1.5, "+Y_F", color="tab:blue", fontsize=12)
ax2.text(-0.85, -1.12, "法兰端面中心 = 原点", fontsize=11, color="tab:blue")

dx, dy2 = 0.62, 0.62
ax2.add_patch(Rectangle((dx - 0.32, dy2 - 0.28), 0.64, 0.56, fc="#dbeafe", ec="#1d4ed8", lw=2))
ax2.add_patch(Circle((dx, dy2), 0.17, fc="#93c5fd", ec="#1d4ed8", lw=1.5))
ax2.text(dx + 0.40, dy2 + 0.16, "相机", fontsize=11, color="#1d4ed8")
arrow(ax2, (0, -0.55), (dx, -0.55), "dx", offset=(0, -0.15))
arrow(ax2, (1.45, 0), (1.45, dy2), "dy", offset=(0.18, 0))
ax2.plot([0, dx], [-0.55, -0.55], color="gray", lw=0.8, ls=":")
ax2.plot([1.45, 1.45], [0, dy2], color="gray", lw=0.8, ls=":")

fig.suptitle("法兰→相机 偏移测量：dx / dy / dz（单位 mm）", fontsize=17)
fig.tight_layout()
out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "docs", "measure_mount.png")
fig.savefig(out, dpi=140)
print("saved", out)
