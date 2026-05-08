#!/usr/bin/env python3
"""
Generate Figure 2 — Formal Task Representation.

Content:
  - Input tensor structure (x_traj, x_additional with dimensions)
  - Multi-user setting (User 1..U → Global dataset → DataLoader → Batch)
  - Feature type blocks: Temporal / Spatial / Motion on tensors

Layout (plan):
  - Top: Multi-user → Global dataset → Batch; Batch splits into two tensors.
  - Bottom: x_traj and x_additional with T/S/M blocks and dimension labels.

Output: figure2_formal_task_representation.png (and .pdf if needed)
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import os

# Output directory (same as script)
FIG_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_PNG = os.path.join(FIG_DIR, "figure2_formal_task_representation.png")
OUTPUT_PDF = os.path.join(FIG_DIR, "figure2_formal_task_representation.pdf")

# Colors (T/S/M and neutral)
COLOR_TEMPORAL = "#4A90D9"   # blue
COLOR_SPATIAL  = "#7CB342"   # green
COLOR_MOTION   = "#FF8F00"   # orange
COLOR_BOX      = "#E0E0E0"
COLOR_ARROW    = "#424242"
COLOR_TEXT     = "#212121"

# Dimensions from plan
F_TRAJ = 5   # base: long, lat, distance_2_home, minute; + optional momentum/bearing
DAYS, SLOTS = 16, 26
BATCH_SIZE = 32


def draw_arrow(ax, start, end, style="-|>", lw=1.2, color=COLOR_ARROW):
    ax.annotate(
        "", xy=end, xytext=start,
        arrowprops=dict(arrowstyle=style, color=color, lw=lw),
        annotation_clip=False,
    )


def main():
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 14)
    ax.set_aspect("equal")
    ax.axis("off")

    y_top = 13.2
    box_h, box_w = 0.55, 0.9
    gap = 0.15

    # ----- Section 1: Multi-user -----
    ax.text(5, y_top + 0.3, "Figure 2 — Formal Task Representation", ha="center", fontsize=14, fontweight="bold")
    ax.text(5, y_top, "Multi-user", ha="center", fontsize=11, fontweight="bold")
    y = y_top - 0.35
    users = ["User 1", "User 2", "...", "User U"]
    n = len(users)
    total_w = n * box_w + (n - 1) * gap
    x0 = 5 - total_w / 2 + box_w / 2 + (n - 1) * (box_w + gap) / 2
    xs = [1.8, 3.2, 4.5, 5.8, 7.2]
    for i, label in enumerate(users):
        x = xs[i]
        rect = FancyBboxPatch((x - box_w/2, y - box_h/2), box_w, box_h, boxstyle="round,pad=0.02", facecolor=COLOR_BOX, edgecolor="gray")
        ax.add_patch(rect)
        ax.text(x, y, label, ha="center", va="center", fontsize=9)

    # Arrow: users → Global dataset
    y_next = y - 0.9
    draw_arrow(ax, (5, y - box_h/2 - 0.05), (5, y_next + 0.35))
    rect_global = FancyBboxPatch((3.2, y_next - 0.28), 3.6, 0.56, boxstyle="round,pad=0.02", facecolor="#BBDEFB", edgecolor="gray")
    ax.add_patch(rect_global)
    ax.text(5, y_next, "Global dataset (train / val)", ha="center", va="center", fontsize=10)

    # Arrow: Global → DataLoader
    y_dl = y_next - 0.75
    draw_arrow(ax, (5, y_next - 0.28 - 0.05), (5, y_dl + 0.35))
    rect_dl = FancyBboxPatch((3.6, y_dl - 0.28), 2.8, 0.56, boxstyle="round,pad=0.02", facecolor="#C8E6C9", edgecolor="gray")
    ax.add_patch(rect_dl)
    ax.text(5, y_dl, "DataLoader", ha="center", va="center", fontsize=10)

    # Arrow: DataLoader → Batch
    y_batch = y_dl - 0.75
    draw_arrow(ax, (5, y_dl - 0.28 - 0.05), (5, y_batch + 0.4))
    rect_batch = FancyBboxPatch((3.4, y_batch - 0.35), 3.2, 0.7, boxstyle="round,pad=0.02", facecolor="#FFE0B2", edgecolor="gray")
    ax.add_patch(rect_batch)
    ax.text(5, y_batch, "Batch (B=32, mixed users)", ha="center", va="center", fontsize=10)

    # ----- Section 2: Batch splits into x_traj and x_additional -----
    y_split = y_batch - 0.95
    draw_arrow(ax, (5, y_batch - 0.35 - 0.05), (5, y_split + 0.5))
    ax.text(2.8, y_split + 0.25, "x_traj", ha="center", fontsize=10, fontweight="bold")
    ax.text(7.2, y_split + 0.25, "x_additional", ha="center", fontsize=10, fontweight="bold")
    draw_arrow(ax, (5, y_split + 0.2), (2.8, y_split - 0.1))
    draw_arrow(ax, (5, y_split + 0.2), (7.2, y_split - 0.1))

    # Tensor blocks (2D view: days × slots, feature dim as thickness/color strips)
    tensor_h = 1.0
    tensor_w = 1.8
    y_tensor = y_split - 0.6

    # x_traj: [16, 26, F_traj] with Spatial / Temporal / Motion strips
    x_traj_center = 2.8
    # box for full tensor
    rect_traj = FancyBboxPatch(
        (x_traj_center - tensor_w/2, y_tensor - tensor_h/2), tensor_w, tensor_h,
        boxstyle="round,pad=0.02", facecolor="white", edgecolor="gray", linewidth=1.2
    )
    ax.add_patch(rect_traj)
    # Feature strips (vertical bands): Spatial (3) | Temporal (1) | Motion (1 optional)
    # Normalize: 3 + 1 + 1 = 5 for F_traj=5
    w_sp = 3/5 * tensor_w
    w_tm = 1/5 * tensor_w
    w_mo = 1/5 * tensor_w
    left = x_traj_center - tensor_w/2
    ax.add_patch(mpatches.Rectangle((left, y_tensor - tensor_h/2), w_sp, tensor_h, facecolor=COLOR_SPATIAL, alpha=0.7, edgecolor="none"))
    ax.add_patch(mpatches.Rectangle((left + w_sp, y_tensor - tensor_h/2), w_tm, tensor_h, facecolor=COLOR_TEMPORAL, alpha=0.7, edgecolor="none"))
    ax.add_patch(mpatches.Rectangle((left + w_sp + w_tm, y_tensor - tensor_h/2), w_mo, tensor_h, facecolor=COLOR_MOTION, alpha=0.7, edgecolor="none"))
    ax.text(x_traj_center, y_tensor - tensor_h/2 - 0.22, "[16, 26, F_traj]", ha="center", fontsize=9, color=COLOR_TEXT)
    ax.text(left + w_sp/2, y_tensor + tensor_h/2 + 0.12, "S", fontsize=9, ha="center", fontweight="bold")
    ax.text(left + w_sp + w_tm/2, y_tensor + tensor_h/2 + 0.12, "T", fontsize=9, ha="center", fontweight="bold")
    ax.text(left + w_sp + w_tm + w_mo/2, y_tensor + tensor_h/2 + 0.12, "M", fontsize=9, ha="center", fontweight="bold")

    # x_additional: [16, 26, 10] — all Temporal
    x_add_center = 7.2
    rect_add = FancyBboxPatch(
        (x_add_center - tensor_w/2, y_tensor - tensor_h/2), tensor_w, tensor_h,
        boxstyle="round,pad=0.02", facecolor=COLOR_TEMPORAL, alpha=0.5, edgecolor="gray", linewidth=1.2
    )
    ax.add_patch(rect_add)
    ax.text(x_add_center, y_tensor, "Temporal\n(calendar)", ha="center", va="center", fontsize=9)
    ax.text(x_add_center, y_tensor - tensor_h/2 - 0.22, "[16, 26, 10]", ha="center", fontsize=9, color=COLOR_TEXT)

    # ----- Legend: T / S / M -----
    leg_s = mpatches.Patch(facecolor=COLOR_SPATIAL, alpha=0.8, edgecolor="gray", label="Spatial (long, lat, distance_2_home)")
    leg_t = mpatches.Patch(facecolor=COLOR_TEMPORAL, alpha=0.8, edgecolor="gray", label="Temporal (minute, holiday, weekday, timeslot, Time2Vec)")
    leg_m = mpatches.Patch(facecolor=COLOR_MOTION, alpha=0.8, edgecolor="gray", label="Motion (momentum, bearing)")
    ax.legend(handles=[leg_s, leg_t, leg_m], loc="lower center", fontsize=8, framealpha=0.9)

    # ----- Caption -----
    caption = (
        "Input tensors: x_traj (B, 16, 26, F_traj), x_additional (B, 16, 26, 10). "
        "Samples from multiple users are combined; each batch may contain samples from different users. "
        "Temporal also includes Time2Vec positional encoding in the model."
    )
    fig.text(0.5, 0.02, caption, ha="center", fontsize=8)

    os.makedirs(FIG_DIR, exist_ok=True)
    plt.savefig(OUTPUT_PNG, dpi=150, bbox_inches="tight")
    plt.savefig(OUTPUT_PDF, bbox_inches="tight")
    plt.close()
    print(f"Saved: {OUTPUT_PNG}")
    print(f"Saved: {OUTPUT_PDF}")


if __name__ == "__main__":
    main()
