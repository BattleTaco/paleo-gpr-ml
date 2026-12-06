"""Paper figure F1: what the controlled set looks like, and the polarity flip it was built around.

Top row: one limestone cell (depth 0.13 m, radius 0.05 m, 800 MHz) as the detector sees it, from
a void through to a dense, bone-like target, with the geometric label box. Bottom left: the apex
trace of the scattered field (target minus null), void against the densest target, which shows
both halves of the story: the top echo flips sign, and the dense target's base echo is the
strongest arrival (the lens). Bottom right: the physics readout over all 64 cells, the top echo's
correlation with the void echo against signed r.

    python -m src.visualization.plot_f1_examples   # writes results/figures/paper/f1_examples.png
"""

from __future__ import annotations

import numpy as np

from src.config import PROCESSED_DATA_DIR, RESULTS_DIR
from src.visualization.showcase import (
    CELL,
    GREEN_BOX,
    INK,
    INK2,
    NEUTRAL,
    _split_plot,
    _style,
    physics_curve,
    predictions,
)

A1 = PROCESSED_DATA_DIR / "synthetic" / "a1_full"
IMAGES = PROCESSED_DATA_DIR / "synthetic" / "a1_full_images"
OUT = RESULTS_DIR / "figures" / "paper" / "f1_examples.png"
ROW = (
    ("void", "void, r = +0.49"),
    ("rp020", "r = +0.20"),
    ("rm005", "r = -0.05"),
    ("rm020", "r = -0.20"),
    ("rm030", "r = -0.30, bone-like"),
)
BLUE, ORANGE = "#257de0", "#f47230"


def apex_scattered(tt: str) -> tuple[np.ndarray, np.ndarray]:
    """Centre trace of target minus null for CELL, with its time axis in ns."""
    from src.data.process_gprmax_output import merged_bscan_path, read_merged_bscan

    b, dt = read_merged_bscan(merged_bscan_path(A1, f"{CELL}__{tt}"))
    n, _ = read_merged_bscan(merged_bscan_path(A1, f"{CELL}__null"))
    s = (b - n)[:, b.shape[1] // 2]
    return np.arange(s.size) * dt * 1e9, s / np.abs(s).max()


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from PIL import Image

    pred = predictions("void_a9")
    fig = plt.figure(figsize=(15, 8.2), dpi=150, facecolor="white")
    top = fig.add_gridspec(1, len(ROW), left=0.04, right=0.98, top=0.86, bottom=0.53, wspace=0.06)
    for i, (tt, label) in enumerate(ROW):
        ax = fig.add_subplot(top[0, i])
        img = np.asarray(Image.open(IMAGES / tt / "images" / f"{CELL}__{tt}.png"))
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        g = np.asarray(pred[tt]["gt"], float).reshape(-1, 4)[0]
        ax.add_patch(Rectangle(g[:2], g[2] - g[0], g[3] - g[1], fill=False, ec=GREEN_BOX, lw=2))
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#bdbdbd")
        ax.set_title(label, loc="left", color=INK, fontsize=10.5, fontweight="bold")
    fig.text(
        0.04,
        0.905,
        "a  One geometry cell, limestone host, 800 MHz: void-like to "
        "bone-like (green: geometric label box)",
        color=INK,
        fontsize=11.5,
        fontweight="bold",
    )

    bot = fig.add_gridspec(
        1, 2, left=0.06, right=0.98, top=0.42, bottom=0.08, wspace=0.18, width_ratios=[1.35, 1]
    )
    ax = fig.add_subplot(bot[0, 0])
    for tt, color, name in (("void", BLUE, "void"), ("rm030", ORANGE, "r = -0.30")):
        t, s = apex_scattered(tt)
        ax.plot(t, s, color=color, lw=1.6, label=name)
    ax.set_xlim(1.5, 9.0)
    ax.annotate(
        "top echo, opposite signs",
        xy=(3.3, 0.5),
        xytext=(4.3, 0.85),
        color=INK2,
        fontsize=9.5,
        arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8},
    )
    ax.annotate(
        "dense target's base echo",
        xy=(7.0, 0.95),
        xytext=(5.0, 0.62),
        color=INK2,
        fontsize=9.5,
        arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8},
    )
    ax.axhline(0, color="#bdbdbd", lw=0.8)
    _style(ax, "scattered field at the apex (normalized)")
    ax.set_xlabel("two-way time (ns)", color=INK2, fontsize=10)
    ax.legend(frameon=False, fontsize=9.5, loc="lower left", labelcolor=INK)
    ax.set_title(
        "b  Apex trace: the top echo flips, and the dense target's base echo dominates",
        loc="left",
        color=INK,
        fontsize=11.5,
        fontweight="bold",
    )
    bx = fig.add_subplot(bot[0, 1])
    _split_plot(bx, *physics_curve(), NEUTRAL)
    bx.set_ylim(-1.08, 1.08)
    _style(bx, "top-echo correlation with the void echo")
    bx.set_xlabel(
        "signed reflection coefficient r  (r > 0 void-like, r < 0 bone-like)",
        color=INK2,
        fontsize=10,
    )
    bx.set_title(
        "c  All 64 cells: the sign follows r",
        loc="left",
        color=INK,
        fontsize=11.5,
        fontweight="bold",
    )
    fig.suptitle(
        "F1  The controlled gprMax set and the polarity flip",
        x=0.04,
        ha="left",
        color=INK,
        fontsize=13,
        fontweight="bold",
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, facecolor="white")
    plt.close(fig)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
