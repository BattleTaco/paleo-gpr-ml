"""Showcase figures for the README and posts: a 16:9 hero image and an animated r sweep.

Both are drawn only from committed result tables and predictions (note 15, experiment_03), so
they can be regenerated exactly:

- ``hero.png``: physics sign vs r | void-trained detector AP vs r (IoU 0.5 and column hit) | the
  lens example (r = +0.2 vs -0.3 with label and detector boxes).
- ``r_sweep.gif``: one limestone cell stepped from r = +0.3 to -0.3, the detector's box beside
  the AP curves with a marker at the current r.

Colors are slots 1 and 2 of the dataviz reference palette (blue = IoU 0.5, orange = column hit),
both direct-labeled because orange sits under 3:1 contrast on white. One y axis per chart, 0 to 1.

    python -m src.visualization.showcase
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.config import PROCESSED_DATA_DIR, RESULTS_DIR

BLUE, ORANGE = "#257de0", "#f47230"  # reference palette slots 1 and 2
INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#4d4d4d"
GREEN_BOX, RED_BOX = "#00b894", "#ec4647"  # label box, detector box (palette slots 3 and 8)
CELL = "limestone_d013_r050_x23_f0800"
SWEEP = ("rp030", "rp020", "rp010", "rp005", "rm005", "rm010", "rm020", "rm030")
TABLES = RESULTS_DIR / "tables"
# A9 geometry-grouped folds are the reported protocol (experiment_03, A9).
CURVE_SUFFIX = "_a9_geomclust"
COND = "void_a9"
STUDY = "Controlled gprMax study  |  800 MHz  |  64 geometry cells  |  75 YOLOv8n detectors"


def _rows(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open()))


def physics_curve() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Median and 10-90% band of the apex correlation with the void, per r, 800 MHz, both hosts."""
    by_r = defaultdict(list)
    for r in _rows(TABLES / "gprmax_fidelity_sweep.csv"):
        if float(r["freq_mhz"]) == 800.0 and r["target_type"] not in ("void", "null"):
            by_r[round(float(r["r"]), 2)].append(float(r["corr_vs_void"]))
    rs = np.array(sorted(by_r))
    v = [np.array(by_r[k]) for k in rs]
    return (
        rs,
        np.array([np.median(x) for x in v]),
        np.array([np.percentile(x, 10) for x in v]),
        np.array([np.percentile(x, 90) for x in v]),
    )


def ap_curve(tag: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Host-mean AP per r at 800 MHz; band spans both hosts' 95% CIs (min lo, max hi)."""
    by_r = defaultdict(list)
    for r in _rows(TABLES / f"transfer_curve_{tag}{CURVE_SUFFIX}.csv"):
        if float(r["freq_mhz"]) == 800.0 and r["r"] != "void":
            by_r[float(r["r"])].append((float(r["point"]), float(r["lo"]), float(r["hi"])))
    rs = np.array(sorted(by_r))
    pts = [np.array(by_r[k]) for k in rs]
    return (
        rs,
        np.array([p[:, 0].mean() for p in pts]),
        np.array([p[:, 1].min() for p in pts]),
        np.array([p[:, 2].max() for p in pts]),
    )


def predictions(cond: str = COND) -> dict[str, dict]:
    out = {}
    for f in sorted((RESULTS_DIR / "transfer_cv" / cond).glob("fold*/seed0/predictions.jsonl")):
        for line in f.open():
            r = json.loads(line)
            if r["cell"] == CELL:
                out[r["target_type"]] = r
    return out


def _style(ax, ylabel: str | None = None) -> None:
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=INK2, labelsize=10)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.axvline(0, color="#bdbdbd", lw=1, ls=(0, (3, 3)))
    ax.set_xlabel(
        "signed reflection coefficient r   (r > 0 void-like, r < 0 bone-like)",
        color=INK2,
        fontsize=10,
    )
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=10)


def _split_plot(ax, rs, m, lo, hi, color) -> None:
    """Band and line drawn separately on each side of r = 0, where there is no data point."""
    for side in (rs < 0, rs > 0):
        ax.fill_between(rs[side], lo[side], hi[side], color=color, alpha=0.14, lw=0)
        ax.plot(rs[side], m[side], "-o", color=color, lw=2, ms=6.5, mec="white", mew=1.5)


def _title(ax, text: str) -> None:
    ax.set_title(text, loc="left", color=INK, fontsize=12.5, fontweight="bold", pad=10)


def draw_ap_panel(ax, marker_r: float | None = None) -> None:
    # Direct labels sit in clear space left of r = 0 (checked on the rendered figure).
    for tag, color, name, y in (
        ("iou05", BLUE, "AP at IoU 0.5", 0.03),
        ("hit", ORANGE, "AP, column hit", 0.64),
    ):
        rs, m, lo, hi = ap_curve(tag)
        _split_plot(ax, rs, m, lo, hi, color)
        ax.text(-0.31, y, name, color=INK, fontsize=10, fontweight="bold")
        if marker_r is not None:
            k = int(np.argmin(np.abs(rs - marker_r)))
            ax.plot(rs[k], m[k], "o", color=color, ms=13, mec=INK, mew=2, zorder=5)
    ax.set_ylim(0, 1.04)
    _style(ax, "average precision (void-trained detector)")


def draw_bscan(ax, tt: str, pred: dict, images: Path, title: str) -> None:
    from matplotlib.patches import Rectangle
    from PIL import Image

    img = np.asarray(Image.open(images / tt / "images" / f"{CELL}__{tt}.png"))
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    g = np.asarray(pred["gt"], float).reshape(-1, 4)[0]
    ax.add_patch(Rectangle(g[:2], g[2] - g[0], g[3] - g[1], fill=False, ec=GREEN_BOX, lw=2.2))
    if pred["scores"]:
        k = int(np.argmax(pred["scores"]))
        b = np.asarray(pred["boxes"], float).reshape(-1, 4)[k]
        ax.add_patch(
            Rectangle(
                b[:2], b[2] - b[0], b[3] - b[1], fill=False, ec=RED_BOX, lw=2.2, ls=(0, (4, 2))
            )
        )
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#bdbdbd")
    ax.text(
        0.015,
        0.97,
        title,
        transform=ax.transAxes,
        va="top",
        color=INK,
        fontsize=10.5,
        fontweight="bold",
        bbox={"fc": "white", "ec": "none", "alpha": 0.85, "pad": 3},
    )


def _box_key(fig, y: float) -> None:
    fig.text(0.700, y, "▬", color=GREEN_BOX, fontsize=14, va="center")
    fig.text(0.716, y, "label box (geometry)", color=INK2, fontsize=10, va="center")
    fig.text(0.830, y, "▬", color=RED_BOX, fontsize=14, va="center")
    fig.text(0.846, y, "detector's top box", color=INK2, fontsize=10, va="center")


def hero(out: Path, images: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor="white")
    fig.text(
        0.04,
        0.945,
        "Does reflection polarity break void-to-bone transfer in GPR detection?",
        color=INK,
        fontsize=20,
        fontweight="bold",
    )
    fig.text(0.04, 0.905, STUDY, color=INK2, fontsize=12)
    gs = fig.add_gridspec(
        2,
        4,
        left=0.05,
        right=0.97,
        top=0.82,
        bottom=0.17,
        wspace=0.35,
        hspace=0.28,
        width_ratios=[1, 1.15, 0.62, 0.62],
    )
    a = fig.add_subplot(gs[:, 0])
    _split_plot(a, *physics_curve(), NEUTRAL)
    a.set_ylim(-1.08, 1.08)
    _style(a, "top-echo correlation with the void echo (median, 10-90% band)")
    _title(a, "1  Physics: the sign flips at r = 0")
    b = fig.add_subplot(gs[:, 1])
    draw_ap_panel(b)
    _title(b, "2  Detector: IoU collapses, hits don't")
    pred = predictions()
    for row, (tt, label) in enumerate(
        (("rp020", "r = +0.20 (void-like)"), ("rm030", "r = -0.30 (dense, bone-like)"))
    ):
        ax = fig.add_subplot(gs[row, 2:])
        draw_bscan(ax, tt, pred[tt], images, label)
        ax.set_aspect("auto")
        if row == 0:
            _title(ax, "3  Why: it boxes the strongest echo")
    _box_key(fig, 0.135)
    fig.text(
        0.04,
        0.085,
        "The void-trained detector finds dense targets in the right place (column hit 0.81 to "
        "0.93 at r = -0.2) but anchors its box on the lens-focused base echo.",
        color=INK,
        fontsize=12,
    )
    fig.text(
        0.04,
        0.050,
        "A control trained on envelope images (no sign at all) shows the same pattern: the gap "
        "is echo geometry, not polarity. Pre-registered, geometry-grouped CV, 16-group bootstrap.",
        color=INK,
        fontsize=12,
    )
    fig.text(
        0.04,
        0.015,
        "Synthetic controlled study. On published fossil radargrams the detector does not find "
        "bone (A8).",
        color=INK2,
        fontsize=10,
        style="italic",
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=100, facecolor="white")
    plt.close(fig)


def sweep_gif(out: Path, images: Path, ms_per_frame: int = 1100) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    pred = predictions()
    r_of = {tt: float(pred[tt]["r"]) for tt in SWEEP}
    frames = []
    for tt in SWEEP:
        fig = plt.figure(figsize=(12, 6), dpi=90, facecolor="white")
        fig.text(
            0.03,
            0.93,
            "A void-trained GPR detector, stepped from void-like to bone-like",
            color=INK,
            fontsize=16,
            fontweight="bold",
        )
        fig.text(0.03, 0.885, f"{STUDY}  |  one limestone cell shown", color=INK2, fontsize=10)
        gs = fig.add_gridspec(
            1,
            2,
            left=0.04,
            right=0.97,
            top=0.80,
            bottom=0.17,
            wspace=0.18,
            width_ratios=[0.85, 1.15],
        )
        ax = fig.add_subplot(gs[0, 0])
        draw_bscan(ax, tt, pred[tt], images, f"r = {r_of[tt]:+.2f}")
        ax.set_aspect("auto")
        bx = fig.add_subplot(gs[0, 1])
        draw_ap_panel(bx, marker_r=r_of[tt])
        fig.text(0.04, 0.06, "▬", color=GREEN_BOX, fontsize=13, va="center")
        fig.text(0.06, 0.06, "label box", color=INK2, fontsize=10, va="center")
        fig.text(0.15, 0.06, "▬", color=RED_BOX, fontsize=13, va="center")
        fig.text(0.17, 0.06, "detector's top box", color=INK2, fontsize=10, va="center")
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
        plt.close(fig)
    durations = [ms_per_frame] * len(frames)
    durations[0] = durations[-1] = 2 * ms_per_frame
    pal = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f in frames]
    out.parent.mkdir(parents=True, exist_ok=True)
    pal[0].save(
        out, save_all=True, append_images=pal[1:], duration=durations, loop=0, optimize=True
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--images", type=Path, default=PROCESSED_DATA_DIR / "synthetic" / "a1_full_images"
    )
    p.add_argument("--out-dir", type=Path, default=RESULTS_DIR / "figures" / "showcase")
    a = p.parse_args()
    hero(a.out_dir / "hero.png", a.images)
    sweep_gif(a.out_dir / "r_sweep.gif", a.images)
    for f in ("hero.png", "r_sweep.gif"):
        print(f"wrote {a.out_dir / f} ({(a.out_dir / f).stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
