"""Paper figure F5: the void-trained detector on published fossil radargrams (A8, A9 detectors).

Left, the one crop whose pixels can be shown: Schettino et al. 2024, Fig 10, trace T1 (CC BY
4.0), the bone window and the host window from the same panel, each with the 25 detectors' median
in-column box and the authors' bone top. Right, every crop pair as numbers only: median detector
score in the bone column and in the host column, against the same detectors' median score on
their own synthetic voids. Garilli et al. 2023 is Elsevier, so its pixels stay local and only
the derived scores appear here.

Needs the local crops from ``python -m src.models.a8_real_anchor --cond void_a9 --suffix _a9``.

    python -m src.visualization.plot_a8_anchor   # writes results/figures/paper/f5_real_anchor.png
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.config import RESULTS_DIR

ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT / "src" / "data" / "a8_crops.json"
CROPS = ROOT / "data" / "external" / "a8_crops_local"
TABLE = RESULTS_DIR / "tables" / "a8_real_anchor_a9.csv"
BOX = RESULTS_DIR / "tables" / "box_placement_void_a9.csv"
OUT = RESULTS_DIR / "figures" / "paper" / "f5_real_anchor.png"
SHOWN = "S10_T1"  # the only CC BY crop that passed the A8 exclusions
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
RED_BOX, GOLD = "#ec4647", "#f2b705"
LABELS = {
    "S10_T1": "Schettino Fig 10 T1",
    "G5_LID10002": "Garilli G5 LID10002",
    "G5_TID10017": "Garilli G5 TID10017",
    "G5_LID10012": "Garilli G5 LID10012",
    "G5_LID10001": "Garilli G5 LID10001",
}


def medians(rows: list[dict]) -> dict[tuple[str, str], dict[str, float]]:
    by = defaultdict(list)
    for r in rows:
        by[(r["crop"], r["kind"])].append(r)
    out = {}
    for k, rs in by.items():
        sc = np.array([float(r["score"]) for r in rs])
        hit = [r for r in rs if float(r["score"]) > 0]
        out[k] = {
            "score": float(np.median(sc)),
            "top_ns": float(np.median([float(r["top_ns"]) for r in hit])) if hit else np.nan,
            "bottom_ns": float(np.median([float(r["bottom_ns"]) for r in hit])) if hit else np.nan,
            "n_box": len(hit),
            "n": len(rs),
        }
    return out


def void_reference(path: Path = BOX) -> float:
    return float(
        np.median([float(r["score"]) for r in csv.DictReader(path.open()) if r["r"] == "void"])
    )


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    spec = json.loads(SPEC.read_text())
    crop = next(c for c in spec["crops"] if c["id"] == SHOWN)
    med = medians(list(csv.DictReader(TABLE.open())))
    ref = void_reference()
    t_ns, half_m = spec["window_ns"], spec["window_m"] / 2

    fig = plt.figure(figsize=(14, 5.6), dpi=150, facecolor="white")
    gs = fig.add_gridspec(1, 2, left=0.05, right=0.53, top=0.83, bottom=0.17, wspace=0.22)
    gr = fig.add_gridspec(1, 1, left=0.68, right=0.98, top=0.83, bottom=0.17)
    for i, kind in enumerate(("bone", "host")):
        ax = fig.add_subplot(gs[0, i])
        img = np.asarray(Image.open(CROPS / f"{SHOWN}__{kind}.png"))
        ax.imshow(img, cmap="gray", extent=(-half_m, half_m, t_ns, 0), aspect="auto")
        m = med[(SHOWN, kind)]
        if np.isfinite(m["top_ns"]):
            ax.plot(
                [0, 0], [m["top_ns"], m["bottom_ns"]], color=RED_BOX, lw=4, solid_capstyle="butt"
            )
        if kind == "bone":
            ax.axhline(crop["bone_top_ns"], color=GOLD, lw=1.5, ls="--")
            ax.text(
                -half_m + 0.01,
                crop["bone_top_ns"] - 0.25,
                "authors' bone top",
                color=GOLD,
                fontsize=9,
                fontweight="bold",
            )
        ax.set_xlabel("distance from window centre (m)", color=INK2, fontsize=9)
        if i == 0:
            ax.set_ylabel("two-way time (ns)", color=INK2, fontsize=9)
        ax.tick_params(colors=INK2, labelsize=8)
        name = "bone window" if kind == "bone" else "host window, same panel"
        ax.set_title(
            f"{name}\nmedian score {m['score']:.3f}, box on {m['n_box']}/{m['n']}",
            loc="left",
            color=INK,
            fontsize=10,
        )
    fig.text(
        0.05,
        0.90,
        "Schettino et al. 2024, Fig 10 T1 (CC BY 4.0), 400 MHz",
        color=INK,
        fontsize=10.5,
        fontweight="bold",
    )

    ax = fig.add_subplot(gr[0, 0])
    ids = [c["id"] for c in spec["crops"]]
    for j, cid in enumerate(ids):
        b, h = med[(cid, "bone")]["score"], med[(cid, "host")]["score"]
        ax.plot([h, b], [j + 0.12, j - 0.12], color="#bdbdbd", lw=1.5, zorder=1)
        ax.plot(b, j - 0.12, "o", color=BLUE, ms=9, mec="white", mew=1.5, zorder=3)
        ax.plot(h, j + 0.12, "s", color=ORANGE, ms=8, mec="white", mew=1.5, zorder=3)
    ax.axvline(ref, color=INK2, lw=1, ls="--")
    ax.text(
        ref - 0.01,
        -0.7,
        f"same detectors on their\nown synthetic voids ({ref:.2f})",
        ha="right",
        va="top",
        color=INK2,
        fontsize=9,
    )
    ax.set_yticks(range(len(ids)), [LABELS.get(c, c) for c in ids], fontsize=9, color=INK)
    ax.set_ylim(len(ids) - 0.5, -1.6)
    ax.set_xlim(0, 1)
    ax.set_xlabel(
        "median score in the column, 25 void-trained YOLOv8n (A9 folds)", color=INK2, fontsize=9
    )
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    handles = [
        plt.Line2D([], [], color=BLUE, marker="o", ls="", mec="white", ms=8, label="bone column"),
        plt.Line2D([], [], color=ORANGE, marker="s", ls="", mec="white", ms=7, label="host column"),
    ]
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=9, labelcolor=INK)
    ax.set_title("All five crop pairs, scores only", loc="left", color=INK, fontsize=10)
    wins = sum(med[(c, "bone")]["score"] > med[(c, "host")]["score"] for c in ids)
    fig.suptitle(
        "F5  On published fossil radargrams the void-trained detector doesn't find bone",
        x=0.05,
        ha="left",
        color=INK,
        fontsize=12.5,
        fontweight="bold",
    )
    fig.text(
        0.05,
        0.025,
        f"Bone scores above host on {wins} of {len(ids)} pairs. Red bar: median "
        "in-column box over the detectors that drew one. Garilli et al. 2023 pixels stay "
        "local (Elsevier); only derived scores are shown.\n"
        "None of these bones is read as "
        "denser than its host, so the box-slide prediction can't be tested on them (A8).",
        color=INK2,
        fontsize=9,
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, facecolor="white")
    plt.close(fig)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
