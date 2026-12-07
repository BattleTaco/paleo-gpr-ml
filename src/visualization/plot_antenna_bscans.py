"""A7 part 2 figure: antenna B-scans and where the 25 void-trained detectors put their boxes.

Rows: GSSI 1.5 GHz-like and MALA 1.2 GHz-like antenna, limestone host. Columns: void,
r = -0.2, r = -0.3. Each thin bar beside the image is one detector's box (highest-confidence box
containing the apex column), drawn as its time span. Dashed lines: predicted top and base echo
times at the apex (``results/tables/a7_ascan.csv``).

    python -m src.visualization.plot_antenna_bscans
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from src.config import RESULTS_DIR
from src.data.antenna_check import T_WINDOW_S, WORK

INK, INK2, ACCENT = "#191919", "#666666", "#c44e00"
SAVE_DPI = 120  # scripts/render_submission_figures.py raises it for print
KINDS = (("gssi1500", "GSSI 1.5 GHz-like"), ("mala1200", "MALA 1.2 GHz-like"))
TARGETS = (("void", "void"), ("rm020", "r = -0.2"), ("rm030", "r = -0.3, bone-like"))


def main(out: Path | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    t_end = T_WINDOW_S * 1e9
    det = list(csv.DictReader((RESULTS_DIR / "tables" / "a7_bscan_detect.csv").open()))
    pred = {
        (r["source"], r["target"]): r
        for r in csv.DictReader((RESULTS_DIR / "tables" / "a7_ascan.csv").open())
        if r["host"] == "limestone"
    }
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.6))
    for i, (kind, kname) in enumerate(KINDS):
        for j, (tt, tname) in enumerate(TARGETS):
            ax = axes[i, j]
            img = np.asarray(Image.open(WORK / "images" / f"{kind}__{tt}.png"))
            ax.imshow(img, cmap="gray", extent=(0, 1, t_end, 0), aspect="auto", vmin=0, vmax=255)
            rs = [r for r in det if r["source"] == kind and r["target"] == tt]
            rs.sort(key=lambda r: float(r["top_ns"]))
            for k, r in enumerate(rs):
                x = 1.03 + 0.012 * k
                ax.plot([x, x], [float(r["top_ns"]), float(r["bottom_ns"])], color=ACCENT, lw=1.2)
            p = pred.get((kind, "rm030" if tt == "void" else tt))
            if tt != "void" and p:
                for key, name in (("t_top_pred_ns", "top"), ("t_base_pred_ns", "base")):
                    y = float(p[key])
                    ax.axhline(y, xmax=1 / 1.36, color="#3a78c2", lw=1, ls=(0, (3, 2)))
                    ax.text(0.02, y - 0.12, name, color="#3a78c2", fontsize=8, va="bottom")
            ax.set_xlim(0, 1.36)
            ax.set_ylim(t_end, 0)
            ax.set_xticks([])
            ax.set_title(f"{kname}: {tname}", fontsize=10, color=INK, loc="left")
            if j == 0:
                ax.set_ylabel("time (ns)", color=INK2)
            else:
                ax.set_yticklabels([])
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
    fig.suptitle(
        "Real-antenna B-scans: where the 25 void-trained detectors put their box "
        "(orange bars, one per detector)",
        x=0.01,
        ha="left",
        fontsize=12,
        color=INK,
    )
    fig.tight_layout()
    out = out or RESULTS_DIR / "figures" / "a7_antenna_bscans_limestone.png"
    fig.savefig(out, dpi=SAVE_DPI)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
