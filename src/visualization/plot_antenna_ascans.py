"""A7 figure: scattered A-scans over the apex, three sources, limestone host.

One column per source (GSSI 1.5 GHz-like, MALA 1.2 GHz-like, 3D dipole). Traces are
target minus null, one shared scale per column. Ticks mark the top and base echo times
predicted from the void-calibrated antenna delay (``results/tables/a7_ascan.csv``).

    python -m src.visualization.plot_antenna_ascans
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from src.config import PROCESSED_DATA_DIR, RESULTS_DIR
from src.data.antenna_check import ANTENNAS, cells_from_manifest
from src.models.antenna_readout import scattered

INK, INK2 = "#191919", "#666666"
SAVE_DPI = 130  # scripts/render_submission_figures.py raises it for print
TITLES = {
    "gssi1500": "GSSI 1.5 GHz-like antenna",
    "mala1200": "MALA 1.2 GHz-like antenna",
    "dipole1500": "3D dipole, 1.5 GHz (control)",
}
TARGETS = (
    ("void", "void, r = +0.49"),
    ("rp020", "r = +0.2"),
    ("rm020", "r = -0.2"),
    ("rm030", "r = -0.3, bone-like"),
)


def main(host: str = "limestone", out: Path | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cells = {
        c.target: c
        for c in cells_from_manifest(
            PROCESSED_DATA_DIR / "synthetic" / "a1_full" / "manifest.csv", hosts=(host,)
        )
    }
    pred = {
        (r["source"], r["target"]): r
        for r in csv.DictReader((RESULTS_DIR / "tables" / "a7_ascan.csv").open())
        if r["host"] == host
    }
    fig, axes = plt.subplots(1, 3, figsize=(12, 5.2), sharey=True)
    for ax, kind in zip(axes, ANTENNAS):
        traces = {tt: scattered(cells[tt], cells["null"], kind) for tt, _ in TARGETS}
        scale = max(np.abs(s).max() for s, _ in traces.values())
        for k, (tt, label) in enumerate(TARGETS):
            s, dt = traces[tt]
            t = np.arange(s.size) * dt * 1e9
            off = -1.2 * k
            ax.plot(t, s / scale * 0.55 + off, color=INK, lw=1.1)
            ax.text(11.8, off + 0.25, label, ha="right", fontsize=9, color=INK2)
            p = pred.get((kind, tt))
            if p and tt.startswith("rm"):
                for key, name in (("t_top_pred_ns", "top"), ("t_base_pred_ns", "base")):
                    x = float(p[key])
                    ax.plot([x, x], [off - 0.5, off + 0.5], color="#c44e00", lw=1, ls=(0, (2, 2)))
                    ax.text(x, off - 0.62, name, ha="center", va="top", fontsize=8, color="#c44e00")
                ax.text(
                    0.2,
                    off + 0.25,
                    f"base/top {float(p['base_over_top']):.2f}",
                    fontsize=9,
                    color=INK,
                )
        ax.set_title(TITLES[kind], fontsize=11, color=INK, loc="left")
        ax.set_xlim(0, 12)
        ax.set_xlabel("time (ns)", color=INK2)
        ax.set_yticks([])
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
    fig.suptitle(
        f"The lens survives a real antenna: scattered A-scans over the apex, {host} host "
        "(dashed: predicted top and base echo)",
        x=0.01,
        ha="left",
        fontsize=12,
        color=INK,
    )
    fig.tight_layout()
    out = out or RESULTS_DIR / "figures" / f"a7_antenna_ascans_{host}.png"
    fig.savefig(out, dpi=SAVE_DPI)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
