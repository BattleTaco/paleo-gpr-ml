"""Paper A figure F6: the Schettino check (gate check 4) in the paper style.

    python -m src.visualization.plot_f6_fidelity --work-dir data/processed/synthetic/fidelity

Same traces as `results/figures/gprmax_fidelity_schettino_triplet.png`, read from the cached
gprMax runs of `check_gprmax_fidelity.schettino_scenes` (nothing is re-simulated if the cache is
there). Columns: porous bone (eps 2.5), fluorapatite (9), iron-mineralized (15); rows: the slab
alone, and on a 1 cm Mn-oxide layer. Each panel: FDTD trace minus the empty run, the exact 1D
prediction, the gate window (shaded) and the gated number, r with 1D (gate r >= 0.90). The
spike-readout string and the hand-written string are printed as reports only; the hand string
for iron bone on Mn oxide was wrong (note 15, D3), and the panel says so instead of hiding it.
Nothing here is new; it's the gate's own output, redrawn.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.data.check_gprmax_fidelity import (
    SCHETTINO_MIN_CORR_1D,
    SCHETTINO_VARIANTS,
    SCHETTINO_WINDOW_NS,
    schettino_scenes,
)

OUT = Path("results/figures/paper/f6_fidelity_schettino.png")
COLS = [("porous_e2p5", "porous bone, eps 2.5"), ("bone_e9", "fluorapatite bone, eps 9"),
        ("bone_e15", "iron-mineralized bone, eps 15")]
ROWS = [("", "slab alone"), ("_mn", "on 1 cm Mn oxide (eps 65)")]
INK, INK2, GRID = "#222222", "#555555", "#e5e5e5"
FDTD, ONED = "#1f4e79", "#d9822b"


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, required=True)
    a = ap.parse_args()
    p = schettino_scenes(a.work_dir, full_width=False)
    dt_ns = p["dt"] * 1e9
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.2), sharex=True, sharey=True)
    for c, (base, title) in enumerate(COLS):
        for r, (suf, rname) in enumerate(ROWS):
            n = base + suf
            ax = axes[r, c]
            tr = p["traces"][n]
            t = np.arange(tr.size) * dt_ns
            s = np.abs(tr).max()
            ax.axvspan(*SCHETTINO_WINDOW_NS, color="#f2f2f2", lw=0, zorder=0)
            ax.axhline(0, color="#bdbdbd", lw=0.8)
            ax.plot(t, tr / s, color=FDTD, lw=1.6, label="gprMax (FDTD)")
            if n in p.get("predicted", {}):
                ax.plot(t, p["predicted"][n] / s, color=ONED, lw=1.3, ls="--", label="exact 1D")
            seq = " ".join(x for x, _, _ in p[f"{n}_sequence"])
            exp = SCHETTINO_VARIANTS[n][2]
            c1d = p.get(f"{n}_corr_1d")
            ok = "" if seq == exp else "  (hand string wrong, D3)"
            ax.text(0.02, 0.97, f"r with 1D {c1d:.3f}  (gate >= {SCHETTINO_MIN_CORR_1D:.2f})\n"
                    f"spikes {seq}; hand {exp}{ok}", transform=ax.transAxes, va="top",
                    fontsize=8, color=INK2)
            ax.set_ylim(-1.15, 1.6)
            ax.set_xlim(5.5, 12.5)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(colors=INK2, labelsize=9)
            ax.grid(axis="x", color=GRID, lw=0.8)
            if r == 0:
                ax.set_title(title, fontsize=10.5, color=INK)
            if c == 0:
                ax.set_ylabel(f"{rname}\nnormalised amplitude", fontsize=9, color=INK2)
            if r == 1:
                ax.set_xlabel("time (ns)", fontsize=9, color=INK2)
    axes[0, 0].legend(fontsize=8, loc="lower right", frameon=False)
    fig.suptitle("Fidelity gate, check 4: a 4 cm bone slab at 30 cm in eps 4.5 sediment, 400 MHz "
                 "(Schettino et al. 2024 setting). Shaded: gate window.", fontsize=11, color=INK)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, facecolor="white")
    print("->", OUT)


if __name__ == "__main__":
    main()
