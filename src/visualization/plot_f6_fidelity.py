"""Paper figure F6: gprMax against an exact 1D prediction on Schettino-style stratigraphy.

This is check 4 of the fidelity gate (experiment_03 section 3.2, note 15 D3). It uses a 400 MHz
A-scan over a 4 cm slab at 30 cm depth in eps 4.5 sediment, with and without a 1 cm Mn-oxide layer
(eps 65) underneath. Each panel overlays the FDTD trace (target minus empty ground) on the exact 1D
layered prediction and gives their correlation, the gated number (r >= 0.90 inside the shaded
6 to 11.5 ns window). The spike-readout string is a report only; where the hand-written string I
started with disagrees (iron bone on Mn oxide, note 15 D3: the hand string was wrong, the 1D model
agrees with FDTD) the panel says so. The porous row is Schettino et al. (2024)'s case
(bone below host, the + - + triplet). The dense rows are the case the transfer study is about.

The traces come from the cached runs in ``data/processed/synthetic/fidelity``. If a run is
missing, ``schettino_scenes`` reruns it, which takes a few seconds per variant on CPU.

    python -m src.visualization.plot_f6_fidelity
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.config import PROCESSED_DATA_DIR, RESULTS_DIR
from src.data.check_gprmax_fidelity import (
    SCHETTINO_MIN_CORR_1D,
    SCHETTINO_VARIANTS,
    SCHETTINO_WINDOW_NS,
)
from src.visualization.paper_figures import BLUE, GRID, INK, INK2

ROWS = (
    ("porous_e2p5", "porous_e2p5_mn", "Porous bone, eps 2.5 (below host, Schettino's case)"),
    ("bone_e9", "bone_e9_mn", "Fluorapatite bone, eps 9 (above host)"),
    ("bone_e15", "bone_e15_mn", "Iron-mineralized bone, eps 15 (above host)"),
)
COLS = ("slab alone", "slab on 1 cm Mn oxide (eps 65)")


SETTLED_MISMATCH = {"bone_e15_mn"}  # note 15 D3: the hand string was wrong, 1D agrees with FDTD


def hand_note(p: dict, name: str) -> str:
    """Second label line when the spike readout disagrees with the hand-written string.

    Only the mismatch note 15 D3 settled is called a wrong hand string. Any other mismatch is
    flagged as unexplained, so a rerun can't quietly borrow D3's explanation.
    """
    seq = p.get(f"{name}_sequence")
    if not seq:
        return ""
    got = " ".join(s for s, _, _ in seq)
    hand = SCHETTINO_VARIANTS[name][2]
    if got == hand:
        return ""
    why = "was wrong (D3)" if name in SETTLED_MISMATCH else "differs, unexplained"
    return f"\nspikes {got}; hand string {hand} {why}"


def draw(p: dict, out: Path, t_lim: tuple[float, float] = (5.5, 12.5)) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dt_ns = p["dt"] * 1e9
    fig, axes = plt.subplots(
        len(ROWS), 2, figsize=(10, 2.3 * len(ROWS) + 1.1), dpi=150, sharex=True, sharey=True
    )
    for i, (a, b, row_title) in enumerate(ROWS):
        for j, name in enumerate((a, b)):
            ax = axes[i, j]
            tr = p["traces"][name]
            t = np.arange(tr.size) * dt_ns
            scale = np.abs(tr).max()
            ax.axvspan(*SCHETTINO_WINDOW_NS, color="#f2f2f2", lw=0, zorder=0)
            ax.axhline(0, color=GRID, lw=0.8)
            ax.plot(t, tr / scale, color=INK, lw=1.4, label="gprMax (target minus empty)")
            if name in p.get("predicted", {}):
                ax.plot(
                    t, p["predicted"][name] / scale, color=BLUE, lw=1.4, ls="--", label="exact 1D"
                )
            c = p.get(f"{name}_corr_1d")
            if c is not None:
                ax.text(
                    0.98,
                    0.97,
                    f"r = {c:.3f} (gate {SCHETTINO_MIN_CORR_1D:.2f})" + hand_note(p, name),
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=9,
                    color=INK,
                )
            ax.set_xlim(*t_lim)
            ax.set_ylim(-1.15, 1.75)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color("#bdbdbd")
            ax.tick_params(colors=INK2, labelsize=9, length=0)
            if i == 0:
                ax.set_title(COLS[j], fontsize=10, color=INK)
            if j == 0:
                ax.set_ylabel(row_title.replace(" (", "\n("), fontsize=8, color=INK)
    for ax in axes[-1]:
        ax.set_xlabel("two-way time (ns)", fontsize=9, color=INK2)
    axes[0, 1].legend(loc="lower right", fontsize=8, frameon=False, labelcolor=INK)
    fig.suptitle(
        "F6  Fidelity: gprMax matches an exact 1D prediction on Schettino-style layers",
        x=0.01,
        ha="left",
        fontsize=12,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.01,
        0.01,
        "400 MHz A-scan over a 4 cm slab at 30 cm in eps 4.5 sediment (Schettino et al. 2024 "
        "geometry).\nBoth curves scaled by the gprMax peak; r is the correlation with the 1D "
        "prediction inside the shaded gate window.",
        fontsize=8,
        color=INK2,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def main() -> None:
    from src.data.check_gprmax_fidelity import schettino_scenes

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work-dir", type=Path, default=PROCESSED_DATA_DIR / "synthetic" / "fidelity")
    ap.add_argument(
        "--out", type=Path, default=RESULTS_DIR / "figures" / "paper" / "f6_fidelity.png"
    )
    a = ap.parse_args()
    draw(schettino_scenes(a.work_dir, full_width=False), a.out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
