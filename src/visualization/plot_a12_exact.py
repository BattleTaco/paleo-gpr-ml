"""A12 figure: gprMax against the exact series solution for a cylinder (paper A, Figure A5).

python -m src.visualization.plot_a12_exact   # needs `exact_cylinder_check report` first
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.config import RESULTS_DIR
from src.data import exact_cylinder_check as ec

OUT = RESULTS_DIR / "figures" / "paper" / "s_a12_exact_cylinder.png"


def render(out: Path = OUT, dpi: int = 130) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(2, 3, figsize=(12, 5.4), sharex=True)
    for r, host in enumerate(ec.HOSTS):
        d = np.load(ec.WORK / f"traces_dx1mm_{host}.npz")
        t = np.arange(d["exact_void"].size) * float(d["dt"]) * 1e9
        for c, tg in enumerate(ec.TARGETS):
            ax = axs[r, c]
            ax.plot(t, d[f"exact_{tg}"], color="#999999", lw=3, label="exact series")
            ax.plot(t, d[f"gprmax_{tg}"], color="#191919", lw=1, label="gprMax, 1 mm")
            ax.set_title(f"{host}, {tg}", fontsize=10, loc="left")
            ax.set_yticks([])
            ax.set_xlim(0, 8)
            for s in ("top", "right", "left"):
                ax.spines[s].set_visible(False)
    axs[0, 0].legend(frameon=False, fontsize=9)
    for a in axs[1]:
        a.set_xlabel("time (ns)")
    fig.suptitle(
        "A12: gprMax against the exact solution for a cylinder (scattered field at the receiver)",
        x=0.02,
        ha="left",
        fontsize=12,
    )
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


if __name__ == "__main__":
    render()
    print(f"wrote {OUT}")
