"""A13 picture: B-scans over the real vertebra, void and dense, with the empty ground taken out.

3D gprMax, limestone, the GSSI-like 1.5 GHz antenna, 32 traces at 12 mm along the bone's long axis
(`real_bone_check bscan`). Left: the dense bone as recorded, direct wave and all. Middle and right:
void and dense with the empty-ground scan subtracted, on one shared colour scale. The bar above each
panel is where the bone sits under the line. Reported only; nothing here feeds a decision.

    python -m src.visualization.plot_a13_bscan   # results/figures/a13_bscan.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.config import RESULTS_DIR
from src.data import real_bone_check as rb

INK, INK2, BONE = "#191919", "#666666", "#b08a4a"
BSCAN = rb.WORK / "bscan"


def load(name: str) -> tuple[np.ndarray, np.ndarray, float]:
    """Traces [time, position], antenna offsets (m) and dt (s) for one scan."""
    from src.data.antenna_check import read_trace

    d = BSCAN / name
    offs = np.asarray(json.loads((d / "positions.json").read_text())["x_off"])
    traces, dt = [], None
    for i in range(len(offs)):
        tr, dt = read_trace(d / f"t{i:03d}.h5")
        traces.append(tr)
    return np.stack(traces, axis=1), offs, float(dt)


def bone_span() -> tuple[float, float]:
    """Bone extent along the line, relative to its centroid (the x_off = 0 position), in m."""
    p = rb.place("along")
    xs = np.nonzero(p.mask.any(axis=(1, 2)))[0]
    return (xs.min() * rb.DL - p.x_mid, (xs.max() + 1) * rb.DL - p.x_mid)


def render(out: Path, dpi: int = 150) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    null, offs, dt = load("null")
    void, _, _ = load("void")
    dense, _, _ = load("rm030")
    t_ns = np.arange(null.shape[0]) * dt * 1e9
    x_cm = offs * 100
    half = (x_cm[1] - x_cm[0]) / 2
    extent = (x_cm[0] - half, x_cm[-1] + half, t_ns[-1], t_ns[0])
    lo, hi = (v * 100 for v in bone_span())

    panels = (
        ("dense bone, as recorded", dense, np.percentile(np.abs(dense), 99.5)),
        ("void bone, empty ground removed", void - null, None),
        ("dense bone (r = -0.30), empty ground removed", dense - null, None),
    )
    shared = np.percentile(
        np.abs(np.concatenate([(void - null).ravel(), (dense - null).ravel()])), 99.5
    )

    fig, axes = plt.subplots(1, 3, figsize=(12, 5.2), sharey=True)
    for ax, (title, img, vmax) in zip(axes, panels):
        v = vmax if vmax is not None else shared
        ax.imshow(
            img,
            cmap="gray",
            aspect="auto",
            extent=extent,
            vmin=-v,
            vmax=v,
            interpolation="bilinear",
        )
        ax.plot([lo, hi], [t_ns[0] + 0.15] * 2, color=BONE, lw=5, solid_capstyle="butt")
        ax.set_ylim(t_ns[-1], t_ns[0])
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("antenna position along the bone (cm)", color=INK2, fontsize=9)
        ax.tick_params(colors=INK2, labelsize=9)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("two-way time (ns)", color=INK2)
    fig.suptitle(
        "B-scans over the mosasaur vertebra (USNM V18254), limestone, 1.5 GHz GSSI-like antenna",
        x=0.01,
        ha="left",
        fontsize=12,
        color=INK,
    )
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, facecolor="white")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "figures" / "a13_bscan.png")
    a = ap.parse_args()
    render(a.out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
