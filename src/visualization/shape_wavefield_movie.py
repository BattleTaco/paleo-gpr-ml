"""Wavefield movie for A11: the same dense target in four shapes, side by side.

The A11 models (limestone, r = -0.30, 800 MHz, top 8 cm down, 10 cm thick through the top) rerun
with field snapshots. Panels were fixed before the A11 numbers were read: the A1 circle, the flat
4:1 ellipse, blob 1 and the slab. Each panel is the scattered field (target run minus the empty
ground), all on one colour scale, with the received trace building up underneath.

    python -m src.visualization.shape_wavefield_movie            # run gprMax and render
    python -m src.visualization.shape_wavefield_movie --no-run   # render from snapshots
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from src.config import PROCESSED_DATA_DIR, RESULTS_DIR
from src.data import lens_shape_check as ls

WORK = PROCESSED_DATA_DIR / "synthetic" / "a11_wavefield"
INK, INK2 = "#191919", "#666666"
HOST, TARGET = "limestone", "rm030"
PANELS = {
    "circle_cyl": "circle (the A1 target)",
    "ell4": "flat ellipse, 4:1",
    "blob1": "irregular blob",
    "slab": "flat slab (nothing to focus)",
}
T_END_NS, DT_SNAP_NS, SNAP_DX = 9.0, 0.05, 0.002
X_LO, X_HI, Y_LO = 0.30, 0.90, 0.06


def model_text(shape: str | None) -> str:
    target = None if shape is None else TARGET
    placed = None if shape is None else ls.place(shape)
    text = ls.model_in(f"wf_{shape or 'null'}", ls.HOSTS[HOST], target, placed)
    text = text.replace(
        f"#time_window: {ls.WINDOW_NS * 1e-9:.3e}", f"#time_window: {T_END_NS * 1e-9:.3e}"
    )
    top = ls.GROUND + ls.AIR
    for k, t in enumerate(np.arange(DT_SNAP_NS, T_END_NS + 1e-9, DT_SNAP_NS)):
        text += (
            f"#snapshot: {X_LO:.3f} {Y_LO:.3f} 0 {X_HI:.3f} {top:.3f} {ls.DX:.3f} "
            f"{SNAP_DX:.3f} {SNAP_DX:.3f} {ls.DX:.3f} {t * 1e-9:.4e} s{k:03d}\n"
        )
    return text


def run(threads: int = 4) -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    for shape in (None, *PANELS):
        name = shape or "null"
        (WORK / f"{name}.in").write_text(model_text(shape))
        with (WORK / f"{name}.log").open("w") as log:
            subprocess.run(
                [sys.executable, "-m", "gprMax", f"{name}.in", "--hide-progress-bars"],
                cwd=WORK,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )


def load(name: str) -> tuple[np.ndarray, np.ndarray, float]:
    import h5py

    snaps = sorted((WORK / f"{name}_snaps").glob("s*.vtkhdf"))
    ez = np.stack([h5py.File(p, "r")["VTKHDF/CellData/Ez"][0] for p in snaps])
    with h5py.File(WORK / f"{name}.h5", "r") as f:
        trace = f["rxs/rx1/Ez"][:]
        dt = float(f.attrs["dt"])
    return ez, trace, dt


def render(out: Path, ms_per_frame: int = 110, every: int = 2) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    from src.data.forward_model_1d import C_M_PER_NS

    null_ez, null_tr, dt = load("null")
    data = {}
    for s in PANELS:
        ez, tr, _ = load(s)
        data[s] = (ez - null_ez, tr - null_tr)
    rows = slice(0, int((ls.GROUND - 0.03 - Y_LO) / SNAP_DX))
    vmax = np.percentile(
        np.abs(np.concatenate([d[0][:, rows].ravel() for d in data.values()])), 99.7
    )
    tmax = max(np.abs(d[1]).max() for d in data.values())
    t_tr = np.arange(len(null_tr)) * dt * 1e9
    eh, et = ls.HOSTS[HOST], ls.eps_target(ls.HOSTS[HOST], TARGET)
    t0 = np.sqrt(2.0) / ls.FREQ_MHZ * 1e3
    t_top = 2 * np.hypot(ls.TOP_DEPTH, ls.SEP / 2) * np.sqrt(eh) / C_M_PER_NS + t0
    t_base = t_top + 2 * ls.H * np.sqrt(et) / C_M_PER_NS
    extent = (X_LO, X_HI, Y_LO, ls.GROUND + ls.AIR)
    frames = []
    for k in range(every - 1, null_ez.shape[0], every):
        t_ns = (k + 1) * DT_SNAP_NS
        fig = plt.figure(figsize=(13, 7.4), dpi=72, facecolor="white")
        fig.text(
            0.02,
            0.95,
            "Does the base echo need a round target?",
            color=INK,
            fontsize=15,
            fontweight="bold",
        )
        fig.text(
            0.02,
            0.915,
            f"gprMax, scattered field, limestone host, eps {et:.0f} target "
            "(r = -0.30), 800 MHz. Every target: top 8 cm down, 10 cm thick. "
            "One colour scale.",
            color=INK2,
            fontsize=10,
        )
        gs = fig.add_gridspec(
            2,
            4,
            left=0.02,
            right=0.99,
            top=0.87,
            bottom=0.08,
            hspace=0.3,
            wspace=0.06,
            height_ratios=[2.2, 1],
        )
        for j, (s, title) in enumerate(PANELS.items()):
            ez, tr = data[s]
            ax = fig.add_subplot(gs[0, j])
            ax.imshow(
                ez[k],
                origin="lower",
                extent=extent,
                cmap="RdBu_r",
                vmin=-vmax,
                vmax=vmax,
                interpolation="bilinear",
            )
            p = ls.place(s).poly
            ax.plot(
                np.r_[p[:, 0], p[0, 0]], np.r_[p[:, 1], p[0, 1]], color=INK, lw=1, ls=(0, (3, 2))
            )
            ax.axhline(ls.GROUND, color=INK2, lw=1)
            ax.plot(
                [ls.X_MID - ls.SEP / 2, ls.X_MID + ls.SEP / 2],
                [ls.GROUND + 0.008] * 2,
                "v",
                color=INK,
                ms=5,
            )
            ax.set_xlim(ls.X_MID - 0.17, ls.X_MID + 0.17)
            ax.set_ylim(0.08, ls.GROUND + ls.AIR)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(title, color=INK, fontsize=11, loc="left")
            if j == 0:
                ax.text(
                    0.03,
                    0.04,
                    f"t = {t_ns:4.2f} ns",
                    transform=ax.transAxes,
                    color=INK,
                    fontsize=10,
                    bbox={"fc": "white", "ec": "none", "alpha": 0.8, "pad": 2},
                )
            bx = fig.add_subplot(gs[1, j])
            upto = t_tr <= t_ns
            bx.plot(t_tr[upto], tr[upto] / tmax, color=INK, lw=1.3)
            bx.axvline(t_ns, color="#bdbdbd", lw=1)
            for t_mark, label in ((t_top, "top"), (t_base, "base")):
                bx.axvline(t_mark, color="#bdbdbd", lw=0.8, ls=":")
                bx.text(t_mark, 1.15, label, ha="center", fontsize=8, color=INK2)
            bx.set_xlim(0, T_END_NS)
            bx.set_ylim(-1.05, 1.35)
            bx.set_yticks([])
            for sp in ("top", "right", "left"):
                bx.spines[sp].set_visible(False)
            bx.tick_params(colors=INK2, labelsize=8)
            bx.set_xlabel("time at the receiver (ns)", color=INK2, fontsize=8)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
        plt.close(fig)
    pal = [f.quantize(colors=64, method=Image.Quantize.MEDIANCUT) for f in frames]
    durations = [ms_per_frame] * len(pal)
    durations[-1] = 2500
    out.parent.mkdir(parents=True, exist_ok=True)
    pal[0].save(
        out, save_all=True, append_images=pal[1:], duration=durations, loop=0, optimize=True
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--no-run", action="store_true")
    p.add_argument(
        "--out", type=Path, default=RESULTS_DIR / "figures" / "showcase" / "wavefield_shapes.gif"
    )
    a = p.parse_args()
    if not a.no_run:
        run()
    render(a.out)
    print(f"wrote {a.out} ({a.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
