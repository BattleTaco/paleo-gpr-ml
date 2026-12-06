"""Wavefield movie: a radar pulse meets a void and a dense (bone-like) cylinder, side by side.

Explains the lens result in note 15 with the simulation itself. Three single-trace gprMax runs on
one A1 geometry (limestone host, target 5 cm radius at 13 cm, 800 MHz, source over the apex): the
empty ground (null), a void (eps 1) and a dense target (eps 29, r = -0.30). Each panel shows the
scattered field, target run minus null run, so the direct wave cancels and only what the target
does remains. Both panels share one colour scale, so the dense target's brighter base echo is shown
at its true strength. Under each panel the receiver trace (scattered) builds up with a time cursor.

    python -m src.visualization.wavefield_movie            # run gprMax (seconds) and render
    python -m src.visualization.wavefield_movie --no-run   # render from existing snapshots
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from src.config import PROCESSED_DATA_DIR, RESULTS_DIR

WORK = PROCESSED_DATA_DIR / "synthetic" / "wavefield"
INK, INK2 = "#191919", "#666666"
DX = 0.002
SURFACE_Y, TARGET_X, TARGET_Y, RADIUS = 0.300, 0.230, 0.170, 0.050
SRC_X, RX_X = 0.210, 0.250  # antenna midpoint over the target apex, 4 cm separation
T_END_NS, DT_SNAP_NS = 8.0, 0.05
CASES = {  # name: (eps of the target or None for no target, panel title)
    "null": (None, ""),
    "void": (1.0, "void (eps 1): r = +0.49"),
    "dense": (28.97, "dense, bone-like (eps 29): r = -0.30"),
}


def model_text(name: str, eps: float | None) -> str:
    lines = [
        f"#title: wavefield_{name}",
        "#domain: 0.500 0.340 0.002",
        "#dx_dy_dz: 0.002 0.002 0.002",
        f"#time_window: {T_END_NS * 1e-9:.3e}",
        "#material: 8.4 0.005 1 0 host",
        "#waveform: ricker 1 8e+08 my_ricker",
        f"#hertzian_dipole: z {SRC_X:.3f} {SURFACE_Y:.3f} 0 my_ricker",
        f"#rx: {RX_X:.3f} {SURFACE_Y:.3f} 0",
        f"#box: 0 0 0 0.500 {SURFACE_Y:.3f} 0.002 host",
    ]
    if eps is not None:
        lines.insert(5, f"#material: {eps} 0 1 0 target")
        lines.append(
            f"#cylinder: {TARGET_X:.3f} {TARGET_Y:.3f} 0 {TARGET_X:.3f} {TARGET_Y:.3f} 0.002 "
            f"{RADIUS:.3f} target"
        )
    for k, t in enumerate(np.arange(DT_SNAP_NS, T_END_NS + 1e-9, DT_SNAP_NS)):
        lines.append(
            f"#snapshot: 0 0 0 0.500 0.340 0.002 0.002 0.002 0.002 {t * 1e-9:.4e} s{k:03d}"
        )
    return "\n".join(lines) + "\n"


def run(threads: int = 4) -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    for name, (eps, _) in CASES.items():
        (WORK / f"{name}.in").write_text(model_text(name, eps))
        with (WORK / f"{name}.log").open("w") as log:
            subprocess.run(
                [sys.executable, "-m", "gprMax", f"{name}.in", "--hide-progress-bars"],
                cwd=WORK,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )


def echo_times_ns(eps_target: float, host_eps: float = 8.4, freq_mhz: float = 800.0):
    """(top, base) echo times at the receiver from the A6 model (top at host velocity, base
    through the target), including gprMax's Ricker delay sqrt(2)/f."""
    from src.data.forward_model_1d import C_M_PER_NS

    depth_top = SURFACE_Y - TARGET_Y - RADIUS
    half_sep = (RX_X - SRC_X) / 2
    t0 = np.sqrt(2.0) / freq_mhz * 1e3
    t_top = 2 * np.hypot(depth_top, half_sep) * np.sqrt(host_eps) / C_M_PER_NS + t0
    return t_top, t_top + 4 * RADIUS * np.sqrt(eps_target) / C_M_PER_NS


def load(name: str) -> tuple[np.ndarray, np.ndarray, float]:
    """(snapshots Ez [n_t, ny, nx], receiver Ez trace, receiver dt in s)."""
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
    from matplotlib.patches import Circle
    from PIL import Image

    null_ez, null_tr, dt = load("null")
    data = {}
    for name in ("void", "dense"):
        ez, tr, _ = load(name)
        data[name] = (ez - null_ez, tr - null_tr)
    # One colour scale for both panels and all frames; ignore the source neighbourhood.
    rows = slice(0, int((SURFACE_Y - 0.03) / DX))
    vmax = np.percentile(
        np.abs(np.concatenate([d[0][:, rows].ravel() for d in data.values()])), 99.7
    )
    tmax = max(np.abs(d[1]).max() for d in data.values())
    t_tr = np.arange(len(null_tr)) * dt * 1e9
    n_frames = null_ez.shape[0]
    extent = (0, 0.5, 0, 0.34)
    frames = []
    for k in range(every - 1, n_frames, every):
        t_ns = (k + 1) * DT_SNAP_NS
        fig = plt.figure(figsize=(11, 6.6), dpi=80, facecolor="white")
        fig.text(
            0.03,
            0.945,
            "Why a dense target's strongest echo comes from its base",
            color=INK,
            fontsize=15,
            fontweight="bold",
        )
        fig.text(
            0.03,
            0.905,
            "gprMax, scattered field (target run minus empty-ground run), "
            "limestone host, 800 MHz, one shared colour scale",
            color=INK2,
            fontsize=10,
        )
        gs = fig.add_gridspec(
            2,
            2,
            left=0.05,
            right=0.98,
            top=0.86,
            bottom=0.08,
            hspace=0.32,
            wspace=0.12,
            height_ratios=[2.3, 1],
        )
        for j, name in enumerate(("void", "dense")):
            ez, tr = data[name]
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
            ax.add_patch(
                Circle((TARGET_X, TARGET_Y), RADIUS, fill=False, ec=INK, lw=1.2, ls=(0, (3, 2)))
            )
            ax.axhline(SURFACE_Y, color=INK2, lw=1)
            ax.plot([SRC_X, RX_X], [SURFACE_Y + 0.008] * 2, "v", color=INK, ms=6)
            ax.set_xlim(0.08, 0.38)
            ax.set_ylim(0.06, 0.34)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(CASES[name][1], color=INK, fontsize=11, loc="left")
            ax.text(
                0.02,
                0.04,
                f"t = {t_ns:4.2f} ns",
                transform=ax.transAxes,
                color=INK,
                fontsize=10,
                bbox={"fc": "white", "ec": "none", "alpha": 0.8, "pad": 2},
            )
            bx = fig.add_subplot(gs[1, j])
            upto = t_tr <= t_ns
            bx.plot(t_tr[upto], tr[upto] / tmax, color=INK, lw=1.4)
            bx.axvline(t_ns, color="#bdbdbd", lw=1)
            bx.set_xlim(0, T_END_NS)
            bx.set_ylim(-1.05, 1.45)
            bx.set_yticks([])
            for s in ("top", "right", "left"):
                bx.spines[s].set_visible(False)
            bx.tick_params(colors=INK2, labelsize=9)
            bx.set_xlabel("time at the receiver (ns)", color=INK2, fontsize=9)
            bx.set_title(
                "received echo (same scale both sides)", color=INK2, fontsize=9, loc="left"
            )
            t_top, t_base = echo_times_ns(CASES[name][0])
            marks = [(t_top, "top echo")]
            if name == "dense":
                marks.append((t_base, "base echo (focused)"))
            for t_mark, label in marks:
                if t_ns >= t_mark:
                    bx.annotate(
                        label,
                        (t_mark, 1.0),
                        ha="center",
                        va="bottom",
                        fontsize=9,
                        color=INK,
                        annotation_clip=False,
                    )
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
    p.add_argument("--no-run", action="store_true", help="render from existing snapshots")
    p.add_argument(
        "--out", type=Path, default=RESULTS_DIR / "figures" / "showcase" / "wavefield_lens.gif"
    )
    a = p.parse_args()
    if not a.no_run:
        run()
    render(a.out)
    print(f"wrote {a.out} ({a.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
