"""A13 movie: a radar pulse meets a real fossil vertebra, void and dense, side by side.

3D gprMax runs (the dipole from A7, limestone, `along`), shown as the x-z slice through the antenna.
Each panel is the scattered field (target run minus empty ground) on one shared colour scale, with
the bone's outline in that slice and the received trace underneath. Reported only.

    python -m src.visualization.bone_wavefield_movie   # needs `real_bone_check bscan` first
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.config import RESULTS_DIR
from src.data import real_bone_check as rb

INK, INK2 = "#191919", "#666666"
MOVIE = rb.WORK / "movie"
DT_SNAP_NS = 0.05


def load(name: str) -> tuple[np.ndarray, np.ndarray, float]:
    import h5py

    from src.data.antenna_check import read_trace

    snaps = sorted((MOVIE / name / f"{name}_snaps").glob("s*.vtkhdf"))
    ey = np.stack([h5py.File(p, "r")["VTKHDF/CellData/Ey"][:, 0, :] for p in snaps])
    tr, dt = read_trace(MOVIE / name / f"{name}.h5")
    return ey, tr, dt


def render(out: Path, ms_per_frame: int = 110, every: int = 2) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    p = rb.place("along")
    x_len, _, z_len = p.domain
    j = int(round(p.y_mid / rb.DL))
    outline = p.mask[:, j, :].T.astype(float)  # [z, x]
    null_ey, null_tr, dt = load("null")
    data = {}
    for name in ("void", "rm030"):
        ey, tr, _ = load(name)
        data[name] = (ey - null_ey, tr - null_tr)
    rows = slice(0, int((rb.GROUND - 0.03) / rb.DL))
    vmax = np.percentile(
        np.abs(np.concatenate([d[0][:, rows].ravel() for d in data.values()])), 99.7
    )
    tmax = max(np.abs(d[1]).max() for d in data.values())
    t_tr = np.arange(len(null_tr)) * dt * 1e9
    extent = (0, x_len, 0, z_len)
    titles = {
        "void": "void-shaped vertebra (eps 1)",
        "rm030": f"dense vertebra (eps {rb.eps_target(8.4, 'rm030'):.0f}, r = -0.30)",
    }
    frames = []
    for k in range(every - 1, null_ey.shape[0], every):
        t_ns = (k + 1) * DT_SNAP_NS
        fig = plt.figure(figsize=(11, 6.6), dpi=80, facecolor="white")
        fig.text(
            0.03,
            0.945,
            "A radar pulse meets a real fossil vertebra",
            color=INK,
            fontsize=15,
            fontweight="bold",
        )
        fig.text(
            0.03,
            0.905,
            "gprMax 3D, mosasaur vertebra USNM V18254 (Smithsonian, CC0), "
            "limestone, 1.5 GHz dipole; slice through the antenna, scattered field",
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
        for c, name in enumerate(("void", "rm030")):
            ey, tr = data[name]
            ax = fig.add_subplot(gs[0, c])
            ax.imshow(
                ey[k],
                origin="lower",
                extent=extent,
                cmap="RdBu_r",
                vmin=-vmax,
                vmax=vmax,
                interpolation="bilinear",
            )
            ax.contour(
                np.linspace(0, x_len, outline.shape[1]),
                np.linspace(0, z_len, outline.shape[0]),
                outline,
                [0.5],
                colors=INK,
                linewidths=1.0,
                linestyles="dashed",
            )
            ax.axhline(rb.GROUND, color=INK2, lw=1)
            ax.plot(
                [p.x_mid - 0.0295, p.x_mid + 0.0295], [rb.GROUND + 0.006] * 2, "v", color=INK, ms=6
            )
            ax.set_xlim(p.x_mid - 0.12, p.x_mid + 0.12)
            ax.set_ylim(0.06, z_len - 0.03)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(titles[name], color=INK, fontsize=11, loc="left")
            ax.text(
                0.02,
                0.04,
                f"t = {t_ns:4.2f} ns",
                transform=ax.transAxes,
                color=INK,
                fontsize=10,
                bbox={"fc": "white", "ec": "none", "alpha": 0.8, "pad": 2},
            )
            bx = fig.add_subplot(gs[1, c])
            upto = t_tr <= t_ns
            bx.plot(t_tr[upto], tr[upto] / tmax, color=INK, lw=1.4)
            bx.axvline(t_ns, color="#bdbdbd", lw=1)
            bx.set_xlim(0, 9)
            bx.set_ylim(-1.05, 1.1)
            bx.set_yticks([])
            for s in ("top", "right", "left"):
                bx.spines[s].set_visible(False)
            bx.tick_params(colors=INK2, labelsize=9)
            bx.set_xlabel("time at the receiver (ns)", color=INK2, fontsize=9)
            bx.set_title(
                "received echo (same scale both sides)", color=INK2, fontsize=9, loc="left"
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
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--out", type=Path, default=RESULTS_DIR / "figures" / "showcase" / "wavefield_vertebra.gif"
    )
    a = ap.parse_args()
    render(a.out)
    print(f"wrote {a.out} ({a.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
