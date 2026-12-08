"""Animated showcase for the museum photo study: full photo, then cutout, then outline only.

    python -m src.visualization.museum_views_gif --data-dir data/raw/specimen_photos/gbif_genus

Same specimens as paper B figure 2 (``src.vision.plot_example_panel``): one genus, FMNH and YPM,
4 specimens each drawn at random with seed 2026 under the rule written in that script, so nothing
here is hand-picked. It steps through the views of experiments 10 and 10b and says in one line
what each view keeps. The numbers are the reported ones (notes 25 and 26). Like the figure it is
illustrative only: the evidence is the probe ratios, not these 8 photos.

Output: ``results/figures/showcase/museum_views.gif``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.config import RESULTS_DIR
from src.visualization.showcase import INK, INK2

PAIR_COLORS = {"FMNH": "#1f4e79", "YPM": "#7a3b00"}  # same as paper B figure 2
VIEWS = [
    (
        "F",
        "Full photo",
        "A frozen vision model can tell which museum took the photo.\nTrained on some museums,"
        " it loses about 0.3 balanced accuracy on one it never saw.",
    ),
    (
        "C",
        "Fossil cut out on white",
        "Take the background away and the fossil alone\nstill keeps 83 to 86% of the museum"
        " signal.",
    ),
    (
        "Sil",
        "Outline only",
        "Even the black outline still names the museum.\nMost of it is gross shape, largely how"
        " elongated the specimen is.",
    ),
]
TILE = 360  # px, each specimen tile before it goes into the figure
HOLD_MS, FADE_MS, N_FADE = 2600, 90, 5


def tile(path: Path) -> np.ndarray:
    """The view image fitted into a white square, so every tile has the same frame."""
    from PIL import Image

    img = Image.open(path).convert("RGB")
    img.thumbnail((TILE - 16, TILE - 16))
    sq = Image.new("RGB", (TILE, TILE), "white")
    sq.paste(img, ((TILE - img.width) // 2, (TILE - img.height) // 2))
    return np.asarray(sq)


def frame(tiles: dict, cols: list, genus: str, step: int) -> np.ndarray:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    view, name, line = VIEWS[step]
    fig = plt.figure(figsize=(12, 6.75), dpi=90, facecolor="white")
    fig.text(
        0.03,
        0.93,
        "Frozen vision models name the museum, not just the fossil",
        color=INK,
        fontsize=17,
        fontweight="bold",
    )
    fig.text(
        0.03,
        0.885,
        f"$\\it{{{genus}}}$: 4 specimens from FMNH (top) and 4 from YPM (bottom),"
        " drawn at random  |  CC0 photos via GBIF",
        color=INK2,
        fontsize=10.5,
    )
    dots = "   ".join("●" if k == step else "○" for k in range(len(VIEWS)))
    fig.text(0.03, 0.82, f"{dots}    {name}", color=INK, fontsize=14, fontweight="bold")
    gs = fig.add_gridspec(
        2, 4, left=0.10, right=0.97, top=0.78, bottom=0.17, wspace=0.06, hspace=0.08
    )
    for r, m in enumerate(("FMNH", "YPM")):
        for c, f in enumerate([f for mm, f in cols if mm == m]):
            ax = fig.add_subplot(gs[r, c])
            ax.imshow(tiles[(f, view)])
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(PAIR_COLORS[m])
                s.set_linewidth(2)
            if c == 0:
                ax.set_ylabel(
                    m,
                    color=PAIR_COLORS[m],
                    fontsize=13,
                    fontweight="bold",
                    rotation=0,
                    ha="right",
                    va="center",
                    labelpad=12,
                )
    fig.text(0.03, 0.075, line, color=INK, fontsize=12, linespacing=1.4)
    fig.text(
        0.03,
        0.03,
        "Pre-registered experiments 04 to 13, DINOv2 and SigLIP 2 linear probes."
        " Illustrative photos; the evidence is the probe results in the repo.",
        color=INK2,
        fontsize=9,
    )
    fig.canvas.draw()
    out = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return out


def main() -> None:
    from PIL import Image

    from src.vision.annotate_consensus import read_csv
    from src.vision.cutout_probe import cdir, pool_rows
    from src.vision.plot_example_panel import PAIR, select

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument(
        "--out", type=Path, default=RESULTS_DIR / "figures" / "showcase" / "museum_views.gif"
    )
    a = ap.parse_args()
    data = a.data_dir
    gen, _, inst, groups, files = pool_rows(data)
    ids = {r["file"]: r["id"] for r in read_csv(cdir(data) / "files.csv")}
    fl = {r["file"]: r["flag"] for r in read_csv(data / "_elong" / "screen.csv")}
    g, sel = select(gen, inst, groups, np.array([fl[f] for f in files]))
    cols = [(m, str(files[i])) for m in PAIR for i in sel[m]]
    tiles = {(f, v): tile(cdir(data) / v / f"{ids[f]}.jpg") for _, f in cols for v, _, _ in VIEWS}
    keys = [frame(tiles, cols, g.split("|")[1], k) for k in range(len(VIEWS))]

    frames, durations = [], []
    for k, cur in enumerate(keys):
        frames.append(cur)
        durations.append(HOLD_MS + (900 if k == len(keys) - 1 else 0))
        nxt = keys[(k + 1) % len(keys)]
        for t in np.linspace(0, 1, N_FADE + 2)[1:-1]:  # short crossfade, loops back to the start
            frames.append(((1 - t) * cur + t * nxt).astype(np.uint8))
            durations.append(FADE_MS)
    pal = [Image.fromarray(f).quantize(colors=192, method=Image.Quantize.MEDIANCUT) for f in frames]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pal[0].save(
        a.out, save_all=True, append_images=pal[1:], duration=durations, loop=0, optimize=True
    )
    print(g, f"wrote {a.out} ({a.out.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
