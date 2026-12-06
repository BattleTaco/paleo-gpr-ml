"""One cell, three targets: where the label box is and where the void-trained detector puts its box.

Shows the lens effect behind the box-confounded H1 verdicts (note 15): on a dense target the
strongest echo is the focused base echo, and the void-trained detector boxes that instead of the
top. Uses the signed images the detectors saw and the seed-0 out-of-fold predictions.

    python -m src.visualization.plot_lens_example [--cell limestone_d013_r050_x23_f0800]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.config import PROCESSED_DATA_DIR, RESULTS_DIR

TARGETS = (
    ("void", "void (r = +0.49)"),
    ("rp020", "r = +0.20"),
    ("rm020", "r = -0.20"),
    ("rm030", "r = -0.30"),
)


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from PIL import Image

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cell", default="limestone_d013_r050_x23_f0800")
    p.add_argument("--cond", default="void")
    p.add_argument(
        "--images", type=Path, default=PROCESSED_DATA_DIR / "synthetic" / "a1_full_images"
    )
    p.add_argument("--out", type=Path, default=RESULTS_DIR / "figures" / "lens_example.png")
    a = p.parse_args()
    recs = {}
    for f in sorted((RESULTS_DIR / "transfer_cv" / a.cond).glob("fold*/seed0/predictions.jsonl")):
        for line in f.open():
            r = json.loads(line)
            if r["cell"] == a.cell:
                recs[r["target_type"]] = r
    fig, axes = plt.subplots(1, len(TARGETS), figsize=(3.2 * len(TARGETS), 3.6))
    for ax, (tt, title) in zip(axes, TARGETS):
        img = np.asarray(Image.open(a.images / tt / "images" / f"{a.cell}__{tt}.png"))
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        rec = recs[tt]
        g = np.asarray(rec["gt"], float).reshape(-1, 4)[0]
        ax.add_patch(
            Rectangle(
                g[:2],
                g[2] - g[0],
                g[3] - g[1],
                fill=False,
                ec="tab:green",
                lw=1.6,
                label="label box",
            )
        )
        if rec["scores"]:
            k = int(np.argmax(rec["scores"]))
            b = np.asarray(rec["boxes"], float).reshape(-1, 4)[k]
            ax.add_patch(
                Rectangle(
                    b[:2],
                    b[2] - b[0],
                    b[3] - b[1],
                    fill=False,
                    ec="tab:red",
                    lw=1.6,
                    ls="--",
                    label=f"void-trained top box ({rec['scores'][k]:.2f})",
                )
            )
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(fontsize=6.5, loc="lower center")
    fig.suptitle(f"{a.cell}: the detector boxes the strongest echo", fontsize=10)
    fig.tight_layout()
    fig.savefig(a.out, dpi=130)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
