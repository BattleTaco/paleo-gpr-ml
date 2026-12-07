"""Paper B figure F3: one genus, two museums, full photo / cutout / outline. Illustrative only.

    python -m src.vision.plot_example_panel --data-dir D

The selection rule was written here before any panel was drawn, so the photos aren't hand-picked:

1. Museum pair FMNH and YPM, because experiments 11 and 12 are almost all that pair.
2. Among genera in the experiment 10 pool that hold both, the one whose smaller museum has the
   most photos (ties: alphabetical).
3. Photos the 10c screen marks "ok" (not a rock close-up, the two segmenters agree).
4. One photo per specimen group, then N_PER per museum drawn at random with SEED.

Each column is one specimen; rows are the full photo, the cutout on white and the black outline
(the views of experiments 10 and 10b). The number under each is SAM elongation (e_S, 10c). It
shows what the views look like, it isn't evidence: the evidence is the ratios in T2.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from src.vision.annotate_consensus import read_csv

PAIR = ("FMNH", "YPM")
N_PER = 4
SEED = 2026
ROWS = [("F", "full photo"), ("C", "cutout"), ("Sil", "outline")]
OUT = Path("results/figures/paperb_f3_same_genus.png")


def pick_genus(gen, inst, pair=PAIR) -> str:
    c = Counter(zip(gen, inst))
    cands = []
    for g in sorted(set(gen)):
        n = [c.get((g, m), 0) for m in pair]
        if min(n) > 0:
            cands.append((-min(n), g))
    if not cands:
        raise ValueError("no genus holds both museums")
    return min(cands)[1]


def pick_photos(idx, groups, rng, n) -> list[int]:
    seen, one = set(), []
    for i in idx:
        if groups[i] not in seen:
            seen.add(groups[i])
            one.append(i)
    return sorted(rng.choice(one, size=min(n, len(one)), replace=False).tolist())


def select(gen, inst, groups, flags, pair=PAIR, n=N_PER, seed=SEED):
    g = pick_genus(gen, inst, pair)
    rng = np.random.default_rng(seed)
    out = {}
    for m in pair:
        idx = [i for i in range(len(gen)) if gen[i] == g and inst[i] == m and flags[i] == "ok"]
        out[m] = pick_photos(idx, groups, rng, n)
    return g, out


def main() -> None:
    import matplotlib.pyplot as plt
    from PIL import Image

    from src.vision.cutout_probe import cdir, pool_rows

    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    a = ap.parse_args()
    data = Path(a.data_dir)
    gen, _, inst, groups, files = pool_rows(data)
    ids = {r["file"]: r["id"] for r in read_csv(cdir(data) / "files.csv")}
    fl = {r["file"]: r["flag"] for r in read_csv(data / "_elong" / "screen.csv")}
    el = {r["file"]: r["e_S"] for r in read_csv(data / "_elong" / "elong.csv")}
    flags = np.array([fl[f] for f in files])
    g, sel = select(gen, inst, groups, flags)
    cols = [(m, i) for m in PAIR for i in sel[m]]
    fig, axes = plt.subplots(
        len(ROWS), len(cols), figsize=(1.9 * len(cols), 2.1 * len(ROWS)), dpi=150
    )
    for c, (m, i) in enumerate(cols):
        f = str(files[i])
        for r, (v, name) in enumerate(ROWS):
            ax = axes[r, c]
            img = Image.open(cdir(data) / v / f"{ids[f]}.jpg")
            img.thumbnail((400, 400))
            ax.imshow(img, cmap="gray" if v == "Sil" else None)
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(name, fontsize=10)
            if r == 0:
                ax.set_title(m, fontsize=10, color="#1f4e79" if m == PAIR[0] else "#7a3b00")
            if r == len(ROWS) - 1:
                ax.set_xlabel(f"elongation {float(el[f]):.2f}", fontsize=8)
    fig.suptitle(f"{g.split('|')[1]}: {PAIR[0]} (left) and {PAIR[1]} (right), "
                 f"{N_PER} specimens each, drawn at random (seed {SEED})", fontsize=11)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    print(g, {m: [str(files[i]) for i in sel[m]] for m in PAIR}, "->", OUT)


if __name__ == "__main__":
    main()
