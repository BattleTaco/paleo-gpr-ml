"""Experiment 07: museum within genus vs within class, and the genus-level shortcut gap.

    python -m src.vision.genus_probe --data-dir data/raw/specimen_photos/gbif_genus

Definitions are experiment 07 sections 1 and 2:
- eligible cell: (genus, museum) with at least 20 specimen groups; eligible genus: at least 2
  eligible cells. The analysis set is every probe photo in an eligible cell.
- P1_genus: museum predicted within each eligible genus (its eligible museums), logistic
  regression, 5-fold StratifiedGroupKFold over specimen groups, fold seeds 0 to 4; mean over
  genera of (balanced accuracy - 1/k).
- P1_class: the same on the same photos, grouped by class instead of genus; a museum counts in a
  class if it has at least 20 specimen groups there.
- M2: P1_class - P1_genus, with one draw of group weights (strata genus and museum) for both.
- G_genus: experiment 04's A_in - A_out with genus as the label, museum strata. A_in is 5-fold
  CV on the analysis set; A_out trains on every analysis photo outside the held-out museum and
  scores museums with at least 50 analysis photos across at least 3 eligible genera.

Writes results/experiment_07/<backbone>.json and M4.json. --explore-normalised (exploratory,
added after the result) writes explore_normalised.json.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from src.vision.shortcut_probe import (
    BACKBONES,
    BOOT_SEED,
    CHUNK,
    FOLD_SEEDS,
    N_BOOT,
    a_out_from,
    balanced_acc,
    ci,
    group_weights,
    lomo_predict,
    oof_predict,
    verdict,
)

MIN_CELL_GROUPS, MIN_GENERA = 20, 20
MIN_HELDOUT_PHOTOS, MIN_HELDOUT_GENERA = 50, 3
M1_SUPPORT, M1_REFUTE = 0.20, 0.10
M2_SUPPORT, M2_REFUTE = 0.10, 0.03
M3_SUPPORT, M3_REFUTE = 0.05, 0.02


def eligible(gen: np.ndarray, inst: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Mask of photos in eligible cells of eligible genera."""
    n_groups = {k: len(set(groups[(gen == k[0]) & (inst == k[1])]))
                for k in set(zip(gen, inst))}
    cells = {k for k, n in n_groups.items() if n >= MIN_CELL_GROUPS}
    per_gen = Counter(g for g, _ in cells)
    ok = {k for k in cells if per_gen[k[0]] >= 2}
    return np.array([(g, m) in ok for g, m in zip(gen, inst)])


def museum_cells(grp: np.ndarray, inst: np.ndarray, groups: np.ndarray) -> list[tuple]:
    """(name, rows, k) for each group label with at least 2 museums of 20+ specimen groups."""
    out = []
    for g in np.unique(grp):
        ms = sorted(m for m in np.unique(inst[grp == g])
                    if len(set(groups[(grp == g) & (inst == m)])) >= MIN_CELL_GROUPS)
        if len(ms) >= 2:
            out.append((g, np.flatnonzero((grp == g) & np.isin(inst, ms)), len(ms)))
    return out


def museum_preds(x, inst, groups, cells) -> list[list[np.ndarray]]:
    """Per fold seed, per cell: out-of-fold museum predictions (logistic regression)."""
    return [[oof_predict(x[rows], inst[rows], groups[rows], s, "logreg") for _, rows, _ in cells]
            for s in FOLD_SEEDS]


def p1_stat(w: np.ndarray, inst: np.ndarray, cells: list, preds: list) -> np.ndarray:
    """Mean over cells of (museum balanced accuracy - 1/k), averaged over fold seeds. w has
    one column per photo of the analysis set (B x n, or n)."""
    ex = []
    for j, (_, rows, k) in enumerate(cells):
        yc = inst[rows]
        ex.append(np.mean([balanced_acc(w[..., rows], yc, p[j] == yc) for p in preds], 0) - 1 / k)
    return np.mean(ex, axis=0)


def m2_verdict(diff: float, lo: float) -> str:
    if diff >= M2_SUPPORT and lo > 0:
        return "supported"
    if diff < M2_REFUTE or lo <= 0:
        return "refuted"
    return "inconclusive"


def m4_verdict(r1: dict, r2: dict) -> str:
    """Section 9 reading: same M1 verdict and same M3 verdict on both backbones."""
    same = (r1["M1"]["verdict"] == r2["M1"]["verdict"]
            and r1["M3"]["verdict"] == r2["M3"]["verdict"])
    return "supported" if same else "refuted"


def analyse(x, cls, gen, inst, groups, n_boot: int = N_BOOT, chunk: int = CHUNK) -> dict:
    """Everything after loading. Arrays cover the analysis set only."""
    res: dict = {"n_photos": int(len(gen)), "n_groups": int(len(set(groups))),
                 "n_genera": int(len(set(gen)))}
    g_cells = museum_cells(gen, inst, groups)
    c_cells = museum_cells(cls, inst, groups)
    g_preds = museum_preds(x, inst, groups, g_cells)
    c_preds = museum_preds(x, inst, groups, c_cells)
    ones = np.ones(len(gen))

    # M3: A_in is 5-fold CV on the whole analysis set; A_out trains on every analysis photo
    # outside the held-out museum (LACM included) and scores only the held-out museums' photos
    museums = sorted(m for m in set(inst) if (inst == m).sum() >= MIN_HELDOUT_PHOTOS
                     and len(set(gen[inst == m])) >= MIN_HELDOUT_GENERA)
    ins = [oof_predict(x, gen, groups, s, "logreg") for s in FOLD_SEEDS]
    out, scored = lomo_predict(x, gen, inst, museums, "logreg")
    c_in = [p == gen for p in ins]
    c_out = out == gen

    # section 5 strata: genus and museum for P1_genus and the paired M2 difference; class and
    # museum for P1_class's own CI; museum for A_in and A_out. Separate generators, same seed.
    rng, rng_c, rng_m = (np.random.default_rng(BOOT_SEED) for _ in range(3))
    strata = np.char.add(np.char.add(gen.astype(str), "|"), inst.astype(str))
    strata_c = np.char.add(np.char.add(cls.astype(str), "|"), inst.astype(str))
    b_g, b_c, b_c_own, b_in, b_out = [], [], [], [], []
    for start in range(0, n_boot, chunk):
        b = min(chunk, n_boot - start)
        w = group_weights(rng, b, strata, groups)
        b_g.append(p1_stat(w, inst, g_cells, g_preds))
        b_c.append(p1_stat(w, inst, c_cells, c_preds))
        b_c_own.append(p1_stat(group_weights(rng_c, b, strata_c, groups), inst, c_cells, c_preds))
        wm = group_weights(rng_m, b, inst, groups)
        b_in.append(np.mean([balanced_acc(wm, gen, c) for c in c_in], axis=0))
        b_out.append(a_out_from(wm, gen, inst, c_out, scored, museums)[0])
    b_g, b_c, b_c_own = np.concatenate(b_g), np.concatenate(b_c), np.concatenate(b_c_own)
    b_in, b_out = np.concatenate(b_in), np.concatenate(b_out)

    p1g, p1c = float(p1_stat(ones, inst, g_cells, g_preds)), float(
        p1_stat(ones, inst, c_cells, c_preds))
    a_in = float(np.mean([balanced_acc(ones, gen, c) for c in c_in]))
    a_out, per = a_out_from(ones, gen, inst, c_out, scored, museums)
    res["museums_held_out"] = museums
    res["M1"] = {"P1_genus": p1g, "ci": ci(b_g), "n_genera": len(g_cells),
                 "verdict": verdict(p1g, ci(b_g)[0], M1_SUPPORT, M1_REFUTE)}
    res["M2"] = {"P1_class": p1c, "P1_class_ci": ci(b_c_own), "n_classes": len(c_cells),
                 "diff": p1c - p1g, "ci": ci(b_c - b_g),
                 "verdict": m2_verdict(p1c - p1g, ci(b_c - b_g)[0])}
    g = a_in - float(a_out)
    res["M3"] = {"A_in": a_in, "A_in_ci": ci(b_in), "A_out": float(a_out), "A_out_ci": ci(b_out),
                 "G_genus": g, "ci": ci(b_in - b_out),
                 "verdict": verdict(g, ci(b_in - b_out)[0], M3_SUPPORT, M3_REFUTE),
                 "A_out_per_museum": {m: float(v) for m, v in per.items()},
                 "chance_in": 1 / len(set(gen)), "scored_photos_out": int(scored.sum()),
                 "held_out_photos": int(np.isin(inst, museums).sum())}
    # exploratory, labelled: per genus and per class museum excess (fold-seed mean)
    res["exploratory"] = {
        "P1_genus_per_genus": {n: float(p1_stat(ones, inst, [c], [[p[j]] for p in g_preds]))
                               for j, c in enumerate(g_cells) for n in [c[0]]},
        "P1_class_per_class": {n: float(p1_stat(ones, inst, [c], [[p[j]] for p in c_preds]))
                               for j, c in enumerate(c_cells) for n in [c[0]]},
        "knn_G_genus": _g(x, gen, inst, groups, museums, "knn"),
        # same photos, same held-out museums, class as the label: is the genus gap bigger?
        "G_class_same_photos": _g(x, cls, inst, groups, museums, "logreg")}
    return res


def _g(x, y, inst, groups, museums, kind) -> float:
    """A_in - A_out for label y with probe kind, same rules as M3 (exploratory)."""
    ins = [oof_predict(x, y, groups, s, kind) for s in FOLD_SEEDS]
    out, scored = lomo_predict(x, y, inst, museums, kind)
    ones = np.ones(len(y))
    a_in = float(np.mean([balanced_acc(ones, y, p == y) for p in ins]))
    return a_in - float(a_out_from(ones, y, inst, out == y, scored, museums)[0])


def load(data: Path, backbone: str):
    z = np.load(data / "_emb" / f"{backbone}_full_probe.npz", allow_pickle=False)
    with open(data / "manifest.csv", encoding="utf-8", newline="") as f:
        genus = {r["file"]: f"{r['label']}|{r['cell_genus']}" for r in csv.DictReader(f)}
    gen = np.array([genus[f] for f in z["files"]])
    keep = eligible(gen, z["institutions"], z["groups"])
    return (z["x"][keep], z["labels"][keep], gen[keep], z["institutions"][keep],
            z["groups"][keep])


def explore_normalised(data: Path, out_dir: Path) -> None:
    """Exploratory, added after the M2 result (section 9): excess over 1/k has a ceiling of
    1 - 1/k, and genus cells mostly hold 2 museums while class cells hold up to 5. Rescale each
    cell's excess by its ceiling (and report plain balanced accuracy) before averaging. Reads the
    per-cell numbers the main run saved; no refitting."""
    res = {}
    for b in BACKBONES:
        _, cls, gen, inst, groups = load(data, b)
        e = json.loads((out_dir / f"{b}.json").read_text(encoding="utf-8"))["exploratory"]
        r = {}
        for name, lab, key in (("genus", gen, "P1_genus_per_genus"),
                               ("class", cls, "P1_class_per_class")):
            k = {str(n): kk for n, _, kk in museum_cells(lab, inst, groups)}
            v = e[key]
            r[name] = {"k_counts": dict(Counter(k.values())),
                       "normalised": float(np.mean([x / (1 - 1 / k[n]) for n, x in v.items()])),
                       "balanced_acc": float(np.mean([x + 1 / k[n] for n, x in v.items()]))}
        res[b] = r
        print(f"{b}: normalised genus {r['genus']['normalised']:.3f} class "
              f"{r['class']['normalised']:.3f} | balanced acc genus "
              f"{r['genus']['balanced_acc']:.3f} class {r['class']['balanced_acc']:.3f}")
    (out_dir / "explore_normalised.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", default="results/experiment_07")
    ap.add_argument("--explore-normalised", action="store_true",
                    help="exploratory ceiling check on the saved per-cell results")
    a = ap.parse_args()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.explore_normalised:
        explore_normalised(Path(a.data_dir), out_dir)
        return
    res = {}
    for b in BACKBONES:
        x, cls, gen, inst, groups = load(Path(a.data_dir), b)
        n_gen = len(set(gen))
        if n_gen < MIN_GENERA:
            print(f"{b}: only {n_gen} eligible genera (< {MIN_GENERA}): underpowered, "
                  "M1 to M4 not decided")
            return
        r = analyse(x, cls, gen, inst, groups)
        r["backbone"] = b
        (out_dir / f"{b}.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
        f = lambda v, c: f"{v:.3f} [{c[0]:.3f}, {c[1]:.3f}]"  # noqa: E731
        print(f"== {b}: {r['n_photos']} photos, {r['n_groups']} groups, {r['n_genera']} genera, "
              f"held out {r['museums_held_out']}")
        print(f"  M1 P1_genus {f(r['M1']['P1_genus'], r['M1']['ci'])} -> {r['M1']['verdict']}")
        print(f"  M2 P1_class {f(r['M2']['P1_class'], r['M2']['P1_class_ci'])}, diff "
              f"{f(r['M2']['diff'], r['M2']['ci'])} -> {r['M2']['verdict']}")
        m3 = r["M3"]
        print(f"  M3 A_in {f(m3['A_in'], m3['A_in_ci'])}  A_out {f(m3['A_out'], m3['A_out_ci'])}"
              f"  G_genus {f(m3['G_genus'], m3['ci'])} -> {m3['verdict']}  (kNN G "
              f"{r['exploratory']['knn_G_genus']:.3f})", flush=True)
        res[b] = r
    m4 = m4_verdict(*res.values())
    print(f"M4 -> {m4}")
    (out_dir / "M4.json").write_text(json.dumps({"verdict": m4}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
