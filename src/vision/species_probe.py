"""Experiment 11: species-matched museum probe. Does the within-genus museum signal survive once
the species is fixed?

    python -m src.vision.species_probe analyse --data-dir D [--explore]

Definitions are experiment 11 sections 1 to 3. Species cell: a species with 2+ museums of 10+
specimen groups each. Parent genus cell: that genus, same museums, same rule, all its photos.
K_sp = mean P1n over species cells / mean P1n over their parent genus cells, bootstrap over
genera.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.vision.annotate_consensus import read_csv
from src.vision.cutout_probe import cell_p1n, pct
from src.vision.shortcut_probe import BACKBONES, BOOT_SEED, N_BOOT

MIN_GROUPS = 10
S0_MIN = 10
S1_SUPPORT, S1_LOWER, S1_REFUTE = 0.80, 0.50, 0.50


def museums_ok(mask, inst, groups, min_groups=MIN_GROUPS) -> list[str]:
    return sorted(m for m in np.unique(inst[mask])
                  if len(set(groups[mask & (inst == m)])) >= min_groups)


def build_cells(sp, gen, inst, groups, min_groups=MIN_GROUPS, named_only=False):
    """Paired (species cell, parent genus cell) lists; each cell is (name, rows, k)."""
    sc, gc = [], []
    for s in np.unique(sp[sp != ""]):
        m = sp == s
        ms = museums_ok(m, inst, groups, min_groups)
        if len(ms) < 2:
            continue
        g = gen[m][0]
        gm = (gen == g) & (sp != "" if named_only else True)
        gms = [x for x in ms if x in museums_ok(gm, inst, groups, min_groups)]
        if len(gms) < 2:
            continue
        sc.append((s, np.flatnonzero(m & np.isin(inst, gms)), len(gms)))
        gc.append((g, np.flatnonzero(gm & np.isin(inst, gms)), len(gms)))
    return sc, gc


def genus_boot(num, den, genera, n=N_BOOT, seed=BOOT_SEED):
    """Ratio of means over paired cells; whole genera resampled with replacement."""
    ug = np.unique(genera)
    idx = {g: np.flatnonzero(genera == g) for g in ug}
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    for b in range(n):
        rows = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        out[b] = num[rows].mean() / den[rows].mean()
    return float(num.mean() / den.mean()), out


def s1_verdict(k: float, lo: float) -> str:
    if k >= S1_SUPPORT and lo > S1_LOWER:
        return "supported"
    if k < S1_REFUTE:
        return "refuted"
    return "inconclusive"


def analyse(x, sp, gen, inst, groups, n_boot=N_BOOT, named_only=False) -> dict:
    sc, gc = build_cells(sp, gen, inst, groups, named_only=named_only)
    res = {"n_species_cells": len(sc), "S0": len(sc) >= S0_MIN}
    if not sc:
        return res
    ps = cell_p1n(x, inst, groups, sc)
    pg = cell_p1n(x, inst, groups, gc)
    genera = np.array([c[0] for c in gc])
    k, bs = genus_boot(ps, pg, genera, n_boot)
    res.update({"n_genera": int(len(set(genera))), "P1n_sp": float(ps.mean()),
                "P1n_gen": float(pg.mean()), "K_sp": k, "ci": pct(bs),
                "verdict": s1_verdict(k, pct(bs)[0]) if res["S0"] else "not decided",
                "per_cell": [{"species": a[0], "genus": b[0], "k": a[2], "n_sp": len(a[1]),
                              "n_gen": len(b[1]), "P1n_sp": float(p), "P1n_gen": float(q)}
                             for a, b, p, q in zip(sc, gc, ps, pg)]})
    return res


def load(data: Path, backbone: str):
    z = np.load(data / "_emb" / f"{backbone}_full_probe.npz", allow_pickle=False)
    man = {r["file"]: r for r in read_csv(data / "manifest.csv")}
    files = [str(f) for f in z["files"]]
    gen = np.array([f"{man[f]['label']}|{man[f]['cell_genus']}" for f in files])
    sp = np.array([man[f]["species"].strip() for f in files])
    return z["x"], sp, gen, z["institutions"], z["groups"]


def cmd_analyse(data: Path, out_dir: Path, explore: bool) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {}
    for b in BACKBONES:
        r = analyse(*load(data, b), named_only=explore)
        res[b] = r
        print(f"== {b}: {r['n_species_cells']} species cells in {r.get('n_genera')} genera, "
              f"S0 {'pass' if r['S0'] else 'FAIL'}")
        if "K_sp" in r:
            print(f"  P1n species {r['P1n_sp']:.3f}  parent genus {r['P1n_gen']:.3f}  "
                  f"K_sp {r['K_sp']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}] -> {r['verdict']}")
            for c in r["per_cell"]:
                print(f"    {c['species']:32s} k {c['k']} n {c['n_sp']:4d}/{c['n_gen']:4d}  "
                      f"sp {c['P1n_sp']:.3f}  gen {c['P1n_gen']:.3f}")
    if not explore:
        v = [res[b].get("verdict") for b in BACKBONES]
        res["S2"] = ("supported" if v[0] == v[1] else "refuted") if res[BACKBONES[0]]["S0"] \
            else "not decided"
        print(f"S2 -> {res['S2']}")
    name = "explore_named_only.json" if explore else "result.json"
    (out_dir / name).write_text(json.dumps(res, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["analyse"])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", default="results/experiment_11")
    ap.add_argument("--explore", action="store_true",
                    help="section 5: parent genus cells from named photos only")
    a = ap.parse_args()
    cmd_analyse(Path(a.data_dir), Path(a.out_dir), a.explore)


if __name__ == "__main__":
    main()
