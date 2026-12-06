"""Experiment 08: do the named setup attributes carry the museum signal inside a genus?

    python -m src.vision.setup_probe --data-dir data/raw/specimen_photos/gbif_genus

Needs _setup/attributes.csv and _setup/gate.json from `setup_attributes gate`. Definitions are
experiment 08 section 1:
- P1n: (balanced accuracy - 1/k) / (1 - 1/k), mean over cells, fold seeds 0 to 4.
- S1 P1n_attr: museum within genus from the passing attributes only (one-hot, unknown a level).
- S2 R = P1n_attr / P1n_emb, one shared draw (strata genus and museum).
- S3 P1n_matched: museum from the embedding inside (genus, profile) cells, profile = all passing
  attributes with no unknown; at least 2 museums of 10+ specimen groups per cell, at least 15
  cells, else not testable.
- S4: experiment 07's genus A_out with sample weights that give every (genus, profile) cell the
  same total weight within its genus, minus the unweighted A_out; paired, museum strata.
- S5: same S2, S3 and S4 verdicts on both backbones.

Writes results/experiment_08/S1.json, <backbone>.json and S5.json.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from src.vision.genus_probe import MIN_HELDOUT_GENERA, MIN_HELDOUT_PHOTOS, eligible, museum_cells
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
    make_probe,
    oof_predict,
    verdict,
)

P1N_SUPPORT, P1N_REFUTE = 0.40, 0.20
R_SUPPORT, R_LO, R_REFUTE = 0.60, 0.30, 0.30
S4_SUPPORT, S4_REFUTE = 0.03, 0.01
MATCH_GROUPS, MATCH_CELLS = 10, 15
UNKNOWN = "unknown"


def p1n_stat(w: np.ndarray, inst: np.ndarray, cells: list, preds: list) -> np.ndarray:
    """Mean over cells of the normalised museum accuracy, averaged over fold seeds."""
    out = []
    for j, (_, rows, k) in enumerate(cells):
        yc = inst[rows]
        acc = np.mean([balanced_acc(w[..., rows], yc, p[j] == yc) for p in preds], 0)
        out.append((acc - 1 / k) / (1 - 1 / k))
    return np.mean(out, axis=0)


def cells_with(lab: np.ndarray, inst: np.ndarray, groups: np.ndarray, min_groups: int) -> list:
    """(name, rows, k) for labels with at least 2 museums of min_groups+ specimen groups."""
    out = []
    for g in np.unique(lab):
        ms = sorted(m for m in np.unique(inst[lab == g])
                    if len(set(groups[(lab == g) & (inst == m)])) >= min_groups)
        if len(ms) >= 2:
            out.append((g, np.flatnonzero((lab == g) & np.isin(inst, ms)), len(ms)))
    return out


def preds_for(x, inst, groups, cells) -> list[list[np.ndarray]]:
    return [[oof_predict(x[rows], inst[rows], groups[rows], s, "logreg") for _, rows, _ in cells]
            for s in FOLD_SEEDS]


def onehot(attrs: np.ndarray) -> np.ndarray:
    """attrs: n x a array of strings -> one-hot of every (attribute, value) seen."""
    cols = [(j, v) for j in range(attrs.shape[1]) for v in sorted(set(attrs[:, j]))]
    return np.stack([(attrs[:, j] == v) for j, v in cols], axis=1).astype(np.float64)


def profiles(attrs: np.ndarray) -> np.ndarray:
    return np.array(["|".join(r) for r in attrs])


def cell_weights(gen: np.ndarray, prof: np.ndarray) -> np.ndarray:
    """Every (genus, profile) cell gets the same total weight inside its genus; each genus keeps
    its photo count as total weight."""
    w = np.empty(len(gen))
    for g in np.unique(gen):
        rows = gen == g
        cnt = Counter(prof[rows])
        per_cell = rows.sum() / len(cnt)
        w[rows] = [per_cell / cnt[p] for p in prof[rows]]
    return w


def lomo_weighted(x, y, inst, museums, sw_fn) -> tuple[np.ndarray, np.ndarray]:
    """Leave-one-museum-out logistic regression with training weights sw_fn(train_rows)."""
    pred = np.empty(len(y), dtype=y.dtype)
    scored = np.zeros(len(y), dtype=bool)
    for m in museums:
        te, tr = inst == m, np.flatnonzero(inst != m)
        sw = sw_fn(tr)
        pred[te] = make_probe("logreg").fit(x[tr], y[tr], sample_weight=sw).predict(x[te])
        scored[te] = np.isin(y[te], np.unique(y[tr]))
    return pred, scored


def s2_verdict(r: float, lo: float) -> str:
    if r >= R_SUPPORT and lo > R_LO:
        return "supported"
    if r < R_REFUTE:
        return "refuted"
    return "inconclusive"


def s4_verdict(gain: float, lo: float) -> str:
    if gain >= S4_SUPPORT and lo > 0:
        return "supported"
    if gain < S4_REFUTE or lo <= 0:
        return "refuted"
    return "inconclusive"


def s5_verdict(r1: dict, r2: dict) -> str:
    same = all(r1[s]["verdict"] == r2[s]["verdict"] for s in ("S2", "S3", "S4"))
    return "supported" if same else "refuted"


def held_out_museums(gen, inst) -> list:
    return sorted(m for m in set(inst) if (inst == m).sum() >= MIN_HELDOUT_PHOTOS
                  and len(set(gen[inst == m])) >= MIN_HELDOUT_GENERA)


def analyse(x, attrs, gen, inst, groups, n_boot: int = N_BOOT, chunk: int = CHUNK,
            attr_preds: list | None = None) -> dict:
    """attrs: n x a strings (passing attributes, consensus values). Arrays cover the analysis
    set. attr_preds can be passed in so S1 is computed once for both backbones."""
    feats = onehot(attrs)
    g_cells = museum_cells(gen, inst, groups)
    a_preds = attr_preds if attr_preds is not None else preds_for(feats, inst, groups, g_cells)
    e_preds = preds_for(x, inst, groups, g_cells)
    ones = np.ones(len(gen))

    # S3 matched cells: (genus, profile) with no unknown
    prof = profiles(attrs)
    known = ~np.any(attrs == UNKNOWN, axis=1)
    gp = np.char.add(np.char.add(gen.astype(str), "#"), prof)
    km = np.flatnonzero(known)
    m_cells = cells_with(gp[km], inst[km], groups[km], MATCH_GROUPS)
    testable = len(m_cells) >= MATCH_CELLS
    m_preds = preds_for(x[km], inst[km], groups[km], m_cells) if testable else None

    # S4: weighted vs unweighted genus probe, LOMO on every analysis photo
    museums = held_out_museums(gen, inst)
    out_u, scored = lomo_weighted(x, gen, inst, museums, lambda tr: None)
    out_w, _ = lomo_weighted(x, gen, inst, museums, lambda tr: cell_weights(gen[tr], prof[tr]))
    c_u, c_w = out_u == gen, out_w == gen

    rng, rng_m, rng_o = (np.random.default_rng(BOOT_SEED) for _ in range(3))
    strata = np.char.add(np.char.add(gen.astype(str), "|"), inst.astype(str))
    strata_m = np.char.add(np.char.add(gp[km], "|"), inst[km].astype(str))
    b_a, b_e, b_m, b_u, b_w = [], [], [], [], []
    for start in range(0, n_boot, chunk):
        b = min(chunk, n_boot - start)
        w = group_weights(rng, b, strata, groups)
        b_a.append(p1n_stat(w, inst, g_cells, a_preds))
        b_e.append(p1n_stat(w, inst, g_cells, e_preds))
        if testable:
            wm = group_weights(rng_m, b, strata_m, groups[km])
            b_m.append(p1n_stat(wm, inst[km], m_cells, m_preds))
        wo = group_weights(rng_o, b, inst, groups)
        b_u.append(a_out_from(wo, gen, inst, c_u, scored, museums)[0])
        b_w.append(a_out_from(wo, gen, inst, c_w, scored, museums)[0])
    b_a, b_e = np.concatenate(b_a), np.concatenate(b_e)
    b_u, b_w = np.concatenate(b_u), np.concatenate(b_w)

    pa = float(p1n_stat(ones, inst, g_cells, a_preds))
    pe = float(p1n_stat(ones, inst, g_cells, e_preds))
    r = pa / pe
    a_u = float(a_out_from(ones, gen, inst, c_u, scored, museums)[0])
    a_w = float(a_out_from(ones, gen, inst, c_w, scored, museums)[0])
    res: dict = {"n_photos": int(len(gen)), "n_genera": int(len(set(gen))),
                 "museums_held_out": [str(m) for m in museums]}
    res["S1"] = {"P1n_attr": pa, "ci": ci(b_a),
                 "verdict": verdict(pa, ci(b_a)[0], P1N_SUPPORT, P1N_REFUTE)}
    res["S2"] = {"P1n_emb": pe, "P1n_emb_ci": ci(b_e), "R": r, "ci": ci(b_a / b_e),
                 "verdict": s2_verdict(r, ci(b_a / b_e)[0])}
    if testable:
        b_m = np.concatenate(b_m)
        pm = float(p1n_stat(np.ones(len(km)), inst[km], m_cells, m_preds))
        res["S3"] = {"P1n_matched": pm, "ci": ci(b_m), "n_cells": len(m_cells),
                     "verdict": verdict(pm, ci(b_m)[0], P1N_SUPPORT, P1N_REFUTE)}
    else:
        res["S3"] = {"n_cells": len(m_cells), "verdict": "not testable",
                     "known_share": float(known.mean())}
    res["S4"] = {"A_out_unweighted": a_u, "A_out_weighted": a_w, "gain": a_w - a_u,
                 "ci": ci(b_w - b_u), "verdict": s4_verdict(a_w - a_u, ci(b_w - b_u)[0])}
    return res


def exploratory(x, attrs, names, gen, inst, groups) -> dict:
    """Labelled exploratory: single-attribute P1n, S4 weight-permutation control, attribute
    distribution per museum."""
    g_cells = museum_cells(gen, inst, groups)
    ones = np.ones(len(gen))
    single = {}
    for j, a in enumerate(names):
        p = preds_for(onehot(attrs[:, [j]]), inst, groups, g_cells)
        single[a] = float(p1n_stat(ones, inst, g_cells, p))
    museums = held_out_museums(gen, inst)
    prof = profiles(attrs)
    rng = np.random.default_rng(BOOT_SEED)

    def perm(tr):
        w = cell_weights(gen[tr], prof[tr])
        for g in np.unique(gen[tr]):
            idx = np.flatnonzero(gen[tr] == g)
            w[idx] = rng.permutation(w[idx])
        return w

    out_p, scored = lomo_weighted(x, gen, inst, museums, perm)
    out_u, _ = lomo_weighted(x, gen, inst, museums, lambda tr: None)
    a_p = float(a_out_from(ones, gen, inst, out_p == gen, scored, museums)[0])
    a_u = float(a_out_from(ones, gen, inst, out_u == gen, scored, museums)[0])
    dist = {str(m): {a: dict(Counter(attrs[inst == m, j])) for j, a in enumerate(names)}
            for m in sorted(set(inst))}
    return {"P1n_single_attribute": single, "S4_permuted_gain": a_p - a_u,
            "attribute_share_per_museum": dist}


def load(data: Path, backbone: str, tag: str = ""):
    gate = json.loads((data / "_setup" / f"gate{tag}.json").read_text(encoding="utf-8"))
    names = gate["passing"]
    if not gate["enough"]:
        raise SystemExit(f"only {len(names)} attributes passed G0: S1 to S5 not decided")
    z = np.load(data / "_emb" / f"{backbone}_full_probe.npz", allow_pickle=False)
    with open(data / "manifest.csv", encoding="utf-8", newline="") as f:
        genus = {r["file"]: f"{r['label']}|{r['cell_genus']}" for r in csv.DictReader(f)}
    with open(data / "_setup" / f"attributes{tag}.csv", encoding="utf-8", newline="") as f:
        att = {r["file"]: [r[a] for a in names] for r in csv.DictReader(f)}
    gen = np.array([genus[f] for f in z["files"]])
    keep = eligible(gen, z["institutions"], z["groups"])
    files = z["files"][keep]
    attrs = np.array([att[f] for f in files])
    return z["x"][keep], attrs, names, gen[keep], z["institutions"][keep], z["groups"][keep]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", default="results/experiment_08")
    ap.add_argument("--tag", default="", help="_08b reads gate_08b.json and attributes_08b.csv")
    a = ap.parse_args()
    data, out_dir = Path(a.data_dir), Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res, attr_preds = {}, None
    f = lambda v, c: f"{v:.3f} [{c[0]:.3f}, {c[1]:.3f}]"  # noqa: E731
    for b in BACKBONES:
        x, attrs, names, gen, inst, groups = load(data, b, a.tag)
        if attr_preds is None:
            g_cells = museum_cells(gen, inst, groups)
            attr_preds = preds_for(onehot(attrs), inst, groups, g_cells)
        r = analyse(x, attrs, gen, inst, groups, attr_preds=attr_preds)
        r["backbone"], r["attributes"] = b, names
        r["exploratory"] = exploratory(x, attrs, names, gen, inst, groups)
        (out_dir / f"{b}.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
        print(f"== {b}: {r['n_photos']} photos, {r['n_genera']} genera, attributes {names}")
        print(f"  S1 P1n_attr {f(r['S1']['P1n_attr'], r['S1']['ci'])} -> {r['S1']['verdict']}")
        print(f"  S2 P1n_emb {f(r['S2']['P1n_emb'], r['S2']['P1n_emb_ci'])}  R "
              f"{f(r['S2']['R'], r['S2']['ci'])} -> {r['S2']['verdict']}")
        s3 = r["S3"]
        print("  S3 " + (f"P1n_matched {f(s3['P1n_matched'], s3['ci'])} ({s3['n_cells']} cells)"
                         if "ci" in s3 else f"{s3['n_cells']} matched cells") +
              f" -> {s3['verdict']}")
        s4 = r["S4"]
        print(f"  S4 A_out {s4['A_out_unweighted']:.3f} -> {s4['A_out_weighted']:.3f}, gain "
              f"{f(s4['gain'], s4['ci'])} -> {s4['verdict']}", flush=True)
        res[b] = r
    s1 = next(iter(res.values()))["S1"]  # attribute-only: the same on both backbones
    (out_dir / "S1.json").write_text(json.dumps(s1, indent=2), encoding="utf-8")
    s5 = s5_verdict(*res.values())
    print(f"S5 -> {s5}")
    (out_dir / "S5.json").write_text(json.dumps({"verdict": s5}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
