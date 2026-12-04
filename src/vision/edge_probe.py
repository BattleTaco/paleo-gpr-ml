"""Experiment 05: decide E1 to E4 on the three frozen views (full, center, ring).

    python -m src.vision.edge_probe --data-dir data/raw/specimen_photos/gbif_pilot

Probe, folds, A_in, A_out, G and the P1 statistic are experiment 04's (shortcut_probe.py), run
on the exp05 embeddings from blank_views.py. The bootstrap draws one set of specimen-group
weights per chunk and uses it for all three views, so differences between views are paired.

- E1: P1 statistic on ring >= 0.20, CI excludes 0 (refuted < 0.10 or CI includes 0)
- E2: G(full) - G(center) >= 0.03, CI excludes 0, with A_out(center) >= A_out(full) - 0.02;
      refuted if the drop < 0.01 or its CI includes 0; not interpretable if the guard fails
- E3: P1 statistic on center, same bars as E1
- E4: E2's drop has the same sign on both backbones

Writes results/experiment_05/<backbone>.json and E4.json, prints a summary.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from src.vision.shortcut_probe import (
    BACKBONES,
    BOOT_SEED,
    CHUNK,
    FOLD_SEEDS,
    MIN_CLASS_MUSEUM_PHOTOS,
    MIN_MUSEUM_CLASSES,
    MIN_MUSEUM_PHOTOS,
    N_BOOT,
    P1_REFUTE,
    P1_SUPPORT,
    a_out_from,
    balanced_acc,
    ci,
    group_weights,
    lomo_predict,
    museum_only_pred,
    oof_predict,
    verdict,
)

VIEWS = ["full", "center", "ring"]
E2_SUPPORT, E2_REFUTE, E2_GUARD = 0.03, 0.01, 0.02


def e2_verdict(drop: float, lo: float, a_out_change: float) -> str:
    """drop = G(full) - G(center); a_out_change = A_out(center) - A_out(full)."""
    if a_out_change < -E2_GUARD:
        return "not interpretable"
    if drop >= E2_SUPPORT and lo > 0:
        return "supported"
    if drop < E2_REFUTE or lo <= 0:
        return "refuted"
    return "inconclusive"


def e4_verdict(drops: list[float]) -> str:
    if all(d > 0 for d in drops) or all(d < 0 for d in drops):
        return "supported"
    return "refuted"


def load_view(data: Path, backbone: str, view: str) -> dict:
    z = np.load(data / "_emb" / f"exp05_{backbone}_{view}.npz", allow_pickle=False)
    return {k: z[k] for k in ("x", "labels", "institutions", "groups", "files")}


def p1_cells(y: np.ndarray, inst: np.ndarray) -> list[tuple[str, np.ndarray, int]]:
    """Eligible classes for the P1 statistic (metadata only, so the same for every view)."""
    cells = []
    for c in np.unique(y):
        ms = sorted(m for m, n in Counter(inst[y == c]).items() if n >= MIN_CLASS_MUSEUM_PHOTOS)
        if len(ms) >= 2:
            cells.append((c, np.flatnonzero((y == c) & np.isin(inst, ms)), len(ms)))
    return cells


def p1_excess(w: np.ndarray, inst: np.ndarray, cells: list, preds: list) -> np.ndarray:
    """Mean over classes of museum balanced accuracy minus 1/k. w covers the cells' rows in
    order (B x total, or one row of ones for the point estimate)."""
    pos, ex = 0, []
    for (_, rows, k), pr in zip(cells, preds):
        wc = w[..., pos:pos + len(rows)]
        pos += len(rows)
        yc = inst[rows]
        ex.append(np.mean([balanced_acc(wc, yc, p == yc) for p in pr], axis=0) - 1 / k)
    return np.mean(ex, axis=0)


def run_backbone(data: Path, backbone: str, out_dir: Path) -> dict:
    vs = {v: load_view(data, backbone, v) for v in VIEWS}
    base = vs["full"]
    for v in VIEWS[1:]:
        assert np.array_equal(vs[v]["files"], base["files"]), f"{v}: order differs from full"
    y, inst, groups = base["labels"], base["institutions"], base["groups"]
    museums = sorted(m for m in set(inst) if (inst == m).sum() >= MIN_MUSEUM_PHOTOS
                     and len(set(y[inst == m])) >= MIN_MUSEUM_CLASSES)
    assert np.isin(inst, museums).all(), "experiment 05 expects every probe museum eligible"
    cells = p1_cells(y, inst)
    ones = np.ones(len(y))

    fits: dict = {}
    for v in VIEWS:
        x = vs[v]["x"]
        for kind in ("logreg", "knn"):
            ins = [oof_predict(x, y, groups, s, kind) for s in FOLD_SEEDS]
            out, scored = lomo_predict(x, y, inst, museums, kind)
            fits[v, kind] = ([p == y for p in ins], out == y, scored)
        fits[v, "p1"] = [[oof_predict(x[rows], inst[rows], groups[rows], s, "logreg")
                          for s in FOLD_SEEDS] for _, rows, _ in cells]
        print(f"  {backbone} {v}: probes fitted", flush=True)

    res: dict = {"backbone": backbone, "n_photos": int(len(y)), "museums": museums,
                 "views": {}}
    point: dict = {}
    for v in VIEWS:
        r: dict = {}
        for kind in ("logreg", "knn"):
            c_in, c_out, scored = fits[v, kind]
            a_in = float(np.mean([balanced_acc(ones, y, c) for c in c_in]))
            a_out, per = a_out_from(ones, y, inst, c_out, scored, museums)
            r[kind] = {"A_in": a_in, "A_out": float(a_out), "G": a_in - float(a_out),
                       "A_out_per_museum": {m: float(per[m]) for m in museums}}
        r["P1"] = {"stat": float(p1_excess(np.ones(sum(len(c[1]) for c in cells)), inst, cells,
                                           fits[v, "p1"])), "n_classes": len(cells)}
        res["views"][v] = r
        point[v] = r

    # one draw per chunk, shared by all views (paired)
    rng = np.random.default_rng(BOOT_SEED)
    all_rows = np.concatenate([rows for _, rows, _ in cells])
    strata1 = np.char.add(np.char.add(y[all_rows], "|"), inst[all_rows])
    boot = {(v, k): [] for v in VIEWS for k in ("lr_in", "lr_out", "kn_in", "kn_out", "p1")}
    for start in range(0, N_BOOT, CHUNK):
        b = min(CHUNK, N_BOOT - start)
        w = group_weights(rng, b, inst, groups)
        w1 = group_weights(rng, b, strata1, groups[all_rows])
        for v in VIEWS:
            for kind, tag in (("logreg", "lr"), ("knn", "kn")):
                c_in, c_out, scored = fits[v, kind]
                boot[v, f"{tag}_in"].append(np.mean([balanced_acc(w, y, c) for c in c_in], 0))
                boot[v, f"{tag}_out"].append(a_out_from(w, y, inst, c_out, scored, museums)[0])
            boot[v, "p1"].append(p1_excess(w1, inst, cells, fits[v, "p1"]))
    bt = {k: np.concatenate(val) for k, val in boot.items()}

    for v in VIEWS:
        r = res["views"][v]
        for kind, tag in (("logreg", "lr"), ("knn", "kn")):
            bi, bo = bt[v, f"{tag}_in"], bt[v, f"{tag}_out"]
            r[kind].update({"A_in_ci": ci(bi), "A_out_ci": ci(bo), "G_ci": ci(bi - bo)})
        r["P1"]["ci"] = ci(bt[v, "p1"])

    g = {v: bt[v, "lr_in"] - bt[v, "lr_out"] for v in VIEWS}
    drop = point["full"]["logreg"]["G"] - point["center"]["logreg"]["G"]
    d_aout = point["center"]["logreg"]["A_out"] - point["full"]["logreg"]["A_out"]
    d_ain = point["center"]["logreg"]["A_in"] - point["full"]["logreg"]["A_in"]
    drop_ci = ci(g["full"] - g["center"])
    res["E1"] = {"stat": point["ring"]["P1"]["stat"], "ci": res["views"]["ring"]["P1"]["ci"]}
    res["E1"]["verdict"] = verdict(res["E1"]["stat"], res["E1"]["ci"][0], P1_SUPPORT, P1_REFUTE)
    res["E2"] = {"drop": drop, "ci": drop_ci, "A_out_change": d_aout,
                 "A_out_change_ci": ci(bt["center", "lr_out"] - bt["full", "lr_out"]),
                 "A_in_change": d_ain,
                 "A_in_change_ci": ci(bt["center", "lr_in"] - bt["full", "lr_in"]),
                 "verdict": e2_verdict(drop, drop_ci[0], d_aout)}
    res["E3"] = {"stat": point["center"]["P1"]["stat"],
                 "ci": res["views"]["center"]["P1"]["ci"]}
    res["E3"]["verdict"] = verdict(res["E3"]["stat"], res["E3"]["ci"][0], P1_SUPPORT, P1_REFUTE)

    # baselines (metadata only, same for every view) and exploratory ring check
    mo = [museum_only_pred(y, inst, groups, s) for s in FOLD_SEEDS]
    res["baselines"] = {
        "chance_in": 1 / len(np.unique(y)),
        "museum_only_in": float(np.mean([balanced_acc(ones, y, p == y) for p in mo]))}

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{backbone}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def summary(r: dict) -> str:
    f = lambda v, c: f"{v:.3f} [{c[0]:.3f}, {c[1]:.3f}]"  # noqa: E731
    lines = [f"== {r['backbone']}  ({r['n_photos']} photos)"]
    for v in VIEWS:
        lr, kn, p1 = r["views"][v]["logreg"], r["views"][v]["knn"], r["views"][v]["P1"]
        lines += [f"  {v:<6} logreg A_in {f(lr['A_in'], lr['A_in_ci'])}  A_out "
                  f"{f(lr['A_out'], lr['A_out_ci'])}  G {f(lr['G'], lr['G_ci'])}",
                  f"         kNN    A_in {kn['A_in']:.3f}  A_out {kn['A_out']:.3f}  G "
                  f"{f(kn['G'], kn['G_ci'])}   P1 {f(p1['stat'], p1['ci'])}"]
    b, e2 = r["baselines"], r["E2"]
    lines += [f"  chance {b['chance_in']:.3f}, museum-only A_in {b['museum_only_in']:.3f}",
              f"  E1 ring P1 {f(r['E1']['stat'], r['E1']['ci'])} -> {r['E1']['verdict']}",
              f"  E2 G drop {f(e2['drop'], e2['ci'])}, A_out change "
              f"{f(e2['A_out_change'], e2['A_out_change_ci'])}, A_in change "
              f"{f(e2['A_in_change'], e2['A_in_change_ci'])} -> {e2['verdict']}",
              f"  E3 center P1 {f(r['E3']['stat'], r['E3']['ci'])} -> {r['E3']['verdict']}"]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", default="results/experiment_05")
    a = ap.parse_args()
    res = [run_backbone(Path(a.data_dir), b, Path(a.out_dir)) for b in BACKBONES]
    for r in res:
        print(summary(r), flush=True)
    drops = [r["E2"]["drop"] for r in res]
    e4 = e4_verdict(drops)
    print(f"E4 G drop by backbone {dict(zip(BACKBONES, [round(d, 4) for d in drops]))} -> {e4}")
    Path(a.out_dir, "E4.json").write_text(json.dumps({"drop": dict(zip(BACKBONES, drops)),
                                                      "verdict": e4}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
