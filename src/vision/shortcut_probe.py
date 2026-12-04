"""Experiment 04 milestone 6: decide P1, P2 and P4 on the frozen embeddings.

    python -m src.vision.shortcut_probe --data-dir data/raw/specimen_photos/gbif_pilot

Everything here follows experiment 04 sections 1, 2 and 6 plus the clarifications logged in
section 10 before this ran. In short:

- probe: logistic regression (L2, C = 1.0, balanced class weights) on the L2-normalised
  embeddings from embed_specimens.py; kNN (k = 10, cosine) on the same folds as a check
- A_in: 5-fold StratifiedGroupKFold over specimen groups, fold seeds 0 to 4, mean balanced
  accuracy over the 15 classes
- A_out: leave one museum out, balanced accuracy over classes seen in training, combined by the
  number of scored photos
- G = A_in - A_out
- P1: museum predicted within each class (its eligible museums only), mean of (balanced
  accuracy - 1/k) over classes
- bootstrap: 10,000 resamples of specimen groups within each museum (within class and museum for
  P1) on the fixed out-of-fold predictions; same draw for A_in and A_out, so G's CI is paired

Writes results/experiment_04/<backbone>.json and per-photo predictions, prints a summary.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier

BACKBONES = ["dinov2", "siglip2"]
FOLD_SEEDS = [0, 1, 2, 3, 4]
N_BOOT, BOOT_SEED, CHUNK = 10_000, 2026, 1000
MIN_MUSEUM_PHOTOS, MIN_MUSEUM_CLASSES = 50, 3
MIN_CLASS_MUSEUM_PHOTOS = 20
P1_SUPPORT, P1_REFUTE = 0.20, 0.10
P2_SUPPORT, P2_REFUTE = 0.05, 0.02


def make_probe(kind: str):
    if kind == "logreg":
        return LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)
    return KNeighborsClassifier(n_neighbors=10, metric="cosine")


def balanced_acc(w: np.ndarray, y: np.ndarray, correct: np.ndarray,
                 classes: np.ndarray | None = None) -> np.ndarray:
    """Weighted balanced accuracy, one value per row of w (shape B x n, or n for one value).

    Per-class recall is sum(w * correct) / sum(w) over that class's photos; the mean runs over
    the given classes (default: all classes in y) that have weight in that row.
    """
    single = w.ndim == 1
    w = np.atleast_2d(w).astype(np.float64)
    cls = np.unique(y) if classes is None else np.asarray(classes)
    onehot = (y[:, None] == cls[None, :]).astype(np.float64)
    den = w @ onehot
    num = w @ (onehot * correct[:, None])
    with np.errstate(invalid="ignore", divide="ignore"):
        rec = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    out = np.nanmean(rec, axis=1)
    return out[0] if single else out


def group_weights(rng: np.random.Generator, b: int, strata: np.ndarray,
                  groups: np.ndarray) -> np.ndarray:
    """B x n row weights: within each stratum, draw its groups with replacement (as many draws as
    it has groups); every photo gets the number of times its group was drawn."""
    n = len(groups)
    w = np.zeros((b, n), dtype=np.float32)
    for s in np.unique(strata):
        rows = np.flatnonzero(strata == s)
        g_codes, inv = np.unique(groups[rows], return_inverse=True)
        counts = rng.multinomial(len(g_codes), np.full(len(g_codes), 1 / len(g_codes)), size=b)
        w[:, rows] = counts[:, inv]
    return w


def oof_predict(x: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int,
                kind: str) -> np.ndarray:
    pred = np.empty(len(y), dtype=y.dtype)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for tr, te in cv.split(x, y, groups):
        pred[te] = make_probe(kind).fit(x[tr], y[tr]).predict(x[te])
    return pred


def museum_only_pred(y: np.ndarray, inst: np.ndarray, groups: np.ndarray, seed: int) -> np.ndarray:
    pred = np.empty(len(y), dtype=y.dtype)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for tr, te in cv.split(y, y, groups):
        top = {m: Counter(y[tr][inst[tr] == m]).most_common(1)[0][0] for m in set(inst[tr])}
        overall = Counter(y[tr]).most_common(1)[0][0]
        pred[te] = [top.get(m, overall) for m in inst[te]]
    return pred


def lomo_predict(x: np.ndarray, y: np.ndarray, inst: np.ndarray, museums: list[str],
                 kind: str) -> tuple[np.ndarray, np.ndarray]:
    """Leave-one-museum-out predictions and a mask of photos that are scored (their class was
    in training)."""
    pred = np.empty(len(y), dtype=y.dtype)
    scored = np.zeros(len(y), dtype=bool)
    for m in museums:
        te, tr = inst == m, inst != m
        pred[te] = make_probe(kind).fit(x[tr], y[tr]).predict(x[te])
        scored[te] = np.isin(y[te], np.unique(y[tr]))
    return pred, scored


def a_out_from(w: np.ndarray, y: np.ndarray, inst: np.ndarray, correct: np.ndarray,
               scored: np.ndarray, museums: list[str]) -> tuple[np.ndarray, dict]:
    per, weights = {}, {}
    for m in museums:
        rows = np.flatnonzero((inst == m) & scored)
        per[m] = balanced_acc(w[..., rows], y[rows], correct[rows])
        weights[m] = len(rows)
    tot = sum(weights.values())
    return sum(per[m] * weights[m] / tot for m in museums), per


def ci(v: np.ndarray) -> list[float]:
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def verdict(est: float, lo: float, support: float, refute: float) -> str:
    if est >= support and lo > 0:
        return "supported"
    if est < refute or lo <= 0:
        return "refuted"
    return "inconclusive"


def run_backbone(data: Path, backbone: str, out_dir: Path) -> dict:
    z = np.load(data / "_emb" / f"{backbone}_full_probe.npz", allow_pickle=False)
    x, y, inst, groups = z["x"], z["labels"], z["institutions"], z["groups"]
    museums = sorted(m for m in set(inst) if (inst == m).sum() >= MIN_MUSEUM_PHOTOS
                     and len(set(y[inst == m])) >= MIN_MUSEUM_CLASSES)
    keep = np.isin(inst, museums)
    x, y, inst, groups, files = x[keep], y[keep], inst[keep], groups[keep], z["files"][keep]
    classes = np.unique(y)
    res: dict = {"backbone": backbone, "n_photos": int(len(y)), "museums": museums,
                 "n_classes": int(len(classes))}
    rng = np.random.default_rng(BOOT_SEED)
    preds_out = {"file": files, "label": y, "institution": inst}

    # P2: A_in, A_out, G for the main probe and the kNN check
    for kind in ("logreg", "knn"):
        ins = [oof_predict(x, y, groups, s, kind) for s in FOLD_SEEDS]
        out, scored = lomo_predict(x, y, inst, museums, kind)
        c_in = [p == y for p in ins]
        c_out = out == y
        ones = np.ones(len(y))
        a_in = float(np.mean([balanced_acc(ones, y, c) for c in c_in]))
        a_out, per = a_out_from(ones, y, inst, c_out, scored, museums)
        boot_in, boot_out = [], []
        for start in range(0, N_BOOT, CHUNK):
            w = group_weights(rng, min(CHUNK, N_BOOT - start), inst, groups)
            boot_in.append(np.mean([balanced_acc(w, y, c) for c in c_in], axis=0))
            boot_out.append(a_out_from(w, y, inst, c_out, scored, museums)[0])
        bi, bo = np.concatenate(boot_in), np.concatenate(boot_out)
        res[kind] = {"A_in": a_in, "A_in_ci": ci(bi), "A_out": float(a_out),
                     "A_out_ci": ci(bo), "G": a_in - float(a_out), "G_ci": ci(bi - bo),
                     "A_out_per_museum": {m: float(per[m]) for m in museums},
                     "scored_photos_out": int(scored.sum())}
        for s, p in zip(FOLD_SEEDS, ins):
            preds_out[f"{kind}_in_seed{s}"] = p
        preds_out[f"{kind}_out"] = out
        if kind == "logreg":
            res[kind]["per_class_recall_in"] = {
                c: float(np.mean([(p[y == c] == c).mean() for p in ins])) for c in classes}
            res[kind]["per_class_recall_out"] = {
                c: float((out[(y == c) & scored] == c).mean()) for c in classes}

    # baselines
    mo = [museum_only_pred(y, inst, groups, s) for s in FOLD_SEEDS]
    chance_out = sum((1 / len(set(y[inst != m]) & set(y[inst == m])))
                     * ((inst == m) & np.isin(y, np.unique(y[inst != m]))).sum()
                     for m in museums) / res["logreg"]["scored_photos_out"]
    res["baselines"] = {
        "chance_in": 1 / len(classes), "chance_out": float(chance_out),
        "museum_only_in": float(np.mean([balanced_acc(np.ones(len(y)), y, p == y) for p in mo])),
        "museum_only_out": None}

    # P1: museum within each class
    p1_rows, p1_strata, p1_cells = [], [], []
    per_class = {}
    for c in classes:
        ms = sorted(m for m, n in Counter(inst[y == c]).items() if n >= MIN_CLASS_MUSEUM_PHOTOS)
        if len(ms) < 2:
            continue
        rows = np.flatnonzero((y == c) & np.isin(inst, ms))
        preds = [oof_predict(x[rows], inst[rows], groups[rows], s, "logreg") for s in FOLD_SEEDS]
        acc = float(np.mean([balanced_acc(np.ones(len(rows)), inst[rows], p == inst[rows])
                             for p in preds]))
        per_class[c] = {"k": len(ms), "museums": ms, "bal_acc": acc, "excess": acc - 1 / len(ms)}
        p1_cells.append((c, rows, preds, len(ms)))
        p1_rows.append(rows)
        p1_strata.append(np.char.add(np.char.add(y[rows], "|"), inst[rows]))
    all_rows = np.concatenate(p1_rows)
    strata = np.concatenate(p1_strata)
    p1_est = float(np.mean([v["excess"] for v in per_class.values()]))
    boots = []
    for start in range(0, N_BOOT, CHUNK):
        w = group_weights(rng, min(CHUNK, N_BOOT - start), strata, groups[all_rows])
        pos, ex = 0, []
        for c, rows, preds, k in p1_cells:
            wc = w[:, pos:pos + len(rows)]
            pos += len(rows)
            yc = inst[rows]
            ex.append(np.mean([balanced_acc(wc, yc, p == yc) for p in preds], axis=0) - 1 / k)
        boots.append(np.mean(ex, axis=0))
    b1 = np.concatenate(boots)
    res["P1"] = {"stat": p1_est, "ci": ci(b1), "n_classes": len(per_class),
                 "per_class": per_class}
    res["P1"]["verdict"] = verdict(p1_est, res["P1"]["ci"][0], P1_SUPPORT, P1_REFUTE)
    g, g_ci = res["logreg"]["G"], res["logreg"]["G_ci"]
    res["P2"] = {"G": g, "ci": g_ci, "verdict": verdict(g, g_ci[0], P2_SUPPORT, P2_REFUTE)}

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{backbone}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    cols = list(preds_out)
    with open(out_dir / f"{backbone}_predictions.csv", "w", encoding="utf-8") as f:
        f.write(",".join(cols) + "\n")
        for i in range(len(y)):
            f.write(",".join(str(preds_out[k][i]) for k in cols) + "\n")
    return res


def summary(r: dict) -> str:
    lr, kn, bl = r["logreg"], r["knn"], r["baselines"]
    f = lambda v, c: f"{v:.3f} [{c[0]:.3f}, {c[1]:.3f}]"  # noqa: E731
    lines = [f"== {r['backbone']}  ({r['n_photos']} photos, {r['n_classes']} classes, "
             f"museums {', '.join(r['museums'])})",
             f"  logreg  A_in {f(lr['A_in'], lr['A_in_ci'])}"
             f"  A_out {f(lr['A_out'], lr['A_out_ci'])}  G {f(lr['G'], lr['G_ci'])}",
             f"  kNN     A_in {f(kn['A_in'], kn['A_in_ci'])}"
             f"  A_out {f(kn['A_out'], kn['A_out_ci'])}  G {f(kn['G'], kn['G_ci'])}",
             f"  chance in {bl['chance_in']:.3f}, out {bl['chance_out']:.3f}; "
             f"museum-only in {bl['museum_only_in']:.3f}, out undefined",
             "  A_out per museum: " + ", ".join(f"{m} {v:.3f}"
                                                for m, v in lr["A_out_per_museum"].items()),
             f"  P1 mean excess over chance {f(r['P1']['stat'], r['P1']['ci'])} over "
             f"{r['P1']['n_classes']} classes -> {r['P1']['verdict']}",
             f"  P2 G {f(r['P2']['G'], r['P2']['ci'])} -> {r['P2']['verdict']}"]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", default="results/experiment_04")
    a = ap.parse_args()
    res = [run_backbone(Path(a.data_dir), b, Path(a.out_dir)) for b in BACKBONES]
    for r in res:
        print(summary(r), flush=True)
    gs = [r["P2"]["G"] for r in res]
    p4 = ("supported" if all(v > 0 for v in gs)
          else "refuted" if (gs[0] > 0) != (gs[1] > 0) else "inconclusive")
    print(f"P4 G by backbone {dict(zip(BACKBONES, [round(v, 4) for v in gs]))} -> {p4}")
    Path(a.out_dir, "P4.json").write_text(json.dumps({"G": dict(zip(BACKBONES, gs)),
                                                      "verdict": p4}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
