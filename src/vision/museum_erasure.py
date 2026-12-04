"""Experiment 06: erase within-class museum directions (LEACE) and test L1 to L3.

    python -m src.vision.museum_erasure --data-dir data/raw/specimen_photos/gbif_pilot

LEACE (Belrose et al. 2023) in closed form, numpy only. With Sigma the covariance of the
within-class residuals X_c, Sigma_xz their cross-covariance with the within-class centred
(class, museum) one-hot Z, W = Sigma^(-1/2) and P the projection onto col(W Sigma_xz):

    x' = x - W+ P W (x - mu)

The eraser is fit on training photos only, in every fold. Random erasure uses the same W with a
projection onto r random orthonormal directions (r = LEACE rank), 5 draws.

Writes results/experiment_06/<backbone>.json and L3.json, prints a summary.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from src.vision.embed_specimens import probe_rows
from src.vision.shortcut_probe import (
    BACKBONES,
    BOOT_SEED,
    CHUNK,
    FOLD_SEEDS,
    MIN_CLASS_MUSEUM_PHOTOS,
    N_BOOT,
    a_out_from,
    balanced_acc,
    ci,
    group_weights,
    make_probe,
)

FROZEN = {
    "dinov2": "2017883467fc032e2bae752a111d15c37e5904c37a772f5b9599a62defa4ce87",
    "siglip2": "2a7509580cafefcc9fd7ebc97b06a595813d6c1b20c8c2cb7ca7efe0688ca563",
}
EIG_TOL = 1e-6
RANDOM_SEEDS = [0, 1, 2, 3, 4]
L1_SUPPORT, L1_REFUTE = 0.10, 0.20
L2_SUPPORT, L2_REFUTE, L2_VS_RANDOM = 0.03, 0.01, 0.02


# ---------- the eraser ----------

class Eraser:
    """x' = x - (x - mu) @ E.T with E = W+ P W."""

    def __init__(self, e: np.ndarray, mu: np.ndarray, rank: int):
        self.e, self.mu, self.rank = e, mu, rank

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return x - (x - self.mu) @ self.e.T


def _whiten(xc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sigma = xc.T @ xc / len(xc)
    lam, v = np.linalg.eigh(sigma)
    keep = lam > EIG_TOL * lam.max()
    v, lam = v[:, keep], lam[keep]
    w = (v / np.sqrt(lam)) @ v.T
    w_pinv = (v * np.sqrt(lam)) @ v.T
    return w, w_pinv


def _basis(m: np.ndarray) -> np.ndarray:
    u, s, _ = np.linalg.svd(m, full_matrices=False)
    return u[:, s > EIG_TOL * max(s.max(), 1e-30)] if s.size else u[:, :0]


def within_class(x: np.ndarray, y: np.ndarray, inst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Within-class residuals of x and of the (class, museum) one-hot."""
    cells = np.char.add(np.char.add(y.astype(str), "|"), inst.astype(str))
    names = np.unique(cells)
    z = (cells[:, None] == names[None, :]).astype(np.float64)
    xc = x.astype(np.float64).copy()
    for c in np.unique(y):
        r = y == c
        xc[r] -= xc[r].mean(0)
        z[r] -= z[r].mean(0)
    return xc, z


def fit_leace(xc: np.ndarray, z: np.ndarray, mu: np.ndarray) -> Eraser:
    w, w_pinv = _whiten(xc)
    sxz = xc.T @ z / len(xc)
    u = _basis(w @ sxz)
    return Eraser(w_pinv @ (u @ u.T) @ w, mu, u.shape[1])


def fit_random(xc: np.ndarray, rank: int, mu: np.ndarray, seed: int) -> Eraser:
    w, w_pinv = _whiten(xc)
    # random directions inside the whitened data's span
    span = _basis(w)
    g = np.random.default_rng(seed).standard_normal((span.shape[1], rank))
    u = span @ np.linalg.qr(g)[0]
    return Eraser(w_pinv @ (u @ u.T) @ w, mu, rank)


def museum_eraser(x: np.ndarray, y: np.ndarray, inst: np.ndarray) -> Eraser:
    xc, z = within_class(x, y, inst)
    return fit_leace(xc, z, x.mean(0))


# ---------- fold-wise probes ----------

def _fit_predict(x, y, tr, te, kind, er=None):
    xt, xe = (x[tr], x[te]) if er is None else (er(x[tr]), er(x[te]))
    return make_probe(kind).fit(xt, y[tr]).predict(xe)


def predict_all(x, y, inst, splits, kind):
    """For each (train, test) split: raw, erased and 5 random-erased predictions."""
    n = len(y)
    raw, era = np.empty(n, y.dtype), np.empty(n, y.dtype)
    rnd = [np.empty(n, y.dtype) for _ in RANDOM_SEEDS]
    ranks = []
    for tr, te in splits:
        er = museum_eraser(x[tr], y[tr], inst[tr])
        ranks.append(er.rank)
        xc, _ = within_class(x[tr], y[tr], inst[tr])
        raw[te] = _fit_predict(x, y, tr, te, kind)
        era[te] = _fit_predict(x, y, tr, te, kind, er)
        for k, s in enumerate(RANDOM_SEEDS):
            rnd[k][te] = _fit_predict(x, y, tr, te, kind, fit_random(xc, er.rank, er.mu, s))
    return raw, era, rnd, ranks


def cv_splits(y, groups, seed):
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    return list(cv.split(y, y, groups))


def lomo_splits(inst, museums):
    return [(np.flatnonzero(inst != m), np.flatnonzero(inst == m)) for m in museums]


def p1_erased(x, y, inst, groups, cells, seed):
    """Museum predicted within each eligible class, eraser fit on every photo outside the test
    fold (all classes), so the test fold never touches the fit."""
    out = []
    for c, rows, _ in cells:
        pred = np.empty(len(rows), inst.dtype)
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        for tr, te in cv.split(rows, inst[rows], groups[rows]):
            fit_rows = np.setdiff1d(np.arange(len(y)), rows[te])
            er = museum_eraser(x[fit_rows], y[fit_rows], inst[fit_rows])
            pred[te] = make_probe("logreg").fit(er(x[rows[tr]]), inst[rows[tr]]).predict(
                er(x[rows[te]]))
        out.append(pred)
    return out


def p1_cells(y, inst):
    cells = []
    for c in np.unique(y):
        ms = sorted(m for m, n in Counter(inst[y == c]).items() if n >= MIN_CLASS_MUSEUM_PHOTOS)
        if len(ms) >= 2:
            cells.append((c, np.flatnonzero((y == c) & np.isin(inst, ms)), len(ms)))
    return cells


# ---------- decisions ----------

def l1_verdict(p1: float) -> str:
    if p1 < L1_SUPPORT:
        return "supported"
    if p1 >= L1_REFUTE:
        return "refuted"
    return "inconclusive"


def l2_verdict(gain: float, lo: float, vs_random: float) -> str:
    if gain >= L2_SUPPORT and lo > 0 and vs_random >= L2_VS_RANDOM:
        return "supported"
    if gain < L2_REFUTE or lo <= 0:
        return "refuted"
    return "inconclusive"


def l3_verdict(gains: list[float]) -> str:
    return "supported" if all(g > 0 for g in gains) or all(g < 0 for g in gains) else "refuted"


# ---------- run ----------

def load_frozen(data: Path, backbone: str):
    """Experiment 04's vectors, checked by hash, with every row-aligned field checked against
    the frozen probe set (_groups/groups.csv, use = True, in that order)."""
    z = np.load(data / "_emb" / f"{backbone}_full_probe.npz", allow_pickle=False)
    x = z["x"]
    sha = hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
    assert sha == FROZEN[backbone], f"{backbone}: vectors differ from the experiment 04 freeze"
    rows = probe_rows(data)
    for field, col in (("files", "file"), ("labels", "label"), ("institutions", "institution"),
                       ("groups", "group")):
        want = np.array([r[col] for r in rows])
        assert np.array_equal(z[field], want), f"{backbone}: {field} differ from groups.csv"
    return x, z["labels"], z["institutions"], z["groups"]


def run_backbone(data: Path, backbone: str, out_dir: Path) -> dict:
    x, y, inst, groups = load_frozen(data, backbone)
    museums = sorted(set(inst))
    ones = np.ones(len(y))

    res: dict = {"backbone": backbone, "n_photos": int(len(y)), "museums": museums}
    fits: dict = {}
    for kind in ("logreg", "knn"):
        ins = [predict_all(x, y, inst, cv_splits(y, groups, s), kind) for s in FOLD_SEEDS]
        out = predict_all(x, y, inst, lomo_splits(inst, museums), kind)
        fits[kind] = (ins, out)
        print(f"  {backbone} {kind}: fitted", flush=True)
    scored = np.ones(len(y), bool)
    for m in museums:
        scored[inst == m] = np.isin(y[inst == m], np.unique(y[inst != m]))

    def accs(w, kind):
        ins, out = fits[kind]
        a = {}
        for k, idx in (("raw", 0), ("erased", 1)):
            a[k, "in"] = np.mean([balanced_acc(w, y, f[idx] == y) for f in ins], axis=0)
            a[k, "out"] = a_out_from(w, y, inst, out[idx] == y, scored, museums)[0]
        a["random", "in"] = np.mean([balanced_acc(w, y, r == y) for f in ins for r in f[2]], 0)
        a["random", "out"] = np.mean([a_out_from(w, y, inst, r == y, scored, museums)[0]
                                      for r in out[2]], axis=0)
        return a

    cells = p1_cells(y, inst)
    p1_preds = [p1_erased(x, y, inst, groups, cells, s) for s in FOLD_SEEDS]
    print(f"  {backbone} P1 erased: fitted", flush=True)

    def p1_stat(w_cells):
        pos, ex = 0, []
        for j, (_, rows, k) in enumerate(cells):
            wc = w_cells[..., pos:pos + len(rows)]
            pos += len(rows)
            yc = inst[rows]
            ex.append(np.mean([balanced_acc(wc, yc, pp[j] == yc) for pp in p1_preds], 0) - 1 / k)
        return np.mean(ex, axis=0)

    all_rows = np.concatenate([r for _, r, _ in cells])
    strata1 = np.char.add(np.char.add(y[all_rows], "|"), inst[all_rows])
    rng = np.random.default_rng(BOOT_SEED)
    boot: dict = {}
    for start in range(0, N_BOOT, CHUNK):
        b = min(CHUNK, N_BOOT - start)
        w = group_weights(rng, b, inst, groups)
        w1 = group_weights(rng, b, strata1, groups[all_rows])
        for kind in ("logreg", "knn"):
            for key, v in accs(w, kind).items():
                boot.setdefault((kind, *key), []).append(v)
        boot.setdefault("p1", []).append(p1_stat(w1))
    bt = {k: np.concatenate(v) for k, v in boot.items()}

    for kind in ("logreg", "knn"):
        pt = accs(ones, kind)
        res[kind] = {}
        for v in ("raw", "erased", "random"):
            ai, ao = float(pt[v, "in"]), float(pt[v, "out"])
            bi, bo = bt[kind, v, "in"], bt[kind, v, "out"]
            res[kind][v] = {"A_in": ai, "A_in_ci": ci(bi), "A_out": ao, "A_out_ci": ci(bo),
                            "G": ai - ao, "G_ci": ci(bi - bo)}
    lr = res["logreg"]
    gain = lr["erased"]["A_out"] - lr["raw"]["A_out"]
    gain_ci = ci(bt["logreg", "erased", "out"] - bt["logreg", "raw", "out"])
    vs_rnd = lr["erased"]["A_out"] - lr["random"]["A_out"]
    p1 = float(p1_stat(np.ones(len(all_rows))))
    res["eraser_rank"] = {"lomo": fits["logreg"][1][3],
                          "cv": sorted(set(r for f in fits["logreg"][0] for r in f[3]))}
    res["L1"] = {"P1_erased": p1, "ci": ci(bt["p1"]), "verdict": l1_verdict(p1)}
    res["L2"] = {"gain": gain, "ci": gain_ci, "vs_random": vs_rnd,
                 "vs_random_ci": ci(bt["logreg", "erased", "out"] - bt["logreg", "random", "out"]),
                 "A_in_change": lr["erased"]["A_in"] - lr["raw"]["A_in"],
                 "verdict": l2_verdict(gain, gain_ci[0], vs_rnd)}
    _, out = fits["logreg"]
    res["A_out_per_museum"] = {
        v: {m: float(a) for m, a in a_out_from(ones, y, inst, out[i] == y, scored,
                                               museums)[1].items()}
        for v, i in (("raw", 0), ("erased", 1))}
    # per-class recall on scored held-out-museum photos; random averaged over its draws
    res["per_class_recall_out"] = {
        v: {c: float(np.mean([(p[(y == c) & scored] == c).mean() for p in preds]))
            for c in np.unique(y)}
        for v, preds in (("raw", [out[0]]), ("erased", [out[1]]), ("random", out[2]))}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{backbone}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def summary(r: dict) -> str:
    f = lambda v, c: f"{v:.3f} [{c[0]:.3f}, {c[1]:.3f}]"  # noqa: E731
    lines = [f"== {r['backbone']}  ({r['n_photos']} photos)  eraser rank lomo "
             f"{r['eraser_rank']['lomo']}, cv {r['eraser_rank']['cv']}"]
    for kind in ("logreg", "knn"):
        for v in ("raw", "erased", "random"):
            a = r[kind][v]
            lines.append(f"  {kind:<6} {v:<7} A_in {f(a['A_in'], a['A_in_ci'])}  A_out "
                         f"{f(a['A_out'], a['A_out_ci'])}  G {f(a['G'], a['G_ci'])}")
    l2 = r["L2"]
    lines += [f"  L1 P1 after erasure {f(r['L1']['P1_erased'], r['L1']['ci'])} -> "
              f"{r['L1']['verdict']}",
              f"  L2 A_out gain {f(l2['gain'], l2['ci'])}, vs random "
              f"{f(l2['vs_random'], l2['vs_random_ci'])}, A_in change {l2['A_in_change']:.3f}"
              f" -> {l2['verdict']}"]
    return "\n".join(lines)


def explore_knn_museum(data: Path, out_dir: Path) -> dict:
    """EXPLORATORY, added after the L1 to L3 run and not part of any decision (experiment 06,
    section 8). Museum predicted within each eligible class with kNN instead of logistic
    regression, raw vs erased, fold seed 0 only, eraser fit as in p1_erased."""
    res = {"note": "exploratory, post hoc, fold seed 0, not part of L1 to L3"}
    for b in BACKBONES:
        x, y, inst, groups = load_frozen(data, b)
        ex: dict = {"raw": {}, "erased": {}}
        for c, rows, k in p1_cells(y, inst):
            pr = {v: np.empty(len(rows), inst.dtype) for v in ex}
            cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
            for tr, te in cv.split(rows, inst[rows], groups[rows]):
                fit = np.setdiff1d(np.arange(len(y)), rows[te])
                er = museum_eraser(x[fit], y[fit], inst[fit])
                for v, f in (("raw", lambda a: a), ("erased", er)):
                    pr[v][te] = make_probe("knn").fit(f(x[rows[tr]]), inst[rows[tr]]).predict(
                        f(x[rows[te]]))
            for v in ex:
                ex[v][c] = float(balanced_acc(np.ones(len(rows)), inst[rows],
                                              pr[v] == inst[rows]) - 1 / k)
        res[b] = {v: {"mean_excess": float(np.mean(list(e.values()))), "per_class": e}
                  for v, e in ex.items()}
        print(b, {v: round(r["mean_excess"], 3) for v, r in res[b].items()}, flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "explore_knn_museum.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", default="results/experiment_06")
    ap.add_argument("--explore-knn", action="store_true",
                    help="run only the post-hoc exploratory kNN museum check")
    a = ap.parse_args()
    if a.explore_knn:
        explore_knn_museum(Path(a.data_dir), Path(a.out_dir))
        return
    res = [run_backbone(Path(a.data_dir), b, Path(a.out_dir)) for b in BACKBONES]
    for r in res:
        print(summary(r), flush=True)
    gains = [r["L2"]["gain"] for r in res]
    l3 = l3_verdict(gains)
    print(f"L3 A_out gain by backbone {dict(zip(BACKBONES, [round(g, 4) for g in gains]))} -> {l3}")
    Path(a.out_dir, "L3.json").write_text(json.dumps({"gain": dict(zip(BACKBONES, gains)),
                                                      "verdict": l3}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
