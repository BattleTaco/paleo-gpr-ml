"""Turn the CV predictions into the H1 numbers (experiment_03 section 1, amendments A1 to A3).

Reads ``results/transfer_cv/<condition>/fold<f>/seed<s>/predictions.jsonl``. For each seed the
five folds are pooled, so every test cell is scored once per seed by a model that never saw it.

Reports, each at IoU 0.5 (primary) and 0.3 (A3 sensitivity), on the 800 MHz cells (D1); 400 MHz
is reported in the curve table only:

- curve: void-trained AP per (host, freq, r) with cell-bootstrap CI -> ``transfer_curve.csv``,
  which ``plot_sign_vs_r.py --metric`` draws.
- H1a: AP(rm020-trained) - AP(void-trained), both scored on r = -0.20.
- H1b: pooled mirror-pair D for the void-trained detector, and the hinge "sharp" reading per host.
- H1c: recovery = (AP(void_flip) - AP(void)) / (AP(rm020) - AP(void)) at r = -0.20, with its CI.
- Cnull: void-trained false positives per image on r = 0.

A result counts as support only if it holds at both IoU thresholds (A3).
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.config import RESULTS_DIR
from src.models.transfer_stats import (
    cluster_bootstrap,
    H1_MIN_EFFECT,
    N_BOOT,
    ImageResult,
    Estimate,
    _cells_draws,
    _seed_mean,
    ap50,
    h1b_mirror_difference,
    h1b_shape,
    paired_difference,
    supported,
)

MIRROR = (0.10, 0.20, 0.30)


def load(root: Path, cond: str) -> list[list[dict]]:
    """Per seed, the pooled out-of-fold prediction records of one condition."""
    by_seed: dict[str, list[dict]] = defaultdict(list)
    for p in sorted((root / cond).glob("fold*/seed*/predictions.jsonl")):
        by_seed[p.parent.name].extend(json.loads(line) for line in p.open())
    return [by_seed[k] for k in sorted(by_seed)]


def to_results(recs: list[dict]) -> list[ImageResult]:
    return [
        ImageResult(
            image_id=r["stem"],
            cell=r["cell"],
            gt=np.asarray(r["gt"], float).reshape(-1, 4),
            boxes=np.asarray(r["boxes"], float).reshape(-1, 4),
            scores=np.asarray(r["scores"], float),
        )
        for r in recs
    ]


def select(runs: list[list[dict]], **eq) -> list[list[ImageResult]]:
    def keep(r):
        return all(
            (abs(r[k] - v) < 1e-6 if isinstance(v, float) else r[k] == v) for k, v in eq.items()
        )

    return [to_results([r for r in run if keep(r)]) for run in runs]


def _r_of(rec: dict) -> float:
    return round(rec["r"], 2) if rec["target_type"] != "void" else 9.0  # void tagged apart


def ratio_estimate(num_a, num_b, den_a, den_b, metric, n_boot, seed=0) -> Estimate:
    """(m(num_a) - m(num_b)) / (m(den_a) - m(den_b)), one shared cell draw for all four."""
    cells = sorted({im.cell for im in num_a[0]})

    def val(pick):
        d = _seed_mean(metric, den_a, cells, pick) - _seed_mean(metric, den_b, cells, pick)
        n = _seed_mean(metric, num_a, cells, pick) - _seed_mean(metric, num_b, cells, pick)
        return n / d if abs(d) > 1e-9 else np.nan

    point = val(range(len(cells)))
    boots = np.array([val(d) for d in _cells_draws(cells, n_boot, seed)])
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return Estimate(float(point), float(lo), float(hi))


def analyze(root: Path, n_boot: int = N_BOOT) -> dict:
    runs = {c: load(root, c) for c in ("void", "rm020", "void_flip")}
    runs = {c: v for c, v in runs.items() if v}
    if "void" not in runs:
        raise SystemExit("no void-trained predictions yet")
    out: dict = {"n_seeds": {c: len(v) for c, v in runs.items()}, "iou": {}}
    curve_rows = []
    for iou in (0.5, 0.3):
        metric = lambda ims, t=iou: ap50(ims, iou_thr=t)  # noqa: E731
        res: dict = {}
        # Curve: void-trained AP per host, freq, r (and void itself).
        keys = sorted({(r["host"], r["freq_mhz"], _r_of(r)) for r in runs["void"][0]})
        for host, freq, rr in keys:
            if rr == 0.0:
                continue  # null has no ground truth; reported as false positives below
            sel = [
                to_results([r for r in run if r["host"] == host and r["freq_mhz"] == freq and _r_of(r) == rr])
                for run in runs["void"]
            ]
            est = cluster_bootstrap(sel, metric, n_boot=n_boot)
            curve_rows.append(
                {"iou": iou, "host": host, "freq_mhz": freq, "r": rr if rr != 9.0 else "void",
                 "point": est.point, "lo": est.lo, "hi": est.hi}
            )
        f800 = 800.0
        # H1b: mirror pairs pooled over hosts, then the shape per host.
        by_r = {
            s * a: select(runs["void"], freq_mhz=f800, r=s * a) for a in MIRROR for s in (1, -1)
        }
        if all(run for v in by_r.values() for run in v):
            d = h1b_mirror_difference(by_r, MIRROR, metric, n_boot=n_boot)
            res["H1b_D"] = {**d.__dict__, "supported": supported(d)}
        for host in ("dry_sand", "limestone"):
            sweep = {
                rr: select(runs["void"], freq_mhz=f800, host=host, r=rr)
                for rr in (0.3, 0.2, 0.1, 0.05, -0.05, -0.1, -0.2, -0.3)
            }
            if all(run for v in sweep.values() for run in v):
                res[f"H1b_shape_{host}"] = h1b_shape(sweep, metric, n_boot=n_boot)
            else:
                res[f"H1b_shape_{host}"] = "missing cells"  # partial data
        # H1a and H1c at r = -0.20.
        if "rm020" in runs:
            ceil = select(runs["rm020"], freq_mhz=f800, r=-0.2)
            naive = select(runs["void"], freq_mhz=f800, r=-0.2)
            h1a = paired_difference(ceil, naive, metric, n_boot=n_boot)
            res["H1a"] = {**h1a.__dict__, "supported": supported(h1a)}
            if "void_flip" in runs:
                adapt = select(runs["void_flip"], freq_mhz=f800, r=-0.2)
                rec = ratio_estimate(adapt, naive, ceil, naive, metric, n_boot)
                res["H1c_recovery"] = {**rec.__dict__, "supported": rec.point >= 0.5 and rec.lo > 0}
        out["iou"][str(iou)] = res
    # Cnull: false positives per image (score >= 0.25) of the void-trained detector at r = 0.
    nulls = [[r for r in run if r["target_type"] == "null" and r["freq_mhz"] == 800.0] for run in runs["void"]]
    out["Cnull_fp_per_image_at_0.25"] = float(
        np.mean([np.mean([sum(s >= 0.25 for s in r["scores"]) for r in run]) for run in nulls if run])
    )
    # A3: support only if it holds at both thresholds.
    for k in ("H1a", "H1b_D", "H1c_recovery"):
        if all(k in out["iou"][t] for t in ("0.5", "0.3")):
            a, b = out["iou"]["0.5"][k]["supported"], out["iou"]["0.3"][k]["supported"]
            out[f"{k}_verdict"] = "supported" if a and b else "box-sensitive" if a != b else "not supported"
    out["min_effect"] = H1_MIN_EFFECT
    out["_curve"] = curve_rows
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", type=Path, default=RESULTS_DIR / "transfer_cv")
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    a = p.parse_args()
    res = analyze(a.root, a.n_boot)
    curve = res.pop("_curve")
    tables = RESULTS_DIR / "tables"
    for iou in (0.5, 0.3):
        rows = [{k: v for k, v in r.items() if k != "iou"} for r in curve if r["iou"] == iou]
        rows = [r for r in rows if r["r"] != "void"]
        with (tables / f"transfer_curve_iou{int(iou * 10):02d}.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (tables / "transfer_h1_summary.json").write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps({k: v for k, v in res.items() if k != "iou"}, indent=2, default=float))


if __name__ == "__main__":
    main()
