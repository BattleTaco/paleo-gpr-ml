"""Turn the CV predictions into the H1 numbers (experiment_03 section 1, amendments A1 to A4).

Reads ``results/transfer_cv/<condition>/fold<f>/seed<s>/predictions.jsonl``. For each seed the
five folds are pooled, so every test cell is scored once per seed by a model that never saw it.

Every evaluation set for an r value also holds the same cells' null images as negatives (A4),
so a detector's confidence on a target is measured against its firing on empty ground.

Reports, each at IoU 0.5 (primary), IoU 0.3 (A3) and column hit (A4: the box contains the apex
column and overlaps the label box in time), on the 800 MHz cells (D1); 400 MHz is reported in
the curve table only:

- curve: void-trained AP per (host, freq, r) with cell-bootstrap CI -> ``transfer_curve.csv``,
  which ``plot_sign_vs_r.py --metric`` draws.
- H1a: AP(rm020-trained) - AP(void-trained), both scored on r = -0.20.
- H1b: pooled mirror-pair D for the void-trained detector, and the hinge "sharp" reading per host.
- H1c: recovery = (AP(void_flip) - AP(void)) / (AP(rm020) - AP(void)) at r = -0.20, with its CI.
- Cnull: void-trained false positives per image on r = 0.

``--metric recall`` swaps AP for the registered secondary metric (experiment_03 section 4), recall
at the score threshold allowing 0.1 false positives per image, and writes ``*_recall01`` tables.
The 0.10 support rule was set for AP; for recall it is reported as a reading, not a verdict.

An IoU 0.5 result counts as support only if the column-hit check agrees (A4). If IoU says yes
and the column hit says no, the verdict is "box-confounded".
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
    H1_MIN_EFFECT,
    HIT,
    N_BOOT,
    APMetric,
    Estimate,
    ImageResult,
    RecallAtFPPI,
    _cells_draws,
    _seed_mean,
    _seed_means,
    cluster_bootstrap,
    h1b_mirror_difference,
    h1b_shape,
    paired_difference,
    supported,
)

MIRROR = (0.10, 0.20, 0.30)
THRESHOLDS = (0.5, 0.3, HIT)  # A3, A4


def load(root: Path, cond: str, cluster: str = "cell") -> list[list[dict]]:
    """Per seed, the pooled out-of-fold prediction records of one condition.

    ``cluster="geometry"`` relabels each record's cell as its geometry group (host, depth,
    radius; A9), so the bootstrap resamples whole groups instead of scenes.
    """
    from src.data.build_synthetic_splits import geometry_of

    by_seed: dict[str, list[dict]] = defaultdict(list)
    for p in sorted((root / cond).glob("fold*/seed*/predictions.jsonl")):
        recs = [json.loads(line) for line in p.open()]
        if cluster == "geometry":
            for r in recs:
                r["cell"] = geometry_of(r["cell"])
        by_seed[p.parent.name].extend(recs)
    return [by_seed[k] for k in sorted(by_seed)]


def to_results(recs: list[dict]) -> list[ImageResult]:
    return [
        ImageResult(
            image_id=r["stem"],
            cell=r["cell"],
            gt=np.asarray(r["gt"], float).reshape(-1, 4),
            boxes=np.asarray(r["boxes"], float).reshape(-1, 4),
            scores=np.asarray(r["scores"], float),
            gt_pts=np.asarray(r.get("gt_pts", []), float).reshape(-1, 2),
        )
        for r in recs
    ]


def _matches(rec: dict, eq: dict) -> bool:
    return all(
        (abs(rec[k] - v) < 1e-6 if isinstance(v, float) else rec[k] == v) for k, v in eq.items()
    )


def select(runs: list[list[dict]], **eq) -> list[list[ImageResult]]:
    """Records matching *eq*, plus the null images of the same cells as negatives (A4).

    AP only ranks detections inside the evaluation set. Scored on one r value's images alone, a
    detector that fires at 0.001 confidence on every bone image would get full AP. With the same
    cells' null images in the set, its detections have to outrank its firing on empty ground.
    """
    rest = {k: v for k, v in eq.items() if k != "r"}
    out = []
    for run in runs:
        hits = [r for r in run if _matches(r, eq) and r["target_type"] != "null"]
        cells = {r["cell"] for r in hits}
        nulls = [
            r
            for r in run
            if r["target_type"] == "null" and r["cell"] in cells and _matches(r, rest)
        ]
        out.append(to_results(hits + nulls))
    return out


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
    draws = _cells_draws(cells, n_boot, seed)
    sm = {
        k: _seed_means(metric, v, cells, draws)
        for k, v in (("na", num_a), ("nb", num_b), ("da", den_a), ("db", den_b))
    }
    d = sm["da"] - sm["db"]
    with np.errstate(all="ignore"):
        boots = np.where(np.abs(d) > 1e-9, (sm["na"] - sm["nb"]) / d, np.nan)
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return Estimate(float(point), float(lo), float(hi))


METRICS = {"ap": APMetric, "recall": RecallAtFPPI}


def ap_curve(runs: list[list[dict]], iou: float, n_boot: int, kind: str = "ap") -> list[dict]:
    """AP with cell-bootstrap CI per (host, freq, r) for one detector's per-seed records.

    r = 0 (null) has no ground truth and is skipped; void is reported with r = "void".
    """
    metric = METRICS[kind](iou)
    rows = []
    for host, freq, rr in sorted({(r["host"], r["freq_mhz"], _r_of(r)) for r in runs[0]}):
        if rr == 0.0:
            continue
        sel = []
        for run in runs:  # this r's images plus the same cells' nulls as negatives (A4)
            hits = [
                r for r in run if r["host"] == host and r["freq_mhz"] == freq and _r_of(r) == rr
            ]
            cells = {r["cell"] for r in hits}
            nulls = [r for r in run if r["target_type"] == "null" and r["cell"] in cells]
            sel.append(to_results(hits + nulls))
        est = cluster_bootstrap(sel, metric, n_boot=n_boot)
        rows.append(
            {
                "iou": iou,
                "host": host,
                "freq_mhz": freq,
                "r": rr if rr != 9.0 else "void",
                "point": est.point,
                "lo": est.lo,
                "hi": est.hi,
            }
        )
    return rows


def analyze(
    root: Path, n_boot: int = N_BOOT, suffix: str = "", cluster: str = "cell", kind: str = "ap"
) -> dict:
    """*suffix* picks a representation arm, e.g. "_env" for the A5 envelope runs; *cluster* the
    bootstrap unit (scene, or geometry group for A9)."""
    runs = {c: load(root, c + suffix, cluster) for c in ("void", "rm020", "void_flip")}
    runs = {c: v for c, v in runs.items() if v}
    if "void" not in runs:
        raise SystemExit("no void-trained predictions yet")
    out: dict = {"n_seeds": {c: len(v) for c, v in runs.items()}, "iou": {}}
    curve_rows = []
    for iou in THRESHOLDS:
        metric = METRICS[kind](iou)
        res: dict = {}
        # Curve: void-trained AP per host, freq, r (and void itself).
        curve_rows += ap_curve(runs["void"], iou, n_boot, kind)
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
    nulls = [
        [r for r in run if r["target_type"] == "null" and r["freq_mhz"] == 800.0]
        for run in runs["void"]
    ]
    out["Cnull_fp_per_image_at_0.25"] = float(
        np.mean(
            [np.mean([sum(s >= 0.25 for s in r["scores"]) for r in run]) for run in nulls if run]
        )
    )
    # A3 + A4: IoU 0.5 is primary. It counts as support only if the column-hit check (box
    # height and which echo it sits on don't matter) agrees; IoU 0.3 is reported alongside.
    for k in ("H1a", "H1b_D", "H1c_recovery"):
        if all(k in out["iou"][t] for t in ("0.5", HIT)):
            a, pt = out["iou"]["0.5"][k]["supported"], out["iou"][HIT][k]["supported"]
            out[f"{k}_verdict"] = (
                "supported"
                if a and pt
                else "box-confounded"
                if a
                else "hit-only"
                if pt
                else "not supported"
            )
    out["min_effect"] = H1_MIN_EFFECT
    out["metric"] = kind if kind == "ap" else "recall@0.1fppi"
    out["_curve"] = curve_rows
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", type=Path, default=RESULTS_DIR / "transfer_cv")
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    p.add_argument("--suffix", default="", help='representation arm, e.g. "_env" (A5)')
    p.add_argument(
        "--cluster", choices=("cell", "geometry"), default="cell", help="bootstrap unit (A9)"
    )
    p.add_argument("--metric", choices=tuple(METRICS), default="ap", help="recall: recall@0.1 FPPI")
    a = p.parse_args()
    res = analyze(a.root, a.n_boot, a.suffix, a.cluster, a.metric)
    tag_out = a.suffix + ("_geomclust" if a.cluster == "geometry" else "")
    tag_out += "_recall01" if a.metric == "recall" else ""
    curve = res.pop("_curve")
    tables = RESULTS_DIR / "tables"
    for iou in THRESHOLDS:
        rows = [{k: v for k, v in r.items() if k != "iou"} for r in curve if r["iou"] == iou]
        rows = [r for r in rows if r["r"] != "void"]
        tag = "hit" if iou == HIT else f"iou{int(iou * 10):02d}"
        with (tables / f"transfer_curve_{tag}{tag_out}.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (tables / f"transfer_h1_summary{tag_out}.json").write_text(
        json.dumps(res, indent=2, default=float)
    )
    print(json.dumps({k: v for k, v in res.items() if k != "iou"}, indent=2, default=float))


if __name__ == "__main__":
    main()
