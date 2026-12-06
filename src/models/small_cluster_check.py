"""Post hoc small-cluster check on the 16-group bootstrap (experiment_03 amendment P1).

With 16 geometry groups a percentile cluster bootstrap can under-cover. For H1a and mirror D on
every A9 arm, at IoU 0.5 and column hit, this reports three things next to the registered interval:

- leave one group out: the point estimate with each group dropped, min and max;
- a group-level sign-flip test against 0: within each group, swap which side of the difference its
  images count toward; 10,000 random flips plus the identity, two-sided p (exact enumeration of
  all 2^G flips is available with ``--n-flips 0``, but at G = 16 it was too slow for RT-DETR);
- a BCa interval: bias from the same 10,000 bootstrap draws, acceleration from the leave-one-out
  values.

It is post hoc and cannot change a registered verdict. A difference is a list of pairs (a, b),
each a per-seed list of ImageResult on the same groups; the statistic is the mean over pairs of
seed-mean metric(a) minus seed-mean metric(b). H1a is one pair, mirror D is three.

Every statistic goes through ``APMetric.batch``: a group subset, a bootstrap draw and a flip are
all just weight vectors over groups, so 10,000 flips cost about as much as two bootstraps.

    python -m src.models.small_cluster_check
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from scipy.stats import norm

from src.config import RESULTS_DIR
from src.models.transfer_stats import (
    HIT,
    N_BOOT,
    APMetric,
    ImageResult,
    _cells_draws,
    _weights,
)

Runs = Sequence[Sequence[ImageResult]]
Pairs = Sequence[tuple[Runs, Runs]]


def _seed_mean_w(metric: APMetric, runs: Runs, cells: list[str], w: np.ndarray) -> np.ndarray:
    """Seed-mean metric for each row of group weights *w* (rows x groups)."""
    vals = np.vstack([metric.batch(run, cells, w) for run in runs])
    with np.errstate(all="ignore"):
        return np.nanmean(vals, axis=0)


def pair_cells(pairs: Pairs) -> list[str]:
    cells = sorted({im.cell for im in pairs[0][0][0]})
    for a, b in pairs:
        for side in (a, b):
            if sorted({im.cell for im in side[0]}) != cells:
                raise ValueError("every side of every pair needs the same groups")
    return cells


def diff_w(pairs: Pairs, metric: APMetric, cells: list[str], w: np.ndarray) -> np.ndarray:
    """The difference statistic for each row of group weights."""
    return np.mean(
        [_seed_mean_w(metric, a, cells, w) - _seed_mean_w(metric, b, cells, w) for a, b in pairs],
        axis=0,
    )


def leave_one_out(pairs: Pairs, metric: APMetric) -> np.ndarray:
    """The statistic with each group dropped in turn (one value per group, in sorted order)."""
    cells = pair_cells(pairs)
    return diff_w(pairs, metric, cells, 1.0 - np.eye(len(cells)))


def _relabel(run: Sequence[ImageResult], tag: str) -> list[ImageResult]:
    return [dataclasses.replace(im, cell=f"{tag}|{im.cell}") for im in run]


def flip_stats(pairs: Pairs, metric: APMetric, flips: np.ndarray) -> np.ndarray:
    """The statistic under each row of *flips* (rows x groups, 1 = swap that group's sides).

    Each seed's a and b runs are stacked into one run with groups tagged by side, so a flip is a
    weight vector: side a keeps its own images where the flip is 0 and takes b's where it is 1.
    Seed i of a is paired with seed i of b.
    """
    cells = pair_cells(pairs)
    tagged = [f"a|{c}" for c in cells] + [f"b|{c}" for c in cells]
    f = flips.astype(float)
    w_a = np.hstack([1.0 - f, f])
    w_b = np.hstack([f, 1.0 - f])
    out = []
    for a, b in pairs:
        if len(a) != len(b):
            raise ValueError("sign flips pair seeds, so both sides need the same seed count")
        both = [_relabel(ra, "a") + _relabel(rb, "b") for ra, rb in zip(a, b, strict=True)]
        out.append(
            _seed_mean_w(metric, both, tagged, w_a) - _seed_mean_w(metric, both, tagged, w_b)
        )
    return np.mean(out, axis=0)


def all_flips(n: int) -> np.ndarray:
    return np.array(list(itertools.product((0, 1), repeat=n)), dtype=np.int8)


def sign_flip_p(pairs: Pairs, metric: APMetric, n_flips: int = 10_000, seed: int = 0):
    """Two-sided p of the observed statistic against group-level flips.

    *n_flips* random flips plus the identity (a valid Monte Carlo p, since the observed value is
    one of the counted draws), or every one of the 2^G flips when *n_flips* is 0.
    """
    n = len(pair_cells(pairs))
    if n_flips == 0:
        flips = all_flips(n)
    else:
        rng = np.random.default_rng(seed)
        flips = np.vstack([np.zeros((1, n), np.int8), rng.integers(0, 2, (n_flips, n), np.int8)])
    t = flip_stats(pairs, metric, flips)
    obs = t[np.all(flips == 0, axis=1)][0]
    t = t[~np.isnan(t)]
    return float(obs), float(np.mean(np.abs(t) >= abs(obs) - 1e-12))


def bca_interval(point: float, boots: np.ndarray, jack: np.ndarray, alpha: float = 0.05):
    """Bias-corrected and accelerated percentile interval (Efron 1987)."""
    boots = boots[~np.isnan(boots)]
    prop = np.mean(boots < point) + 0.5 * np.mean(boots == point)
    z0 = norm.ppf(np.clip(prop, 1e-6, 1 - 1e-6))
    d = jack.mean() - jack
    den = 6.0 * np.sum(d**2) ** 1.5
    acc = float(np.sum(d**3) / den) if den > 0 else 0.0
    qs = []
    for z in norm.ppf([alpha / 2, 1 - alpha / 2]):
        qs.append(100 * norm.cdf(z0 + (z0 + z) / (1 - acc * (z0 + z))))
    lo, hi = np.percentile(boots, qs)
    return float(lo), float(hi), float(z0), acc


def check(
    pairs: Pairs, metric: APMetric, n_boot: int = N_BOOT, seed: int = 0, n_flips: int = 10_000
) -> dict:
    cells = pair_cells(pairs)
    point = float(diff_w(pairs, metric, cells, np.ones((1, len(cells))))[0])
    boots = diff_w(pairs, metric, cells, _weights(_cells_draws(cells, n_boot, seed), len(cells)))
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    jack = leave_one_out(pairs, metric)
    b_lo, b_hi, z0, acc = bca_interval(point, boots, jack)
    _, p = sign_flip_p(pairs, metric, n_flips)
    return {
        "n_groups": len(cells),
        "point": point,
        "pct_lo": float(lo),
        "pct_hi": float(hi),
        "bca_lo": b_lo,
        "bca_hi": b_hi,
        "bca_z0": z0,
        "bca_acc": acc,
        "loo_min": float(np.nanmin(jack)),
        "loo_max": float(np.nanmax(jack)),
        "loo_drop_argmin": cells[int(np.nanargmin(jack))],
        "loo_drop_argmax": cells[int(np.nanargmax(jack))],
        "flip_p": p,
        "n_flips": n_flips or 2 ** len(cells),
    }


ARMS = (
    ("_a9", "YOLOv8n, A3 labels (main)"),
    ("_a9env", "YOLOv8n, envelope input (A5)"),
    ("_a9a6", "YOLOv8n, physics labels (A6)"),
    ("_a10", "RT-DETR-l, A3 labels (A10)"),
)
MIRROR = (0.10, 0.20, 0.30)


def arm_pairs(root: Path, suffix: str) -> dict[str, Pairs]:
    from src.models.analyze_transfer import load, select

    void = load(root, "void" + suffix, "geometry")
    rm = load(root, "rm020" + suffix, "geometry")
    f = 800.0
    return {
        "H1a": [(select(rm, freq_mhz=f, r=-0.2), select(void, freq_mhz=f, r=-0.2))],
        "mirror D": [
            (select(void, freq_mhz=f, r=a), select(void, freq_mhz=f, r=-a)) for a in MIRROR
        ],
    }


def reading_changes(r: dict, min_effect: float = 0.10) -> str:
    """Which of the P1 criteria, if any, this row trips."""
    flags = []
    pct_excl = r["pct_lo"] > 0 or r["pct_hi"] < 0
    if pct_excl != (r["flip_p"] < 0.05):
        flags.append("sign-flip disagrees with percentile CI")
    bca_excl = r["bca_lo"] > 0 or r["bca_hi"] < 0
    if bca_excl != pct_excl:
        flags.append("BCa crosses 0")
    if (r["bca_lo"] > 0 and r["point"] >= min_effect) != (
        r["pct_lo"] > 0 and r["point"] >= min_effect
    ):
        flags.append("BCa changes the 0.10 rule")
    if r["point"] >= min_effect and r["loo_min"] < min_effect:
        flags.append("one group drop takes it under 0.10")
    if r["point"] < min_effect and r["loo_max"] >= min_effect:
        flags.append("one group drop takes it over 0.10")
    return "; ".join(flags) or "no"


def write_table(rows: list[dict], out: Path) -> None:
    lines = [
        "| arm | estimate | metric | point | percentile 95% | BCa 95% | drop one group, range | "
        "sign-flip p | reading changes? |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['arm_label']} | {r['estimate']} | {r['metric']} | {r['point']:.3f} | "
            f"[{r['pct_lo']:.3f}, {r['pct_hi']:.3f}] | [{r['bca_lo']:.3f}, {r['bca_hi']:.3f}] | "
            f"{r['loo_min']:.3f} to {r['loo_max']:.3f} | {r['flip_p']:.4f} | {r['changes']} |"
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    import time

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", type=Path, default=RESULTS_DIR / "transfer_cv")
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    p.add_argument("--n-flips", type=int, default=10_000, help="0: all 2^G flips")
    p.add_argument("--arms", nargs="*", default=[s for s, _ in ARMS])
    p.add_argument("--out", type=Path, default=RESULTS_DIR / "figures" / "paper")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    js = a.out / "s_small_cluster_check.json"
    rows = json.loads(js.read_text()) if js.exists() else []
    done = {(r["arm"], r["estimate"], r["metric"]) for r in rows}
    for suffix, label in ARMS:
        if suffix not in a.arms:
            continue
        for est, pairs in arm_pairs(a.root, suffix).items():
            for thr, mname in ((0.5, "IoU 0.5"), (HIT, "column hit")):
                if (suffix.lstrip("_"), est, mname) in done:
                    continue  # rerunning resumes where a stopped run left off
                t0 = time.time()
                r = check(pairs, APMetric(thr), a.n_boot, n_flips=a.n_flips)
                r.update(arm=suffix.lstrip("_"), arm_label=label, estimate=est, metric=mname)
                r["changes"] = reading_changes(r)
                r["seconds"] = round(time.time() - t0, 1)
                rows.append(r)
                js.write_text(json.dumps(rows, indent=2))
                keys = ("arm", "estimate", "metric", "point", "flip_p", "changes", "seconds")
                print(json.dumps({k: r[k] for k in keys}), flush=True)
    order = {s.lstrip("_"): i for i, (s, _) in enumerate(ARMS)}
    rows.sort(key=lambda r: (order[r["arm"]], r["estimate"] != "H1a", r["metric"] != "IoU 0.5"))
    write_table(rows, a.out / "s_small_cluster_check.md")


if __name__ == "__main__":
    main()
