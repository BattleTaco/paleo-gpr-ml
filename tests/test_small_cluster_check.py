"""The P1 small-cluster statistics against slow, obvious reference computations."""

from __future__ import annotations

import numpy as np
import pytest

from src.models.small_cluster_check import (
    all_flips,
    bca_interval,
    check,
    flip_stats,
    leave_one_out,
    reading_changes,
    sign_flip_p,
)
from src.models.transfer_stats import APMetric, ImageResult, ap50, paired_difference


def _runs(n_cells=6, n_seeds=2, seed=0, shift=0.0):
    rng = np.random.default_rng(seed)
    runs = []
    for _ in range(n_seeds):
        run = []
        for c in range(n_cells):
            gt = np.array([[100.0, 100.0, 200.0, 180.0]])
            nb = rng.integers(1, 4)
            run.append(
                ImageResult(
                    f"t{c}",
                    f"g{c:02d}",
                    gt,
                    gt + rng.normal(shift, 20.0, size=(nb, 4)),
                    rng.random(nb),
                    gt_pts=np.array([[150.0, 120.0]]),
                )
            )
            nn = rng.integers(0, 3)
            run.append(
                ImageResult(
                    f"n{c}",
                    f"g{c:02d}",
                    np.zeros((0, 4)),
                    rng.uniform(0, 400, size=(nn, 4)),
                    rng.random(nn) * 0.6,
                )
            )
        runs.append(run)
    return runs


def _slow(pairs, keep_a, keep_b=None, thr=0.5):
    """Reference: the statistic from explicit image lists (group sets per side)."""
    keep_b = keep_a if keep_b is None else keep_b
    vals = []
    for a, b in pairs:
        ma = np.mean([ap50([im for im in r if im.cell in keep_a], thr) for r in a])
        mb = np.mean([ap50([im for im in r if im.cell in keep_b], thr) for r in b])
        vals.append(ma - mb)
    return float(np.mean(vals))


@pytest.mark.parametrize("thr", [0.5, "hit"])
def test_leave_one_out_matches_explicit_drop(thr):
    pairs = [(_runs(seed=1), _runs(seed=2, shift=12.0)), (_runs(seed=3), _runs(seed=4))]
    cells = sorted({im.cell for im in pairs[0][0][0]})
    loo = leave_one_out(pairs, APMetric(thr))
    for i, c in enumerate(cells):
        assert loo[i] == pytest.approx(_slow(pairs, set(cells) - {c}, thr=thr), abs=1e-12)


@pytest.mark.parametrize("thr", [0.5, "hit"])
def test_flip_stats_match_explicit_swaps(thr):
    a, b = _runs(seed=5), _runs(seed=6, shift=15.0)
    pairs = [(a, b)]
    cells = sorted({im.cell for im in a[0]})
    flips = all_flips(len(cells))[[0, 5, 21, 63]]
    t = flip_stats(pairs, APMetric(thr), flips)
    for k, f in enumerate(flips):
        swap = {c for c, s in zip(cells, f, strict=True) if s}
        aa = [
            [im for im in ra if im.cell not in swap] + [im for im in rb if im.cell in swap]
            for ra, rb in zip(a, b, strict=True)
        ]
        bb = [
            [im for im in rb if im.cell not in swap] + [im for im in ra if im.cell in swap]
            for ra, rb in zip(a, b, strict=True)
        ]
        ref = np.mean([ap50(x, thr) for x in aa]) - np.mean([ap50(x, thr) for x in bb])
        assert t[k] == pytest.approx(ref, abs=1e-9)


def test_identity_flip_is_the_registered_point_and_full_flip_negates_it():
    a, b = _runs(seed=7), _runs(seed=8, shift=15.0)
    obs, p = sign_flip_p([(a, b)], APMetric(0.5), n_flips=0)
    assert obs == pytest.approx(paired_difference(a, b, APMetric(0.5), n_boot=50).point, abs=1e-12)
    full = flip_stats([(a, b)], APMetric(0.5), np.ones((1, 6), np.int8))[0]
    assert full == pytest.approx(-obs, abs=1e-12)
    assert 1 / 64 <= p <= 1.0  # exact over 2^6 flips, the identity always counts


def test_bca_reduces_to_percentile_without_bias_or_skew():
    rng = np.random.default_rng(0)
    boots = rng.normal(0.0, 1.0, 200_001)
    boots = np.concatenate([boots, -boots])  # symmetric around the point, so z0 = 0
    jack = np.array([-1.0, 1.0, -2.0, 2.0])  # symmetric, so acceleration = 0
    lo, hi, z0, acc = bca_interval(0.0, boots, jack)
    assert abs(z0) < 1e-3 and acc == 0.0
    assert (lo, hi) == pytest.approx(tuple(np.percentile(boots, [2.5, 97.5])), abs=1e-2)


def test_check_on_a_clear_effect_and_reading_rules():
    a, b = _runs(n_cells=8, seed=9), _runs(n_cells=8, seed=10, shift=60.0)
    r = check([(a, b)], APMetric(0.5), n_boot=400)
    assert r["point"] > 0 and r["loo_min"] <= r["point"] <= r["loo_max"]
    assert r["flip_p"] <= 2 / 256 + 1e-12  # only the identity and its mirror image can tie
    base = dict(
        point=0.2,
        pct_lo=0.05,
        pct_hi=0.3,
        bca_lo=0.04,
        bca_hi=0.3,
        loo_min=0.15,
        loo_max=0.25,
        flip_p=0.01,
    )
    assert reading_changes(base) == "no"
    assert "sign-flip" in reading_changes({**base, "flip_p": 0.2})
    assert "BCa crosses 0" in reading_changes({**base, "bca_lo": -0.01})
    assert "under 0.10" in reading_changes({**base, "loo_min": 0.08})


def test_monte_carlo_flips_agree_with_exact():
    a, b = _runs(seed=11), _runs(seed=12, shift=10.0)
    _, exact = sign_flip_p([(a, b)], APMetric(0.5), n_flips=0)
    obs, mc = sign_flip_p([(a, b)], APMetric(0.5), n_flips=4000)
    assert abs(mc - exact) < 0.03  # 4,000 draws: standard error under 0.008
