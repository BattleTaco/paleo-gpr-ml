"""Tests for the H1 statistics, the cell splits and the sign-vs-r figure helpers."""

from __future__ import annotations

import numpy as np
import pytest

from src.models.transfer_stats import (
    ImageResult,
    ap50,
    cluster_bootstrap,
    h1b_mirror_difference,
    h1b_shape,
    hinge_fit,
    paired_difference,
    recall_at_fppi,
    sign_test_one_sided,
    supported,
)

GT = np.array([[10, 10, 30, 30]], float)


def _im(cell, hit=True, score=0.9, fp_score=None, gt=True, idx=0):
    boxes, scores = [], []
    if hit:
        boxes.append([11, 11, 31, 31])
        scores.append(score)
    if fp_score is not None:
        boxes.append([60, 60, 80, 80])
        scores.append(fp_score)
    return ImageResult(
        image_id=f"{cell}_{idx}",
        cell=cell,
        gt=GT if gt else np.zeros((0, 4)),
        boxes=np.array(boxes, float).reshape(-1, 4),
        scores=np.array(scores, float),
    )


def test_ap50_perfect_and_empty():
    ims = [_im(f"c{i}") for i in range(5)]
    assert ap50(ims) == pytest.approx(1.0)
    assert ap50([_im("c0", hit=False)]) == 0.0
    assert np.isnan(ap50([_im("c0", gt=False, hit=False)]))


def test_ap50_ranks_false_positive_above_hits():
    # A false positive scored above every hit costs precision at every recall level.
    ims = [_im(f"c{i}") for i in range(4)] + [_im("c9", hit=False, fp_score=0.99)]
    assert 0.5 < ap50(ims) < 1.0


def test_recall_at_fppi():
    ims = [_im(f"c{i}", fp_score=0.95) for i in range(10)]
    # Every image has an FP above its hit, 0.1 FP/image allows 1 FP: recall stays low.
    assert recall_at_fppi(ims, 0.1) <= 0.2
    assert recall_at_fppi([_im(f"c{i}") for i in range(10)], 0.1) == 1.0


def _runs(hit_frac, n_cells=20, seeds=5, rng_seed=0):
    rng = np.random.default_rng(rng_seed)
    out = []
    for s in range(seeds):
        out.append([_im(f"c{i}", hit=bool(rng.random() < hit_frac), idx=s) for i in range(n_cells)])
    return out


def test_cluster_bootstrap_ci_brackets_point():
    est = cluster_bootstrap(_runs(0.7), n_boot=300)
    assert est.lo <= est.point <= est.hi
    assert 0.5 < est.point < 0.9


def test_paired_difference_detects_real_gap_and_not_a_null_one():
    big = paired_difference(_runs(0.95, rng_seed=1), _runs(0.3, rng_seed=2), n_boot=300)
    assert supported(big)
    same = paired_difference(_runs(0.6, rng_seed=3), _runs(0.6, rng_seed=3), n_boot=300)
    assert same.point == pytest.approx(0.0) and not same.excludes_zero


def test_paired_difference_needs_same_cells():
    with pytest.raises(ValueError):
        paired_difference(_runs(0.5, n_cells=5), _runs(0.5, n_cells=6), n_boot=10)


def _sweep(pos_slope, neg_slope, base=0.5):
    """Detector whose hit rate is base + slope*|r| on each side, same cells everywhere."""
    by_r = {}
    for k, r in enumerate((0.30, 0.20, 0.10, -0.10, -0.20, -0.30)):
        p = base + (pos_slope if r > 0 else neg_slope) * abs(r)
        by_r[r] = _runs(p, n_cells=40, rng_seed=10 + k)
    return by_r


def test_hinge_fit_recovers_slopes():
    rs = np.array([0.3, 0.2, 0.1, -0.1, -0.2, -0.3])
    ys = 0.4 + np.where(rs > 0, 1.5 * rs, 0) + np.where(rs < 0, 0.2 * -rs, 0)
    a, bp, bn = hinge_fit(rs, ys)
    assert (a, bp, bn) == pytest.approx((0.4, 1.5, 0.2))


def test_h1b_sharp_vs_symmetric():
    sharp = h1b_shape(_sweep(1.5, 0.0, base=0.2), n_boot=200)
    assert sharp["sharp"] and sharp["b_pos"] > 0
    sym = h1b_shape(_sweep(1.0, 1.0, base=0.2), n_boot=200)
    assert sym["gradual"] and not sym["sharp"]


def test_h1b_mirror_difference_sign():
    d = h1b_mirror_difference(_sweep(1.5, -1.0, base=0.4), n_boot=200)
    assert d.point > 0.1 and d.lo > 0
    d0 = h1b_mirror_difference(_sweep(0.5, 0.5, base=0.4), n_boot=200)
    assert not supported(d0)


def test_sign_test():
    assert sign_test_one_sided([1, 1, 1, 1, 1]) == (5, 5, pytest.approx(1 / 32))
    k, n, p = sign_test_one_sided([1, -1, 0, 1])
    assert (k, n) == (2, 3) and p == pytest.approx(0.5)


# ---------------------------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------------------------


def _manifest():
    from pathlib import Path

    import yaml

    from src.data.generate_gprmax_models import build_scenes

    cfg = yaml.safe_load(Path("configs/synthetic_a1_full.yaml").read_text())
    return [
        {
            "scene_id": s.scene_id,
            "target_type": s.target_type,
            "r_target": s.r_target,
            "host_name": s.host_name,
            "freq_mhz": s.freq_mhz,
        }
        for s in build_scenes(cfg)
    ]


def test_splits_keep_cells_whole_and_cover_every_condition():
    from src.data.build_synthetic_splits import split_cells, split_rows, summary

    rows = _manifest()
    cs = split_cells(rows, seed=42)
    out = split_rows(rows, cs)
    by_cell = {}
    for r in out:
        by_cell.setdefault(r["scene_id"], set()).add(r["split"])
    assert all(len(v) == 1 for v in by_cell.values())  # all 10 values of a cell together
    s = summary(out)
    for host in ("dry_sand", "limestone"):
        for f in (800.0, 400.0):
            for split in ("train", "val", "test"):
                assert s.get((host, f, split), 0) >= 1, (host, f, split)
        assert s[(host, 800.0, "test")] == 5 and s[(host, 800.0, "train")] == 22
    assert split_cells(rows, seed=42) == cs  # deterministic


def test_folds_cover_every_cell_once_and_balance_strata():
    from collections import Counter

    from src.data.build_synthetic_splits import fold_cells, fold_split

    rows = _manifest()
    folds = fold_cells(rows, k=5, seed=42)
    assert len(folds) == 80 and set(folds.values()) == set(range(5))
    strat = {r["scene_id"]: (r["host_name"], float(r["freq_mhz"])) for r in rows}
    for key in set(strat.values()):
        sizes = Counter(f for c, f in folds.items() if strat[c] == key)
        assert max(sizes.values()) - min(sizes.values()) <= 1, key
        if key[1] == 800.0:
            assert set(sizes.values()) <= {6, 7}
    # every cell is a test cell in exactly one round, never train and test in the same round
    tests = Counter()
    for f in range(5):
        sp = fold_split(folds, f)
        tests.update(c for c, s in sp.items() if s == "test")
        assert {s for s in sp.values()} == {"train", "val", "test"}
    assert set(tests.values()) == {1} and len(tests) == 80
    assert fold_cells(rows, k=5, seed=42) == folds


# ---------------------------------------------------------------------------------------------
# Figure helpers
# ---------------------------------------------------------------------------------------------


def test_physics_series_and_sign_agreement(tmp_path):
    from src.visualization.plot_sign_vs_r import physics_series, plot, sign_agreement

    rows = []
    for cell in range(3):
        for r in (0.3, 0.1, 0.05, 0.0, -0.05, -0.1, -0.3):
            rows.append(
                {
                    "target_type": "x",
                    "freq_mhz": "800",
                    "host": "dry_sand",
                    "r": str(r),
                    "corr_vs_void": str(np.sign(r) * 0.9 + 0.01 * cell),
                }
            )
    rows.append(
        {
            "target_type": "void",
            "freq_mhz": "800",
            "host": "dry_sand",
            "r": "0.33",
            "corr_vs_void": "1",
        }
    )
    s = physics_series(rows)
    assert len(s[(800.0, "dry_sand")]) == 7
    assert sign_agreement(s)[(800.0, "dry_sand")] == 1.0
    out = tmp_path / "f.png"
    plot(s, "y", "t", out)
    assert out.stat().st_size > 0


# --- batched bootstrap (APMetric) must equal the per-draw loop -------------------------------


def _random_runs(n_cells=12, n_seeds=3, seed=0, shift=0.0):
    from src.models.transfer_stats import ImageResult

    rng = np.random.default_rng(seed)
    runs = []
    for _ in range(n_seeds):
        run = []
        for c in range(n_cells):
            gt = np.array([[100.0, 100.0, 200.0, 180.0]])
            nb = rng.integers(0, 5)
            boxes = gt + rng.normal(shift, 25.0, size=(nb, 4))
            run.append(
                ImageResult(
                    f"t{c}",
                    f"cell{c:02d}",
                    gt,
                    boxes,
                    rng.random(nb),
                    gt_pts=np.array([[150.0, 120.0]]),
                )
            )
            nn = rng.integers(0, 3)  # a null image: false positives only
            run.append(
                ImageResult(
                    f"n{c}",
                    f"cell{c:02d}",
                    np.zeros((0, 4)),
                    rng.uniform(0, 400, size=(nn, 4)),
                    rng.random(nn) * 0.6,
                )
            )
        runs.append(run)
    return runs


@pytest.mark.parametrize("thr", [0.5, 0.3, "hit"])
def test_batched_bootstrap_matches_loop(thr):
    from src.models.transfer_stats import (
        APMetric,
        ap50,
        cluster_bootstrap,
        h1b_mirror_difference,
        h1b_shape,
        paired_difference,
    )

    loop = lambda ims: ap50(ims, iou_thr=thr)  # noqa: E731  (old path: one ap50 per draw)
    fast = APMetric(thr)
    a, b = _random_runs(seed=1), _random_runs(seed=2, shift=15.0)
    e1, e2 = cluster_bootstrap(a, loop, n_boot=300), cluster_bootstrap(a, fast, n_boot=300)
    assert np.allclose([e1.point, e1.lo, e1.hi], [e2.point, e2.lo, e2.hi], atol=1e-12)
    p1, p2 = paired_difference(a, b, loop, n_boot=300), paired_difference(a, b, fast, n_boot=300)
    assert np.allclose([p1.point, p1.lo, p1.hi], [p2.point, p2.lo, p2.hi], atol=1e-12)
    by_r = {
        r: _random_runs(seed=10 + i, shift=5.0 * i)
        for i, r in enumerate((0.1, -0.1, 0.2, -0.2, 0.3, -0.3))
    }
    m1 = h1b_mirror_difference(by_r, metric=loop, n_boot=200)
    m2 = h1b_mirror_difference(by_r, metric=fast, n_boot=200)
    assert np.allclose([m1.point, m1.lo, m1.hi], [m2.point, m2.lo, m2.hi], atol=1e-12)
    s1, s2 = h1b_shape(by_r, loop, n_boot=200), h1b_shape(by_r, fast, n_boot=200)
    for k in ("a", "b_pos", "b_neg"):
        assert abs(s1[k] - s2[k]) < 1e-12
    assert np.allclose(s1["b_pos_ci"] + s1["b_neg_ci"], s2["b_pos_ci"] + s2["b_neg_ci"], atol=1e-12)
    assert (s1["sharp"], s1["gradual"]) == (s2["sharp"], s2["gradual"])


def test_batched_ap_handles_no_detections_and_no_gt():
    from src.models.transfer_stats import APMetric, ImageResult

    cells = ["c0", "c1"]
    run = [
        ImageResult("a", "c0", np.array([[0, 0, 10, 10.0]]), np.zeros((0, 4)), np.zeros(0)),
        ImageResult("b", "c1", np.zeros((0, 4)), np.zeros((0, 4)), np.zeros(0)),
    ]
    out = APMetric(0.5).batch(run, cells, np.array([[1.0, 1.0], [0.0, 2.0]]))
    assert out[0] == 0.0 and np.isnan(out[1])


@pytest.mark.parametrize("thr", [0.5, "hit"])
@pytest.mark.parametrize("fppi", [0.1, 0.5])
def test_batched_recall_at_fppi_matches_loop(thr, fppi):
    from src.models.transfer_stats import (
        RecallAtFPPI,
        cluster_bootstrap,
        paired_difference,
        recall_at_fppi,
    )

    loop = lambda ims: recall_at_fppi(ims, fppi=fppi, iou_thr=thr)  # noqa: E731
    fast = RecallAtFPPI(thr, fppi=fppi)
    a, b = _random_runs(seed=3), _random_runs(seed=4, shift=15.0)
    e1, e2 = cluster_bootstrap(a, loop, n_boot=300), cluster_bootstrap(a, fast, n_boot=300)
    assert np.allclose([e1.point, e1.lo, e1.hi], [e2.point, e2.lo, e2.hi], atol=1e-12)
    p1, p2 = paired_difference(a, b, loop, n_boot=300), paired_difference(a, b, fast, n_boot=300)
    assert np.allclose([p1.point, p1.lo, p1.hi], [p2.point, p2.lo, p2.hi], atol=1e-12)


def test_batched_recall_handles_no_detections_and_no_gt():
    from src.models.transfer_stats import ImageResult, RecallAtFPPI

    run = [
        ImageResult("a", "c0", np.array([[0, 0, 10, 10.0]]), np.zeros((0, 4)), np.zeros(0)),
        ImageResult("b", "c1", np.zeros((0, 4)), np.zeros((0, 4)), np.zeros(0)),
    ]
    out = RecallAtFPPI(0.5).batch(run, ["c0", "c1"], np.array([[1.0, 1.0], [0.0, 2.0]]))
    assert out[0] == 0.0 and np.isnan(out[1])
