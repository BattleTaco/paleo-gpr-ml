"""End to end check of the H1 analysis on fake out-of-fold predictions with a known answer."""

from __future__ import annotations

import json

import numpy as np

RS = (0.3, 0.2, 0.1, 0.05, 0.0, -0.05, -0.1, -0.2, -0.3)
GT = [[10.0, 10.0, 50.0, 50.0]]
HIT = [11.0, 11.0, 51.0, 51.0]


def _write(root, cond, hit_prob, seeds=2, cells=12, rng_seed=0):
    rng = np.random.default_rng(rng_seed)
    for s in range(seeds):
        d = root / cond / "fold0" / f"seed{s}"
        d.mkdir(parents=True)
        with (d / "predictions.jsonl").open("w") as fh:
            for host in ("dry_sand", "limestone"):
                for c in range(cells):
                    cell = f"{host}_c{c}"
                    for tt, r in [("void", 0.4)] + [(f"r{r:+.2f}", r) for r in RS]:
                        null = tt != "void" and r == 0.0
                        hit = (not null) and rng.random() < hit_prob(r if tt != "void" else 1.0)
                        rec = {"stem": f"{cell}_{tt}", "cell": cell,
                               "target_type": "null" if null else tt, "r": r, "host": host,
                               "freq_mhz": 800.0, "gt": [] if null else GT,
                               "boxes": [HIT] if hit else [], "scores": [0.9] if hit else []}
                        fh.write(json.dumps(rec) + "\n")


def test_polarity_world_supports_h1(tmp_path):
    from src.models.analyze_transfer import analyze

    # Void-trained: finds r > 0 well, r < 0 almost never. Ceiling and flip-augmented find both.
    _write(tmp_path, "void", lambda r: 0.95 if r > 0 else 0.05, rng_seed=1)
    _write(tmp_path, "rm020", lambda r: 0.95, rng_seed=2)
    _write(tmp_path, "void_flip", lambda r: 0.9, rng_seed=3)
    res = analyze(tmp_path, n_boot=100)
    assert res["H1a_verdict"] == "supported"
    assert res["H1b_D_verdict"] == "supported"
    assert res["H1c_recovery_verdict"] == "supported"
    assert res["iou"]["0.5"]["H1b_shape_dry_sand"]["sharp"]


def test_contrast_world_refutes_h1b(tmp_path):
    from src.models.analyze_transfer import analyze

    # Detection depends on |r| only: symmetric, so no polarity effect.
    _write(tmp_path, "void", lambda r: min(0.95, 0.3 + 2 * abs(r)), rng_seed=4)
    res = analyze(tmp_path, n_boot=100)
    assert res["iou"]["0.5"]["H1b_D"]["supported"] is False
