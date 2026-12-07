"""Tests for the thickness sweep helpers (note 16).

The things I need to trust: the grid really spans 1/20 to 2 in h / lambda_in, every target sits
inside the ground away from the PML, my single-trace cylinder model matches the generator's on an
A1 scene, the scoring counts an abstention as not wrong, and the primary test only looks outside
the pre-registered band.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.data.check_gprmax_fidelity import apex_index
from src.data.generate_gprmax_models import Geometry, Scene, build_input_file, eps_for_reflection
from src.data.run_thickness_sweep import (
    B_PRED,
    Point,
    anchor_point,
    build_points,
    check_inside,
    choose_dx,
    cylinder_in,
    fidelity_row_cfg,
    fractions,
    h_over_lambda_grid,
    lambda_in_m,
    score,
    verdict,
)

CFG = yaml.safe_load(
    (Path(__file__).resolve().parents[1] / "configs" / "thickness_sweep.yaml").read_text()
)


def test_grid_is_log_spaced_1_20_to_2():
    g = h_over_lambda_grid(0.05, 2.0, 12)
    assert g[0] == pytest.approx(0.05) and g[-1] == pytest.approx(2.0)
    ratios = g[1:] / g[:-1]
    assert np.allclose(ratios, ratios[0])
    assert len(g) == 12


def test_lambda_in():
    # 400 MHz in eps 9: 0.75 m / 3.
    assert lambda_in_m(9.0, 400.0) == pytest.approx(0.25, rel=1e-3)


def test_choose_dx():
    ch = [0.002, 0.001, 0.0005]
    assert choose_dx(0.05, ch, 16) == 0.002
    assert choose_dx(0.02, ch, 16) == 0.001
    assert choose_dx(0.01, ch, 16) == 0.0005
    assert choose_dx(0.004, ch, 16) == 0.0005  # floor, fewer than 16 cells


def test_all_points_built_and_inside():
    pts = build_points(CFG)
    assert len(pts) == 2 * 4 * 2 * 12
    for p in pts:
        check_inside(p)
        assert p.h_m == pytest.approx(p.h_over_lambda * p.lambda_in_m)
        assert p.radius_m == pytest.approx(p.h_m / 2)
        assert p.eps_target == pytest.approx(eps_for_reflection(p.host_eps, p.r), abs=1e-4)
        assert p.width_m >= 0.5 and p.ground_m >= 0.3
        # Positions on a 0.5 mm grid, since layered_in writes 4 decimals.
        for v in (p.src_x_m, p.rx_x_m, p.width_m, p.ground_m):
            assert abs(v / 0.0005 - round(v / 0.0005)) < 1e-6
    assert len({p.point_id for p in pts}) == len(pts)


def test_check_inside_rejects_a_target_through_the_bottom():
    p = build_points(CFG)[0]
    bad = Point(**{**p.__dict__, "ground_m": p.top_m + p.h_m})
    with pytest.raises(ValueError):
        check_inside(bad)


def _numbers(line: str) -> list[float]:
    return [float(x) for x in re.findall(r"-?\d+\.?\d*(?:e[+-]?\d+)?", line)]


def test_cylinder_in_matches_generator_on_an_a1_scene():
    """Same physics lines as build_input_file for a 2 mm, whole-mm scene."""
    p = anchor_point(CFG)
    scene = Scene("s", "rm020", p.eps_target, p.r, p.host_name, p.host_eps, p.depth_m,
                  p.radius_m, p.freq_mhz, p.x0_m)
    geo = Geometry(p.width_m, p.ground_m + p.air_m, p.dx_m, p.ground_m, p.ground_m, p.src_x_m,
                   p.rx_x_m, 0.004, 1, p.x0_m, p.ground_m - p.depth_m)
    gcfg = {"antenna": {"time_window_ns": p.time_window_ns},
            "target": {"host_sigma_s_m": 0.005, "target_sigma_s_m": 0.0}}
    gen = {ln.split(":")[0]: _numbers(ln.split(":", 1)[1])
           for ln in build_input_file(scene, geo, gcfg).splitlines() if ln.startswith("#")}
    mine = {ln.split(":")[0]: _numbers(ln.split(":", 1)[1])
            for ln in cylinder_in("t", p, p.eps_target, 0.005, 0.0).splitlines()}
    for key in ("#domain", "#dx_dy_dz", "#time_window", "#hertzian_dipole", "#rx", "#box",
                "#cylinder"):
        assert mine[key] == pytest.approx(gen[key], abs=1e-9), key


def test_cylinder_in_keeps_sub_mm_values():
    p = [q for q in build_points(CFG) if q.dx_m == 0.0005][0]
    text = cylinder_in("t", p, p.eps_target, 0.005, 0.0)
    assert "#dx_dy_dz: 0.0005 0.0005 0.0005" in text
    cyl = _numbers([ln for ln in text.splitlines() if ln.startswith("#cylinder")][0])
    assert cyl[-1] == pytest.approx(p.radius_m, abs=1e-6)


def test_fidelity_row_puts_apex_at_trace_zero_and_top_right():
    p = build_points(CFG)[5]
    row, cfg = fidelity_row_cfg(p, CFG["material"])
    assert apex_index(row) == 0
    assert row["depth_m"] - row["radius_m"] == pytest.approx(p.top_m)
    assert cfg["domain"]["dx_m"] == p.dx_m


def test_score_abstain_is_not_wrong():
    assert score(0.2, 0) == {"decided": False, "correct": False, "wrong": False, "abstain": True}
    assert score(0.2, 1)["correct"] and not score(0.2, 1)["wrong"]
    assert score(-0.1, 1)["wrong"]
    assert score(-0.1, -1)["correct"]


def _row(pid, hol, r, call, host="dry_sand", freq=400.0, k=0):
    return {"point_id": pid, "h_over_lambda": hol, "r": r, "host_name": host, "freq_mhz": freq,
            "h_index": k, **score(r, call)}


def test_verdict_only_scores_outside_the_predicted_band():
    inside = (B_PRED[0] + B_PRED[1]) / 2
    rows = [_row("a", 0.05, 0.2, 1), _row("b", inside, -0.2, 1), _row("c", 1.5, -0.2, 0)]
    v = verdict(rows)
    assert v["pass"] and v["wrong_outside"] == 0 and v["abstain_outside"] == 1
    assert v["empirical_wrong_band"] == [inside, inside]
    rows.append(_row("d", 1.0, 0.1, -1))
    v = verdict(rows)
    assert not v["pass"] and v["wrong_outside_ids"] == ["d"]
    assert v["empirical_wrong_band"] == [inside, 1.0]


def test_fractions():
    rows = [_row("a", 0.05, 0.2, 1, k=0), _row("b", 0.05, -0.2, 0, k=0),
            _row("c", 0.1, -0.2, 1, k=1)]
    f = {r["h_index"]: r for r in fractions(rows, ())}
    assert f[0]["n"] == 2 and f[0]["decided_frac"] == 0.5 and f[0]["correct_frac"] == 0.5
    assert f[1]["wrong"] == 1 and f[1]["correct_frac"] == 0.0
    assert math.isnan(fractions([_row("x", 0.05, 0.2, 0)], ())[0]["correct_of_decided"])
