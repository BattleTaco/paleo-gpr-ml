"""Tests for the A8 digitizer: label-box detection, axis round trips, the sign test."""

from __future__ import annotations

import numpy as np

from src.models.a8_real_anchor import (
    col_of_dist_m,
    label_boxes,
    row_of_time_ns,
    sign_test_one_sided,
    time_ns_of_row,
)

DEPTH = {
    "panel_px": [100, 50, 600, 800],
    "axis": "depth",
    "z0_px": 60,
    "depth_px_per_m": 1500.0,
    "v_m_per_ns": 0.1,
    "dist0_px": 110,
    "dist0_m": 2.0,
    "dist_px_per_m": 300.0,
}
TIME = {"panel_px": [0, 20, 500, 600], "axis": "time", "t0_px": 25, "time_px_per_ns": 11.5}


def test_time_axis_round_trip_both_kinds():
    t = np.array([0.0, 3.3, 9.6])
    for crop in (DEPTH, TIME):
        np.testing.assert_allclose(time_ns_of_row(crop, row_of_time_ns(crop, t)), t, atol=1e-9)


def test_depth_axis_uses_twice_depth_over_velocity():
    # 0.19 m at 0.1 m/ns is 3.8 ns two-way
    row = row_of_time_ns(DEPTH, np.array([3.8]))[0]
    z = (row + DEPTH["panel_px"][1] + 4 - DEPTH["z0_px"]) / DEPTH["depth_px_per_m"]
    assert np.isclose(z, 0.19)


def test_distance_axis():
    col = col_of_dist_m(DEPTH, np.array([2.5]))[0]
    assert np.isclose(col + DEPTH["panel_px"][0] + 4, 110 + 0.5 * 300)


def test_label_box_found_and_nothing_else():
    rng = np.random.default_rng(0)
    img = np.repeat(rng.integers(40, 215, (200, 400))[..., None], 3, axis=2).astype(float)
    img[50:80, 100:300] = 255  # a text box
    img[60:70, 120:280:7] = 0  # "text" strokes inside it
    m = label_boxes(img)
    assert m[50:80, 100:300].mean() > 0.95
    assert m[120:, :].mean() == 0


def test_sign_test():
    assert sign_test_one_sided(5, 5) == 1 / 32
    assert sign_test_one_sided(0, 5) == 1.0
    assert np.isclose(sign_test_one_sided(3, 5), 0.5)
