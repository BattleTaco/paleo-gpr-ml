"""A11 geometry and decision rules."""

import numpy as np
import pytest

from src.data import lens_shape_check as ls


@pytest.mark.parametrize("shape", ls.SHAPES)
def test_every_shape_has_its_top_in_place_and_is_h_thick(shape):
    p = ls.place(shape)
    assert p.poly[:, 1].max() == pytest.approx(ls.GROUND - ls.TOP_DEPTH, abs=1e-6)
    assert p.thickness == pytest.approx(ls.H, abs=2e-3)


def test_rows_fill_the_circle():
    boxes = ls.rows(ls.place("circle_box"))
    area = sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in boxes)
    assert area == pytest.approx(np.pi * 0.05**2, rel=0.01)


def test_blobs_are_fixed_by_seed():
    t = np.linspace(0, 2 * np.pi, 7)
    assert np.allclose(ls.blob_radius(1, t), ls.blob_radius(1, t))
    assert not np.allclose(ls.blob_radius(1, t), ls.blob_radius(2, t))


def test_slab_corners_arrive_late():
    assert ls.corner_check() == []


def fake_rows(values: dict) -> list[dict]:
    out = []
    for h in ls.HOSTS:
        for s in ls.SHAPES:
            for t in ("rm020", "rm030"):
                out.append(
                    {"host": h, "shape": s, "target": t, "base_over_top": values.get(s, 1.5)}
                )
    return out


def test_decide_supported():
    v = ls.decide(fake_rows({"slab": 0.7, "ell4": 0.9}))
    assert v["S0"]["passes"] and v["C1"]["passes"]
    assert v["S1"] == "supported" and v["S2_ell4"] == "loses the lens"


def test_decide_partial_and_refuted():
    assert ls.decide(fake_rows({"slab": 0.7, "tall": 0.8}))["S1"] == "partial"
    assert ls.decide(fake_rows({"slab": 0.7, "tall": 0.8, "ell2": 0.9}))["S1"] == "refuted"


def test_failed_guard_leaves_s1_undecided():
    assert ls.decide(fake_rows({}))["S1"] == "not decided"
    assert ls.decide(fake_rows({"slab": 0.7, "circle_box": 2.0}))["S1"] == "not decided"
