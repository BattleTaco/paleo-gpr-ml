"""A12 code checks and decision rule."""

import pytest

from src.data import exact_cylinder_check as ec


def test_registered_code_checks():
    pytest.importorskip("gprMax")  # the series uses gprMax's own Ricker samples; CI has no gprMax
    c = ec.code_checks()
    assert c["terms_change"] < 1e-6
    assert c["null_max"] < 1e-6
    assert c["reciprocity"] < 1e-6


def row(t, corr, bg, be, dx=1.0):
    return {"dx_mm": dx, "target": t, "corr": corr, "bt_gprmax": bg, "bt_exact": be}


def test_decide():
    rows = []
    for _ in ec.HOSTS:
        rows += [
            row("void", 0.99, "", ""),
            row("rm020", 0.97, 1.8, 1.7),
            row("rm030", 0.96, 2.0, 2.3),
            row("rm030", 0.5, 0.5, 2.0, dx=2.0),
        ]
    v = ec.decide(rows)
    assert v["V1"]["holds"] and v["V2"]["holds"]
    assert not v["V3"]["holds"] and v["V3"]["pass"] == 2
