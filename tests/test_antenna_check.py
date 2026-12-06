"""Tests for the A7 antenna check: geometry bookkeeping and the readout rules."""

from __future__ import annotations

import numpy as np
import pytest

from src.data.antenna_check import MARGIN, Cell, bscan_offsets
from src.models.antenna_readout import envelope, first_peak, geometric_top_ns, window_max

gprmax = pytest.importorskip("gprMax")


def _cell(target="rm030", eps=28.97):
    return Cell("limestone", 8.4, 0.13, 0.05, target, eps)


def test_bscan_offsets_symmetric_about_apex():
    offs = bscan_offsets(32, 0.012)
    assert offs.size == 32
    np.testing.assert_allclose(offs, -offs[::-1])
    assert np.isclose(offs[-1] - offs[0], 31 * 0.012)


@pytest.mark.parametrize("kind", ["gssi1500", "mala1200", "dipole1500"])
@pytest.mark.parametrize("x_off", [-0.186, 0.0, 0.1])
def test_scene_puts_antenna_midpoint_at_offset(kind, x_off):
    from src.data.antenna_check import build_scene, offsets

    scene = build_scene(_cell(), kind, x_off, "t")
    objs = [o for v in vars(scene).values() if isinstance(v, list) for o in v]
    tx = rx = cyl = None
    for o in objs:
        name = type(o).__name__
        if name in ("VoltageSource", "HertzianDipole"):
            tx = o.kwargs["p1"][0]
        elif name == "Rx":
            rx = o.kwargs["p1"][0]
        elif name == "Cylinder" and o.kwargs.get("material_id") == "target":
            cyl = o.kwargs["p1"][0]
    assert None not in (tx, rx, cyl)
    assert np.isclose((tx + rx) / 2 - cyl, x_off, atol=1e-9)
    assert np.isclose(abs(rx - tx), offsets(kind)["sep"])
    assert np.isclose(cyl, MARGIN + max(0.0, -x_off))


def test_first_peak_takes_the_top_not_the_brighter_base():
    t = np.arange(4000) * 1e-3  # ns

    def wav(t0, a):
        return a * np.exp(-(((t - t0) / 0.1) ** 2)) * np.cos(2 * np.pi * 1.5 * (t - t0))

    trace = wav(1.0, -0.6) + wav(2.5, 1.0)  # base echo brighter than the top
    env = envelope(trace)
    assert abs(t[first_peak(env)] - 1.0) < 0.05
    a, tm = window_max(env, t, 2.5, 0.3)
    assert abs(tm - 2.5) < 0.05 and a > env[first_peak(env)]


def test_geometric_top_time():
    # 2 x sqrt(0.13^2 + 0.0295^2) x sqrt(8.4) / 0.29979 = 2.5775 ns
    assert np.isclose(geometric_top_ns(_cell(), 0.059), 2.5775, atol=1e-3)
