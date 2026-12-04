"""Tests for the pure readout functions in the gprMax fidelity check.

These run without gprMax. They check that the polarity readout gets the sign right on a known
pulse, including when the pulse is shifted a little, and that the hyperbola fit recovers the
geometry from travel times I build myself.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.data.check_gprmax_fidelity import aligned_corr, fit_hyperbola, spike_sequence
from src.data.forward_model_1d import ricker_wavelet
from src.data.process_gprmax_output import merged_bscan_path

DT = 1e-11  # 10 ps
FREQ = 800.0


def _trace(shift_samples: int = 0, sign: float = 1.0) -> np.ndarray:
    w = ricker_wavelet(FREQ, DT * 1e9, 6.0)
    x = np.zeros(1200)
    start = 300 + shift_samples
    x[start : start + w.size] = sign * w
    return x


def test_aligned_corr_same_and_flipped():
    ref = _trace()
    assert aligned_corr(_trace(), ref, DT, FREQ) > 0.99
    assert aligned_corr(_trace(sign=-1.0), ref, DT, FREQ) < -0.99


def test_aligned_corr_survives_small_shift():
    # A shift of a few samples (well under a quarter period, 31 samples at 800 MHz) must not
    # change the sign.
    ref = _trace()
    assert aligned_corr(_trace(shift_samples=7), ref, DT, FREQ) > 0.9
    assert aligned_corr(_trace(shift_samples=7, sign=-1.0), ref, DT, FREQ) < -0.9


def test_fit_hyperbola_recovers_geometry():
    # Build a B-scan whose first arrivals follow the cylinder travel-time curve exactly.
    row = {
        "trace_step_m": 0.004,
        "src_x0_m": 0.04,
        "rx_x0_m": 0.08,
        "radius_m": 0.05,
        "host_eps": 4.0,
        "depth_m": 0.15,
        "target_x_m": 0.25,
    }
    n_tr, n_s, dt = 96, 2500, 5e-12
    v = 0.299792458 / 2.0
    xs = 0.04 + 0.004 * np.arange(n_tr)
    xr = 0.08 + 0.004 * np.arange(n_tr)
    from src.data.check_gprmax_fidelity import cylinder_path_m

    row["freq_mhz"] = 800.0
    t_ns = cylinder_path_m(xs, xr, 0.25, 0.15, 0.05) / v + 1.0
    w = np.exp(-((((np.arange(n_s) * dt * 1e9)[:, None] - t_ns[None, :]) / 0.15) ** 2))
    fit = fit_hyperbola(w, dt, row)
    assert abs(fit["x0_m"] - 0.25) < 0.002
    assert abs(fit["v_m_per_ns"] / v - 1) < 0.02
    assert abs(fit["zc_m"] - 0.15) < 0.005


def test_spike_sequence_order_and_sign():
    s = np.zeros(1000)
    s[200], s[400], s[600] = 1.0, -0.8, 0.5
    seq = spike_sequence(s, 1e-11, rel=0.25, min_sep_ns=0.6)
    assert [x[0] for x in seq] == ["+", "-", "+"]


def test_merged_path_prefers_h5(tmp_path):
    assert merged_bscan_path(tmp_path, "a").name == "a_merged.h5"
    (tmp_path / "b_merged.out").write_text("")
    assert merged_bscan_path(tmp_path, "b").name == "b_merged.out"
    (tmp_path / "b_merged.h5").write_text("")
    assert merged_bscan_path(tmp_path, "b").name == "b_merged.h5"


def test_schettino_variants_follow_a1():
    from src.data.check_gprmax_fidelity import SCHETTINO_LABELS, SCHETTINO_VARIANTS

    # A1: porous bone is 2.5 (was 2.2), high-eps bone at 9 and 15, each with and without Mn.
    eps = {v[0] for v in SCHETTINO_VARIANTS.values()}
    assert eps == {2.5, 9.0, 15.0}
    for name, (e, _, expected) in SCHETTINO_VARIANTS.items():
        assert expected == ("+ - +" if e < 4.5 else "- + -"), name
        assert name in SCHETTINO_LABELS
        assert "." not in name  # used as a file stem for gprMax


def test_stack_reflectivity_limits():
    from src.data.check_gprmax_fidelity import stack_reflectivity
    from src.data.forward_model_1d import reflection_coefficient

    w = 2 * np.pi * np.linspace(0, 2e9, 101)
    # Zero thickness: the layer is invisible.
    assert np.allclose(stack_reflectivity(w, 4.5, [(15.0, 0.0)]), 0)
    # Lossless stack: |R| <= 1 at every frequency.
    big = stack_reflectivity(w, 4.5, [(15.0, 0.04), (65.0, 0.01)])
    assert np.all(np.abs(big) <= 1 + 1e-12)
    # DC limit of a single slab: the two interfaces cancel.
    assert abs(stack_reflectivity(np.array([0.0]), 4.5, [(9.0, 0.04)])[0]) < 1e-12
    # Thick slab, short pulse: the first arrival is the top coefficient.
    r_top = reflection_coefficient(4.5, 9.0)
    assert r_top < 0


def test_stack_prediction_two_spikes():
    """Impulse 'reference' -> prediction is r_top at the top and the base echo one delay later."""
    from src.data.check_gprmax_fidelity import stack_prediction
    from src.data.forward_model_1d import C_M_PER_NS, reflection_coefficient

    dt, n, i0 = 1e-11, 4000, 500
    ref = np.zeros(n)
    ref[i0] = 1.0
    eps, d = 9.0, 0.30
    pred = stack_prediction(ref, dt, 4.5, [(eps, d)], r_ref=1.0)
    r1 = reflection_coefficient(4.5, eps)
    delay = int(round(2 * d * np.sqrt(eps) / C_M_PER_NS * 1e-9 / dt))
    assert pred[i0] == pytest.approx(r1, abs=0.02)
    # The base echo lands between samples, so compare the band-limited area, not one sample.
    base = pred[i0 + delay - 20 : i0 + delay + 21].sum()
    assert base == pytest.approx(-r1 * (1 - r1**2), abs=0.03)


def _pts(corr_sign_flip=None, amp_skew=1.0):
    """Ideal sweep readout: corr has the sign of r, amp proportional to |r|."""
    pts = {"void": {"r": 0.333, "corr": 1.0, "amp": 3.3}, "null": {"r": 0.0, "corr": 0.1, "amp": 0}}
    for k, r in (("005", 0.05), ("010", 0.10), ("020", 0.20), ("030", 0.30)):
        pts[f"rp{k}"] = {"r": r, "corr": 0.95, "amp": 10 * r * amp_skew}
        pts[f"rm{k}"] = {"r": -r, "corr": -0.95, "amp": 10 * r}
    if corr_sign_flip:
        pts[corr_sign_flip]["corr"] *= -1
    return pts


def test_sweep_verdict_ideal_passes():
    from src.data.check_gprmax_fidelity import sweep_verdict

    v = sweep_verdict(_pts())
    assert v["sign_pass"] and v["pair_pass"]
    assert v["n_gated_signs"] == 6  # +-0.10, +-0.20, +-0.30
    assert v["n_gated_pairs"] == 3
    assert [d["pair"] for d in v["pairs"]] == [
        "rp005/rm005",
        "rp010/rm010",
        "rp020/rm020",
        "rp030/rm030",
    ]


def test_sweep_verdict_ungated_point_does_not_fail():
    from src.data.check_gprmax_fidelity import sweep_verdict

    assert sweep_verdict(_pts(corr_sign_flip="rm005"))["sign_pass"]
    assert not sweep_verdict(_pts(corr_sign_flip="rm010"))["sign_pass"]


def test_sweep_verdict_amp_ratio_window():
    from src.data.check_gprmax_fidelity import sweep_verdict

    assert sweep_verdict(_pts(amp_skew=1.2))["pair_pass"]
    assert not sweep_verdict(_pts(amp_skew=1.3))["pair_pass"]


def test_cylinder_path_exact_cases():
    from src.data.check_gprmax_fidelity import cylinder_path_m

    x = np.linspace(0.0, 0.5, 51)
    # Co-located antennas: the specular point is on the line to the centre, exactly.
    L = cylinder_path_m(x, x, 0.25, 0.15, 0.05)
    assert np.allclose(L, 2 * (np.hypot(x - 0.25, 0.15) - 0.05), atol=1e-6)
    # With offset, the shortcut uses a different closest point for each antenna, so it is a
    # lower bound: the exact single-point path can't be shorter.
    xs, xr = x, x + 0.04
    short = np.hypot(xs - 0.25, 0.15) + np.hypot(xr - 0.25, 0.15) - 0.1
    assert np.all(cylinder_path_m(xs, xr, 0.25, 0.15, 0.05) >= short - 1e-9)


def test_track_arrivals_follows_one_phase_past_a_bigger_later_echo():
    from src.data.check_gprmax_fidelity import track_arrivals

    n_tr, n_s, dt = 61, 3000, 5e-12
    t = np.arange(n_s) * dt * 1e9
    true_rel = 0.002 * (np.arange(n_tr) - 30) ** 2  # ns
    f = 0.8  # GHz
    ricker = lambda tt: (1 - 2 * (np.pi * f * tt) ** 2) * np.exp(-((np.pi * f * tt) ** 2))  # noqa: E731
    top = ricker(t[:, None] - 4.0 - true_rel[None, :])
    base = -2.5 * ricker(t[:, None] - 6.0 - true_rel[None, :])  # opposite sign, 2.5x bigger
    rel, corr, _ = track_arrivals(top + base, dt, 30, 800.0)
    ok = np.isfinite(rel)
    assert ok.sum() == n_tr
    assert np.max(np.abs(rel[ok] - true_rel[ok])) < 0.01


def _ricker_trace(shift_ns=0.0, rot_deg=0.0, f_ghz=0.4, dt=5e-12, n=4000):
    from scipy.signal import hilbert

    t = np.arange(n) * dt * 1e9 - 5.0 - shift_ns
    w = (1 - 2 * (np.pi * f_ghz * t) ** 2) * np.exp(-((np.pi * f_ghz * t) ** 2))
    th = np.deg2rad(rot_deg)
    an = hilbert(w)
    return np.cos(th) * an.real - np.sin(th) * an.imag


@pytest.mark.parametrize("rot", [0.0, 90.0, 180.0, -45.0])
def test_phase_rotation_recovers_constant_rotation(rot):
    from src.data.check_gprmax_fidelity import phase_rotation

    ref = _ricker_trace()
    tr = 0.3 * _ricker_trace(shift_ns=0.2, rot_deg=rot)
    theta, corr = phase_rotation(tr, ref, 5e-12, 400.0)
    d = (theta - rot + 180.0) % 360.0 - 180.0
    assert abs(d) <= 3.0
    assert corr > 0.95


def test_phase_polarity_votes_and_abstains():
    from src.data.check_gprmax_fidelity import phase_polarity

    refs = {"air": _ricker_trace(), "pec": -_ricker_trace()}
    assert phase_polarity(_ricker_trace(rot_deg=20.0), refs, 5e-12, 400.0)["sign"] == 1
    assert phase_polarity(_ricker_trace(rot_deg=170.0), refs, 5e-12, 400.0)["sign"] == -1
    assert phase_polarity(_ricker_trace(rot_deg=90.0), refs, 5e-12, 400.0)["sign"] == 0


@pytest.mark.parametrize(
    "theta,expected",
    [
        (0, 1),
        (90, 1),
        (110, 1),
        (-20, 1),
        (180, -1),
        (-90, -1),
        (-70, -1),
        (160, -1),
        (135, 0),
        (-45, 0),
        (120, 0),
        (-30, 0),
        (-200, -1),
    ],
)
def test_arc_sign(theta, expected):
    from src.data.check_gprmax_fidelity import arc_sign

    assert arc_sign(theta) == expected


def test_gprmax_cmd_backends():
    from src.data.check_gprmax_fidelity import gprmax_cmd

    assert "-opencl" in gprmax_cmd("m.in", "opencl")
    assert "-gpu" in gprmax_cmd("m.in", "cuda")
    cpu = gprmax_cmd("m.in")
    assert "-opencl" not in cpu and "-gpu" not in cpu
    assert cpu[-2:] == ["m.in", "--hide-progress-bars"]


def test_schettino_full_width_twins():
    """Note 17: every finite slab has a twin spanning the whole domain, otherwise identical."""
    from src.data.check_gprmax_fidelity import (
        SCHETTINO_GEOMETRY,
        SCHETTINO_VARIANTS,
        schettino_variant_boxes,
    )

    g = SCHETTINO_GEOMETRY
    boxes = schettino_variant_boxes()
    assert boxes["empty"] == []
    assert boxes["ref_pos"] == [(0.0, g["top"], g["width"], g["ground"], 1.0, 0.0)]
    for name, (eps, on_mn, _) in SCHETTINO_VARIANTS.items():
        finite, full = boxes[name], boxes[f"{name}_fullwidth"]
        assert len(finite) == len(full) == (2 if on_mn else 1)
        for f, w in zip(finite, full):
            assert (f[0], f[2]) == (g["x0"], g["x1"])
            assert (w[0], w[2]) == (0.0, g["width"])
            assert f[1:2] + f[3:] == w[1:2] + w[3:]  # same depths and materials
        assert finite[0][4] == eps
    assert not any(k.endswith("_fullwidth") for k in schettino_variant_boxes(full_width=False))


def test_update_schettino_summary_recomputes_gate():
    from src.data.check_gprmax_fidelity import update_schettino_summary

    old = {
        "gate": {
            "sweep_signs": True,
            "sweep_pairs": True,
            "kinematics_fullspace_3b": True,
            "schettino_vs_1d": True,
            "pass": True,
        },
        "schettino_pass": True,
        "schettino": {"schettino_pass": True},
        "n_cells": 3,
    }
    new = update_schettino_summary(old, {"bone_e9_width_gain": 1.3, "schettino_pass": False})
    assert new["gate"]["schettino_vs_1d"] is False and new["gate"]["pass"] is False
    assert new["schettino"]["bone_e9_width_gain"] == 1.3 and new["n_cells"] == 3
    assert old["gate"]["pass"] is True  # input left alone
    ok = update_schettino_summary(old, {"schettino_pass": True})
    assert ok["gate"]["pass"] is True



def test_first_window_ignores_energy_wrapped_from_a_truncated_record():
    # Full A1 set, limestone eps 29 target: the record ends during a strong late multiple, the
    # Hilbert envelope wrapped it to t = 0, and the pick landed on empty trace at sample 0.
    from src.data.check_gprmax_fidelity import _first_window

    w = ricker_wavelet(FREQ, DT * 1e9, 6.0)  # 601 samples, peak at 300
    x = np.zeros(2000)
    x[:601] = w  # top echo, peak at sample 300
    x[700:1301] = 2.0 * w  # stronger lens-focused base echo
    k = int(601 * 0.4)
    x[-k:] = 2.0 * w[:k]  # a multiple cut off by the end of the record
    a0, a1 = _first_window(x, DT, FREQ)
    assert 150 < a0 < 300 < a1
    assert aligned_corr(x, -x, DT, FREQ) < -0.99
