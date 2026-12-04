"""Tests for the pure readout functions in the gprMax fidelity check.

These run without gprMax. They check that the polarity readout gets the sign right on a known
pulse, including when the pulse is shifted a little, and that the hyperbola fit recovers the
geometry from travel times I build myself.
"""

from __future__ import annotations

import numpy as np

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
    t_ns = (np.hypot(xs - 0.25, 0.15) + np.hypot(xr - 0.25, 0.15) - 0.1) / v + 1.0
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
