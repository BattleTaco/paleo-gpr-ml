"""Tests for the gprMax output converter (image and box math).

The HDF5 read runs on the CUDA box against real output, so it is not tested here. The image
normalization and the bounding-box geometry are pure functions, and those are what could be
silently wrong, so I test them on synthetic arrays and a synthetic manifest row.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.data.process_gprmax_output import bbox_yolo, time_gain, to_uint8_image

# A row shaped like what generate_gprmax_models writes (dry_sand, 10 cm deep, 400 MHz, bone).
ROW_BONE = {
    "target_type": "bone",
    "depth_m": "0.1",
    "host_eps": "4.0",
    "trace_step_m": "0.004",
    "n_traces": "96",
    "target_x_m": "0.25",
    "src_x0_m": "0.04",
    "rx_x0_m": "0.08",
    "freq_mhz": "400.0",
    "radius_m": "0.05",
}
DT_S = 4.7e-12
N_SAMPLES = 2553


def _row(**over):
    r = dict(ROW_BONE)
    r.update(over)
    return r


def test_time_gain_boosts_deeper_samples():
    b = np.ones((100, 10))
    g = time_gain(b, power=2.0)
    assert g.shape == b.shape
    assert g[-1].mean() > g[0].mean()  # later (deeper) rows scaled up
    assert g[0].mean() == 0.0  # first sample gain is 0


def test_to_uint8_image_range_and_dtype():
    rng = np.random.default_rng(0)
    b = rng.normal(size=(200, 50))
    img = to_uint8_image(b)
    assert img.dtype == np.uint8
    assert img.shape == b.shape
    assert img.min() >= 0 and img.max() <= 255


def test_to_uint8_image_zeros():
    img = to_uint8_image(np.zeros((10, 10)))
    assert np.all(img == 0)


def test_bbox_null_has_no_box():
    assert bbox_yolo(_row(target_type="null"), N_SAMPLES, DT_S) is None


def test_bbox_bone_is_valid_and_centered():
    box = bbox_yolo(ROW_BONE, N_SAMPLES, DT_S)
    assert box is not None
    cls, cx, cy, w, h = box
    assert cls == 0
    for v in (cx, cy, w, h):
        assert 0.0 <= v <= 1.0
    # Target sits at x=0.25 in a 0.04..~0.46 survey, so the apex is near the middle.
    assert 0.4 < cx < 0.6
    # 10 cm deep target gives a shallow apex, so the box center is in the upper half.
    assert cy < 0.5
    assert w > 0 and h > 0


def test_bbox_deeper_target_lower_in_image():
    shallow = bbox_yolo(_row(depth_m="0.1"), N_SAMPLES, DT_S)
    deep = bbox_yolo(_row(depth_m="0.25"), N_SAMPLES, DT_S)
    assert deep[2] > shallow[2]  # deeper target -> larger cy (further down the image)


def test_bbox_contains_the_top_echo_peak_after_source_delay():
    """Regression (note 15, 2026-12-04): the box ignored gprMax's Ricker delay sqrt(2)/f and
    sat a whole wavelet ahead of the data. The top echo's peak must fall inside the box."""
    for freq, depth, radius, eps in (
        ("400.0", "0.1", "0.05", "4.0"),
        ("800.0", "0.2", "0.04", "8.4"),
    ):
        row = _row(freq_mhz=freq, depth_m=depth, radius_m=radius, host_eps=eps)
        _, _, cy, _, h = bbox_yolo(row, N_SAMPLES, DT_S)
        v = 0.2998 / np.sqrt(float(eps))
        top = float(depth) - float(radius)
        t_peak = 2 * np.hypot(top, 0.02) / v + np.sqrt(2) / (float(freq) * 1e6) * 1e9
        frac = t_peak / (N_SAMPLES * DT_S * 1e9)
        assert cy - h / 2 < frac < cy + h / 2, (freq, depth)


def test_bbox_ignores_target_eps():
    """Every value of a sweep cell must get the same box, or labels would leak eps."""
    a = bbox_yolo(_row(target_type="rp020", eps_target="1.78"), N_SAMPLES, DT_S)
    b = bbox_yolo(_row(target_type="rm030", eps_target="13.8"), N_SAMPLES, DT_S)
    assert a == b


def test_apex_point_sits_inside_the_label_box_and_is_none_for_null():
    from src.data.process_gprmax_output import apex_point

    assert apex_point(_row(target_type="null"), N_SAMPLES, DT_S) is None
    for freq, depth in (("400.0", "0.1"), ("800.0", "0.2")):
        row = _row(freq_mhz=freq, depth_m=depth)
        x, y = apex_point(row, N_SAMPLES, DT_S)
        _, cx, cy, w, h = bbox_yolo(row, N_SAMPLES, DT_S)
        assert cx - w / 2 < x < cx + w / 2 and cy - h / 2 < y < cy + h / 2


def test_envelope_image_is_sign_free():
    import numpy as np

    from src.data.process_gprmax_output import to_envelope_image

    rng = np.random.default_rng(0)
    b = rng.standard_normal((400, 30))
    assert np.array_equal(to_envelope_image(b), to_envelope_image(-b))
    assert to_envelope_image(b).dtype == np.uint8


def test_physics_label_box_reaches_the_target_velocity_base_echo():
    # A6: a dense target's box ends 1.5 periods after its base echo (top + 4R sqrt(eps_t)/c),
    # later than the A3 box; a void's box is shorter than the A3 box; the top edge never moves.
    from src.data.forward_model_1d import C_M_PER_NS
    from src.data.process_gprmax_output import bbox_yolo

    base = dict(ROW_BONE, freq_mhz="800.0", radius_m="0.05", host_eps="8.4", depth_m="0.13")
    n, dt = 2545, 4.717e-12
    dense, void = dict(base, eps_target="28.97"), dict(base, eps_target="1.0", target_type="void")

    def edges(row, labels):
        _, _, cy, _, h = bbox_yolo(row, n, dt, labels=labels)
        return (cy - h / 2) * n * dt * 1e9, (cy + h / 2) * n * dt * 1e9  # ns

    g_top, g_bot = edges(dense, "geometry")
    p_top, p_bot = edges(dense, "physics")
    assert abs(g_top - p_top) < 1e-9
    v = C_M_PER_NS / 8.4**0.5
    hs = (float(base["rx_x0_m"]) - float(base["src_x0_m"])) / 2
    t_base = 2 * ((0.08**2 + hs**2) ** 0.5) / v + 4 * 0.05 * 28.97**0.5 / C_M_PER_NS
    t_base += 2**0.5 / 0.8  # Ricker delay, ns
    assert abs(p_bot - (t_base + 1.5 / 0.8)) < 1e-6  # 1.5 periods past the base echo
    assert p_bot > g_bot
    assert edges(void, "physics")[1] < edges(void, "geometry")[1]
    with pytest.raises(ValueError):
        bbox_yolo(dense, n, dt, labels="other")
