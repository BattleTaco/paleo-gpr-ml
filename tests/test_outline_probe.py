"""Experiment 10b code checks (section 6), synthetic data only."""
import numpy as np
from PIL import Image

from src.vision.outline_probe import (
    ellipse,
    grabcut,
    high_verdict,
    hull,
    iou,
    low_verdict,
    raggedness,
    save_view,
    smooth,
)


def _disc(size=200, r=60, jag=0.0, seed=0):
    yy, xx = np.mgrid[:size, :size]
    ang = np.arctan2(yy - size / 2, xx - size / 2)
    rad = np.hypot(yy - size / 2, xx - size / 2)
    rng = np.random.default_rng(seed)
    wobble = jag * r * np.interp(ang, np.linspace(-np.pi, np.pi, 181), rng.uniform(-1, 1, 181))
    return rad <= r + wobble


def test_smooth_keeps_clean_disc_and_smooths_jagged_one():
    d = _disc()
    assert iou(smooth(d), d) > 0.97
    j = _disc(jag=0.15)
    before, after = raggedness(j) - 1, raggedness(smooth(j)) - 1
    assert after < before / 2


def test_hull_and_ellipse():
    L = np.zeros((100, 100), bool)
    L[10:90, 10:30] = True
    L[70:90, 10:90] = True
    h = hull(L)
    assert (h | L).sum() == h.sum() and h.sum() > L.sum()
    yy, xx = np.mgrid[:200, :200]
    e = ((yy - 100) / 30.0) ** 2 + ((xx - 100) / 70.0) ** 2 <= 1
    assert iou(ellipse(e), e) > 0.95


def test_grabcut_recovers_object_on_plain_backdrop():
    rng = np.random.default_rng(3)
    img = np.full((200, 200, 3), 235, np.uint8) + rng.integers(0, 8, (200, 200, 3)).astype(np.uint8)
    m = _disc(r=50)
    img[m] = rng.integers(60, 120, (m.sum(), 3)).astype(np.uint8)
    assert iou(grabcut(img, m), m) > 0.90


def test_grabcut_survives_a_box_that_fills_the_frame():
    rng = np.random.default_rng(4)
    img = rng.integers(0, 255, (80, 80, 3)).astype(np.uint8)
    m = np.zeros((80, 80), bool)
    m[1:79, 0:80] = True
    g = grabcut(img, m)
    assert g.shape == m.shape and g.dtype == bool


def test_views_are_square_black_on_white(tmp_path):
    d = _disc(size=120, r=30)
    save_view(d, tmp_path / "v.jpg")
    a = np.array(Image.open(tmp_path / "v.jpg"))
    assert a.shape[0] == a.shape[1] and a.shape[2] == 3
    assert a[0, 0].min() > 240 and a[a.shape[0] // 2, a.shape[1] // 2].max() < 15


def test_verdict_bars():
    assert low_verdict(0.5, 0.79) == "supported" and low_verdict(0.5, 0.8) == "inconclusive"
    assert low_verdict(0.8, 0.9) == "refuted"
    assert high_verdict(0.8, 0.51) == "supported" and high_verdict(0.8, 0.5) == "inconclusive"
    assert high_verdict(0.49, 0.3) == "refuted"
