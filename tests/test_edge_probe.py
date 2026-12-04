import numpy as np
from PIL import Image

from src.vision.blank_views import GREY, band_box, blank
from src.vision.edge_probe import e2_verdict, e4_verdict, p1_cells


def test_band_box_is_15_percent():
    assert band_box(1000, 600) == (150, 90, 850, 510)


def test_center_and_ring_split_the_photo():
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (100, 200, 3), np.uint8))
    full, c, r = (np.array(blank(img, v)) for v in ("full", "center", "ring"))
    inner = np.zeros((100, 200), bool)
    inner[15:85, 30:170] = True
    assert (c[inner] == full[inner]).all() and (c[~inner] == GREY).all()
    assert (r[~inner] == full[~inner]).all() and (r[inner] == GREY).all()
    assert np.array_equal(full, np.array(img))


def test_e2_verdict_bars_and_guard():
    assert e2_verdict(0.05, 0.01, 0.0) == "supported"
    assert e2_verdict(0.05, -0.01, 0.0) == "refuted"
    assert e2_verdict(0.005, 0.001, 0.0) == "refuted"
    assert e2_verdict(0.02, 0.005, 0.0) == "inconclusive"
    # a big drop does not count if A_out fell by more than 0.02
    assert e2_verdict(0.10, 0.05, -0.03) == "not interpretable"
    assert e2_verdict(0.10, 0.05, -0.02) == "supported"


def test_e4_needs_same_sign():
    assert e4_verdict([0.04, 0.01]) == "supported"
    assert e4_verdict([-0.01, -0.02]) == "supported"
    assert e4_verdict([0.04, -0.01]) == "refuted"


def test_p1_cells_use_museums_with_20_photos():
    y = np.array(["a"] * 45 + ["b"] * 30)
    inst = np.array(["m1"] * 20 + ["m2"] * 20 + ["m3"] * 5 + ["m1"] * 30)
    cells = p1_cells(y, inst)
    assert len(cells) == 1 and cells[0][0] == "a" and cells[0][2] == 2
    assert len(cells[0][1]) == 40
