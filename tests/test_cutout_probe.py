"""Experiment 10 code checks (section 6), synthetic data only."""
import numpy as np

from src.vision.cutout_probe import analyse_views, make_views, ratio_boot


def _scene(size=120, r=25):
    rng = np.random.default_rng(0)
    img = rng.integers(0, 200, (size, size, 3)).astype(np.uint8)
    yy, xx = np.mgrid[:size, :size]
    m = (yy - 60) ** 2 + (xx - 60) ** 2 <= r * r
    return img, m


def test_views_keep_and_blank_the_right_pixels():
    img, m = _scene()
    v = make_views(img, m)
    assert (v["C"][m] == img[m]).all() and (v["C"][~m] == 255).all()
    assert (v["B"][m] == 255).all()
    far = np.ones_like(m)
    far[30:91, 30:91] = False  # outside the dilated disc
    assert (v["B"][far] == img[far]).all()
    assert (v["F"] == img).all()
    # check 2: the decision views keep the photo's size
    assert v["F"].shape == v["C"].shape == v["B"].shape == img.shape
    assert v["Ccrop"].shape[0] == v["Ccrop"].shape[1]


def _synthetic(signal_in: str, seed: int = 1):
    """2 genera x 2 museums x 25 groups. Museum signal in backdrop dims or object dims; genus
    signal in object dims. Views keep or replace those dims with noise."""
    rng = np.random.default_rng(seed)
    gen, inst = [], []
    for g in ("c|g1", "c|g2"):
        for mu in ("A", "B"):
            gen += [g] * 25
            inst += [mu] * 25
    gen, inst = np.array(gen), np.array(inst)
    groups = np.arange(len(gen))
    cls = np.array(["c"] * len(gen))
    mus = np.where(inst == "A", 1.0, -1.0)[:, None] * np.ones((1, 4))
    gns = np.where(gen == "c|g1", 1.0, -1.0)[:, None] * np.ones((1, 4))
    noise = lambda: rng.normal(0, 0.6, (len(gen), 4))  # noqa: E731
    obj = gns + noise() + (mus if signal_in == "object" else 0)
    back = (mus if signal_in == "backdrop" else 0) + noise()
    xs = {"F": np.hstack([obj, back]), "C": np.hstack([obj, noise()]),
          "B": np.hstack([noise(), back])}
    return xs, gen, cls, inst, groups


def test_retained_shares_follow_where_the_signal_is():
    r = analyse_views(*_synthetic("backdrop"), n_boot=50, chunk=50)
    assert r["R"]["C"]["value"] < 0.2 and r["R"]["B"]["value"] > 0.8
    assert r["genus"]["passes"]  # cutouts keep the genus
    r = analyse_views(*_synthetic("object"), n_boot=50, chunk=50)
    assert r["R"]["C"]["value"] > 0.8 and r["R"]["B"]["value"] < 0.2


def test_genus_bootstrap_of_constant_is_constant():
    v, bs = ratio_boot(np.full(7, 0.3), np.full(7, 0.6), n=200)
    assert abs(v - 0.5) < 1e-12 and np.abs(bs - 0.5).max() < 1e-12
