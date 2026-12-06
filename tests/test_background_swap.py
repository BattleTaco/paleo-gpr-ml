"""Experiment 09 code checks (section 6), synthetic data only."""
import random

import numpy as np

from src.vision.background_swap import (
    analyse_backbone,
    genus_boot,
    inpaint,
    k0_decide,
    paste,
    sample_quads,
    shares,
)


def _scene(bg_value: int, size: int = 200, c=(100, 100), r: int = 30, colour=(200, 40, 40)):
    img = np.full((size, size, 3), bg_value, np.uint8)
    yy, xx = np.mgrid[:size, :size]
    m = (yy - c[0]) ** 2 + (xx - c[1]) ** 2 <= r * r
    img[m] = colour
    return img, m


def test_shares_follow_background_or_fossil():
    # n quadruples; museum A vs B; a probe that reads only the background:
    # S (bg B) -> B, CA (bg A) -> A, CB (bg B) -> B
    n = 40
    one, zero = np.ones(n), np.zeros(n)
    bg = shares(pS_A=zero, pS_B=one, pCA_A=one, pCA_B=zero, pCB_A=zero, pCB_B=one)
    assert bg["background_share"] == 1.0 and bg["fossil_share"] == 0.0
    # a probe that reads only the fossil: S (fossil A) -> A
    fo = shares(pS_A=one, pS_B=zero, pCA_A=one, pCA_B=zero, pCB_A=zero, pCB_B=one)
    assert fo["background_share"] == 0.0 and fo["fossil_share"] == 1.0
    assert bg["control_acc"] == fo["control_acc"] == 1.0


def test_paste_back_onto_own_inpainted_photo_is_close():
    img, m = _scene(230)
    back = paste(inpaint(img, m), m, img, m)
    assert np.abs(back.astype(float) - img.astype(float)).mean() < 5


def test_inpaint_removes_disc_from_plain_backdrop():
    img, m = _scene(230)
    clean = np.full_like(img, 230)
    assert np.abs(inpaint(img, m).astype(float) - clean).mean() < 5


def test_genus_bootstrap_of_constant_is_constant():
    genus = np.repeat(np.array(["g1", "g2", "g3"]), [5, 7, 3])
    ind = {k: np.full(len(genus), v) for k, v in
           {"S_A": 0.4, "S_B": 0.6, "CA_A": 0.9, "CA_B": 0.1, "CB_A": 0.1, "CB_B": 0.9}.items()}
    r = analyse_backbone(ind, genus, n_boot=200)
    for k in ("background_share", "fossil_share"):
        lo, hi = r[k]["ci"]
        assert abs(lo - r[k]["value"]) < 1e-12 and abs(hi - r[k]["value"]) < 1e-12
    assert abs(r["background_share"]["value"] - 0.625) < 1e-12
    assert sum(1 for _ in genus_boot(genus, n=10)) == 10


def test_quadruples_use_held_out_fold_and_four_groups():
    files = np.array([f"f{i}" for i in range(40)])
    inst = np.array(["A"] * 20 + ["B"] * 20)
    groups = np.arange(40)
    fold = np.tile(np.arange(5), 8)
    q = sample_quads(files, inst, groups, fold, set(files), random.Random(9))
    assert q and all(len({groups[i] for i in t[3:]}) == 4 for t in q)
    assert all(fold[i] == t[0] for t in q for i in t[3:])
    assert {(t[1], t[2]) for t in q} == {("A", "B"), ("B", "A")}


def test_k0_gate():
    control = {f"m{i}": i >= 50 for i in range(60)}
    ratings = {f"m{i}": ("good" if i < 36 else "partial") for i in range(60)}
    r = k0_decide(ratings, control)
    assert r["good_share"] == 0.72 and r["controls_caught"] == 10 and r["passes"]
    ratings.update({f"m{i}": "good" for i in range(50, 53)})
    assert not k0_decide(ratings, control)["passes"]  # only 7 of 10 controls caught


def test_09b_pool_is_usable_single_view_and_excludes_09_sample(tmp_path):
    import src.vision.background_swap as bs
    from src.vision.annotate_consensus import write_csv

    (tmp_path / "_seg").mkdir()
    (tmp_path / "_setup").mkdir()
    (tmp_path / "_swap" / "maskcheck").mkdir(parents=True)
    write_csv(tmp_path / "_seg" / "segmentation.csv", ["file", "mask_ok", "mask_fraction"],
              [["a.jpg", "True", 0.3], ["b.jpg", "True", 0.3], ["c.jpg", "False", 0.3],
               ["d.jpg", "True", 0.9], ["e.jpg", "True", 0.3]])
    write_csv(tmp_path / "_setup" / "attributes_08b.csv", ["file", "views"],
              [["a.jpg", "one"], ["b.jpg", "several"], ["c.jpg", "one"], ["d.jpg", "one"],
               ["e.jpg", "one"]])
    write_csv(tmp_path / "_swap" / "maskcheck" / "key.csv", ["id", "file", "control"],
              [["m000", "e.jpg", False]])
    saved = dict(bs.EXP)
    try:
        bs.EXP.update(bs.EXPS["09"])
        assert bs.pool(tmp_path) == {"a.jpg", "b.jpg", "e.jpg"} and not bs.excluded(tmp_path)
        bs.EXP.update(bs.EXPS["09b"])
        assert bs.pool(tmp_path) == {"a.jpg", "e.jpg"}
        assert bs.pool(tmp_path) - bs.excluded(tmp_path) == {"a.jpg"}
    finally:
        bs.EXP.clear()
        bs.EXP.update(saved)


def test_k0b_bar_is_080():
    control = {f"m{i}": i >= 50 for i in range(60)}
    ratings = {f"m{i}": ("good" if i < 39 else "partial") for i in range(60)}
    assert not k0_decide(ratings, control, 0.80)["passes"]  # 0.78
    ratings.update({f"m{i}": "good" for i in range(39, 40)})
    assert k0_decide(ratings, control, 0.80)["passes"]  # 0.80
