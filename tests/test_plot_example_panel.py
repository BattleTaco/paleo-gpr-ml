"""Selection rule for paper B figure F3, synthetic data only."""
import numpy as np

from src.vision.plot_example_panel import pick_genus, select


def test_genus_is_the_largest_smaller_museum():
    gen = np.array(["a"] * 5 + ["b"] * 7 + ["c"] * 9)
    inst = np.array(["FMNH"] * 2 + ["YPM"] * 3 + ["FMNH"] * 3 + ["YPM"] * 4 + ["YPM"] * 9)
    assert pick_genus(gen, inst) == "b"


def test_one_photo_per_group_only_ok_and_seeded():
    gen = np.array(["g"] * 12)
    inst = np.array(["FMNH"] * 6 + ["YPM"] * 6)
    groups = np.array([0, 0, 1, 2, 3, 4, 10, 11, 12, 13, 14, 15])
    flags = np.array(["ok"] * 5 + ["rock_closeup"] + ["ok"] * 6)
    g, sel = select(gen, inst, groups, flags, n=4, seed=1)
    assert g == "g"
    assert 5 not in sel["FMNH"] and not ({0, 1} <= set(sel["FMNH"]))
    assert len(sel["FMNH"]) == 4 and len(sel["YPM"]) == 4
    assert select(gen, inst, groups, flags, n=4, seed=1) == (g, sel)
