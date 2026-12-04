import numpy as np
from sklearn.metrics import balanced_accuracy_score

from src.vision.shortcut_probe import a_out_from, balanced_acc, group_weights, verdict


def test_balanced_acc_matches_sklearn_with_unit_weights():
    rng = np.random.default_rng(0)
    y = rng.choice(np.array(["a", "b", "c"]), 200)
    p = np.where(rng.random(200) < 0.7, y, rng.choice(np.array(["a", "b", "c"]), 200))
    assert np.isclose(balanced_acc(np.ones(200), y, p == y), balanced_accuracy_score(y, p))


def test_balanced_acc_weights_count_rows():
    y = np.array(["a", "a", "b"])
    correct = np.array([True, False, True])
    # row 0 drawn twice, row 1 once: class a recall 2/3, class b 1
    assert np.isclose(balanced_acc(np.array([2.0, 1, 1]), y, correct), (2 / 3 + 1) / 2)
    # a class with zero weight drops out of the mean
    assert np.isclose(balanced_acc(np.array([0.0, 0, 3]), y, correct), 1.0)


def test_balanced_acc_restricted_classes():
    y = np.array(["a", "b", "c"])
    correct = np.array([True, False, False])
    assert np.isclose(balanced_acc(np.ones(3), y, correct, classes=np.array(["a", "b"])), 0.5)


def test_group_weights_keep_groups_and_strata():
    strata = np.array(["m1"] * 5 + ["m2"] * 3)
    groups = np.array(["g1", "g1", "g2", "g3", "g3", "g4", "g5", "g6"])
    w = group_weights(np.random.default_rng(1), 500, strata, groups)
    # photos of one group always share a weight
    assert (w[:, 0] == w[:, 1]).all() and (w[:, 3] == w[:, 4]).all()
    # each stratum draws as many groups as it has: m1 has 3 groups, m2 has 3
    m1_groups = w[:, [0, 2, 3]].sum(axis=1)
    m2_groups = w[:, 5:].sum(axis=1)
    assert (m1_groups == 3).all() and (m2_groups == 3).all()


def test_a_out_weights_by_scored_photos():
    y = np.array(["a", "a", "a", "b"])
    inst = np.array(["m1", "m1", "m1", "m2"])
    correct = np.array([True, True, False, True])
    scored = np.array([True, True, True, True])
    a, per = a_out_from(np.ones(4), y, inst, correct, scored, ["m1", "m2"])
    assert np.isclose(per["m1"], 2 / 3) and np.isclose(per["m2"], 1.0)
    assert np.isclose(a, (2 / 3 * 3 + 1.0 * 1) / 4)


def test_verdict_bars():
    assert verdict(0.06, 0.01, 0.05, 0.02) == "supported"
    assert verdict(0.06, -0.01, 0.05, 0.02) == "refuted"  # CI includes 0
    assert verdict(0.01, 0.005, 0.05, 0.02) == "refuted"  # under the refute bar
    assert verdict(0.03, 0.01, 0.05, 0.02) == "inconclusive"
