import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

from src.vision.museum_erasure import (
    fit_random,
    l1_verdict,
    l2_verdict,
    l3_verdict,
    museum_eraser,
    within_class,
)


def synthetic(seed=0, n=1200, d=40):
    """Class lives in dims 0-2, museum (within class) in dims 3-4, the rest is noise."""
    rng = np.random.default_rng(seed)
    y = rng.choice(np.array(["a", "b", "c"]), n)
    inst = rng.choice(np.array(["m1", "m2", "m3"]), n)
    x = rng.standard_normal((n, d))
    for k, c in enumerate("abc"):
        x[y == c, k] += 3.0
    for k, m in enumerate(["m1", "m2"]):
        x[inst == m, 3 + k] += 2.5
    return x, y, inst


def _fit_score(x, lab, tr, te):
    p = LogisticRegression(max_iter=2000).fit(x[tr], lab[tr]).predict(x[te])
    return balanced_accuracy_score(lab[te], p)


def test_cross_covariance_is_zero_after_erasure():
    x, y, inst = synthetic()
    er = museum_eraser(x, y, inst)
    xc, z = within_class(er(x), y, inst)
    before = np.abs(within_class(x, y, inst)[0].T @ z).max()
    assert np.abs(xc.T @ z).max() < 1e-8 * before


def test_erasure_removes_museum_and_keeps_class():
    x, y, inst = synthetic()
    tr, te = np.arange(800), np.arange(800, 1200)
    er = museum_eraser(x[tr], y[tr], inst[tr])
    assert _fit_score(x, inst, tr, te) > 0.6
    assert _fit_score(er(x), inst, tr, te) < 0.40  # chance is 1/3
    assert _fit_score(er(x), y, tr, te) > 0.9


def test_eraser_is_idempotent():
    x, y, inst = synthetic()
    er = museum_eraser(x, y, inst)
    assert np.allclose(er(er(x)), er(x), atol=1e-8)


def test_random_eraser_has_requested_rank():
    x, y, inst = synthetic()
    xc, _ = within_class(x, y, inst)
    er = fit_random(xc, 4, x.mean(0), seed=0)
    assert np.linalg.matrix_rank(er.e, tol=1e-8) == 4
    assert np.allclose(er(er(x)), er(x), atol=1e-8)


def test_leace_rank_is_cells_minus_classes():
    x, y, inst = synthetic()
    assert museum_eraser(x, y, inst).rank == 9 - 3


def test_verdicts():
    assert l1_verdict(0.05) == "supported"
    assert l1_verdict(0.15) == "inconclusive"
    assert l1_verdict(0.25) == "refuted"
    assert l2_verdict(0.05, 0.01, 0.03) == "supported"
    assert l2_verdict(0.05, 0.01, 0.01) == "inconclusive"  # not enough over random
    assert l2_verdict(0.05, -0.01, 0.03) == "refuted"
    assert l2_verdict(0.005, 0.001, 0.03) == "refuted"
    assert l3_verdict([0.02, 0.01]) == "supported"
    assert l3_verdict([0.02, -0.01]) == "refuted"


def test_load_frozen_rejects_changed_metadata(tmp_path, monkeypatch):
    import hashlib

    import pytest

    import src.vision.museum_erasure as me

    x = np.eye(3, dtype=np.float32)
    monkeypatch.setitem(me.FROZEN, "fake", hashlib.sha256(x.tobytes()).hexdigest())
    (tmp_path / "_groups").mkdir()
    (tmp_path / "_emb").mkdir()
    (tmp_path / "_groups" / "groups.csv").write_text(
        "file,group,group_size,label,institution,md5,use\n"
        "a.jpg,g0,1,A,M1,x,True\nb.jpg,g1,1,A,M2,x,True\nc.jpg,g2,1,B,M1,x,True\n",
        encoding="utf-8")
    fields = dict(files=np.array(["a.jpg", "b.jpg", "c.jpg"]), labels=np.array(["A", "A", "B"]),
                  institutions=np.array(["M1", "M2", "M1"]), groups=np.array(["g0", "g1", "g2"]))
    np.savez(tmp_path / "_emb" / "fake_full_probe.npz", x=x, **fields)
    assert me.load_frozen(tmp_path, "fake")[0].shape == (3, 3)
    np.savez(tmp_path / "_emb" / "fake_full_probe.npz", x=x,
             **{**fields, "groups": np.array(["g0", "g0", "g2"])})
    with pytest.raises(AssertionError, match="groups"):
        me.load_frozen(tmp_path, "fake")
