"""Experiment 09b section 6b: hand-check sampling and decision rules."""
from src.vision.swap_handcheck import decide, draw


def test_draw_excludes_example_and_used_photos():
    qids = [f"q{i:05d}" for i in range(100)]
    pool = [f"p{i}.jpg" for i in range(60)]
    used = {f"p{i}.jpg" for i in range(30)}
    picked, ctrl, orig = draw(qids, pool, used, "q00000")
    assert len(picked) == 30 and "q00000" not in picked
    assert set(ctrl) == set(picked) and set(ctrl.values()) <= {"CA", "CB"}
    assert len(orig) == 20 and not set(orig) & used


def _kinds():
    kind = {f"s{i}": "S" for i in range(30)}
    kind.update({f"c{i}": ("CA" if i % 2 else "CB") for i in range(30)})
    kind.update({f"o{i}": "original" for i in range(20)})
    return kind


def test_rules():
    kind = _kinds()
    r = {i: "natural" for i in kind}
    r.update({f"s{i}": "obvious" for i in range(9)})   # S 0.30
    r.update({f"c{i}": "obvious" for i in range(5)})   # controls 0.167
    r.update({f"o{i}": "obvious" for i in range(2)})
    d = decide(r, kind)
    assert d["H0"] and d["H1"] and d["H2"]
    r["s9"] = "obvious"                                 # S 0.333, gap 0.167
    d = decide(r, kind)
    assert not d["H1"] and not d["H2"]
    r["o2"] = "obvious"                                 # 3 originals: judge not valid
    d = decide(r, kind)
    assert not d["H0"] and d["H1"] is None and d["H2"] is None
