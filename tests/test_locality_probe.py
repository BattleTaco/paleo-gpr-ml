"""Experiment 12 code checks (section 6), synthetic data only."""
import numpy as np

from src.vision.locality_probe import analyse, build_cells, loc_key, norm


def test_locality_key():
    a = {"country": "United States of America", "stateProvince": "Ohio",
         "county": "Butler County"}
    b = {"country": "United States of America", "stateProvince": "ohio", "county": "Butler"}
    assert loc_key(a) == loc_key(b) == "united states of america|ohio|butler"
    assert loc_key({"country": "USA", "stateProvince": "Ohio"}) == ""
    assert loc_key({"country": "USA", "stateProvince": "Ohio"}, "state") == "usa|ohio"
    assert norm("Kankakee Co.") == "kankakee"


def _table(signal: str, seed=0, n_sp=10):
    """Each species: localities p and q, both museums at both. Museum A collected mostly at p,
    B mostly at q (extra photos). Signal in locality or in museum."""
    rng = np.random.default_rng(seed)
    sp, gen, loc, inst = [], [], [], []
    for s in range(n_sp):
        for lc, mu, n in (("p", "A", 6), ("p", "B", 6), ("q", "A", 6), ("q", "B", 6),
                         ("p", "A", 30), ("q", "B", 30)):
            sp += [f"s{s}"] * n
            gen += [f"g{s}"] * n
            loc += [lc] * n
            inst += [mu] * n
    sp, gen, loc, inst = map(np.array, (sp, gen, loc, inst))
    groups = np.arange(len(sp))
    lab = (loc == "p") if signal == "locality" else (inst == "A")
    x = rng.normal(0, 0.5, (len(sp), 6)) + np.where(lab, 1.0, -1.0)[:, None]
    return x, sp, gen, loc, inst, groups


def test_cells_follow_the_rule():
    _, sp, _, loc, inst, groups = _table("museum")
    lc, pc = build_cells(sp, loc, inst, groups, 5)
    assert len(lc) == 20 and all(c[2] == 2 for c in lc)
    assert all(len(p[1]) > len(c[1]) for c, p in zip(lc, pc))
    keep = ~((sp == "s0") & (loc == "p") & (inst == "B"))
    lc2, _ = build_cells(sp[keep], loc[keep], inst[keep], groups[keep], 5)
    assert len(lc2) == 19
    loc2 = loc.copy()
    loc2[sp == "s0"] = ""
    assert len(build_cells(sp, loc2, inst, groups, 5)[0]) == 18


def test_k_follows_where_the_signal_is():
    r = analyse(*_table("locality"), n_boot=100)
    assert r["K_loc"] < 0.3
    r = analyse(*_table("museum"), n_boot=100)
    assert r["K_loc"] > 0.8
