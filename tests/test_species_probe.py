"""Experiment 11 code checks (section 6), synthetic data only."""
import numpy as np

from src.vision.species_probe import analyse, build_cells, genus_boot


def _table(signal: str, seed=0, n_gen=4):
    """Each genus: species a and b. Both museums hold both species, but A holds mostly a and B
    mostly b at genus level (extra unnamed-species photos). Signal in species or in museum."""
    rng = np.random.default_rng(seed)
    sp, gen, inst = [], [], []
    for g in range(n_gen):
        for s, mu, n in (("a", "A", 12), ("a", "B", 12), ("b", "A", 12), ("b", "B", 12),
                         ("a", "A", 40), ("b", "B", 40)):
            sp += [f"g{g} {s}"] * n
            gen += [f"c|g{g}"] * n
            inst += [mu] * n
    sp, gen, inst = np.array(sp), np.array(gen), np.array(inst)
    groups = np.arange(len(sp))
    base = rng.normal(0, 0.5, (len(sp), 6))
    if signal == "species":
        lab = np.array([s.endswith("a") for s in sp])
    else:
        lab = inst == "A"
    x = base + np.where(lab, 1.0, -1.0)[:, None]
    return x, sp, gen, inst, groups


def test_cells_follow_the_rule():
    _, sp, gen, inst, groups = _table("museum")
    sc, gc = build_cells(sp, gen, inst, groups)
    assert len(sc) == 8 and all(c[2] == 2 for c in sc)
    assert all(len(g[1]) > len(s[1]) for s, g in zip(sc, gc))
    keep = ~((sp == "g0 a") & (inst == "B"))
    sc2, _ = build_cells(sp[keep], gen[keep], inst[keep], groups[keep])
    assert len(sc2) == 7


def test_k_follows_where_the_signal_is():
    r = analyse(*_table("species"), n_boot=100)
    assert r["K_sp"] < 0.3
    r = analyse(*_table("museum"), n_boot=100)
    assert r["K_sp"] > 0.8


def test_genus_boot_constant():
    v, bs = genus_boot(np.full(6, 0.3), np.full(6, 0.6), np.array(list("aabbcc")), n=50)
    assert abs(v - 0.5) < 1e-12 and np.abs(bs - 0.5).max() < 1e-12
