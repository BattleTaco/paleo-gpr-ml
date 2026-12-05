import numpy as np

from src.vision.genus_probe import analyse, eligible, m2_verdict, m4_verdict


def make(cells, d=16, museum_shift=0.0, seed=0):
    """cells: {(class, genus, museum): n photos}, one photo per specimen group. Genus lives in
    its own direction; museum_shift adds a per-museum offset shared by every genus."""
    rng = np.random.default_rng(seed)
    gens = sorted({g for _, g, _ in cells})
    mus = sorted({m for _, _, m in cells})
    cls, gen, inst, x = [], [], [], []
    for (c, g, m), n in cells.items():
        v = rng.standard_normal((n, d))
        v[:, gens.index(g)] += 3.0
        v[:, 8 + mus.index(m)] += museum_shift
        x.append(v)
        cls += [c] * n
        gen += [g] * n
        inst += [m] * n
    x = np.concatenate(x)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    groups = np.array([f"g{i}" for i in range(len(gen))])
    return x, np.array(cls), np.array(gen), np.array(inst), groups


def test_museum_signal_only_in_genus_mix():
    # each museum holds both genera of a class, in very different amounts, and photographs them
    # identically: museum is readable within class (via genus) but not within genus
    cells = {("A", "a1", "m1"): 90, ("A", "a1", "m2"): 25, ("A", "a2", "m1"): 25,
             ("A", "a2", "m2"): 90, ("B", "b1", "m1"): 90, ("B", "b1", "m2"): 25,
             ("B", "b2", "m1"): 25, ("B", "b2", "m2"): 90}
    r = analyse(*make(cells), n_boot=200, chunk=100)
    assert r["M1"]["P1_genus"] < 0.08
    assert r["M2"]["diff"] > 0.15


def test_per_museum_offset_shows_within_genus_too():
    cells = {(c, g, m): 40 for c, g in (("A", "a1"), ("A", "a2"), ("B", "b1"), ("B", "b2"))
             for m in ("m1", "m2", "m3")}
    r = analyse(*make(cells, museum_shift=1.5), n_boot=200, chunk=100)
    assert r["M1"]["P1_genus"] > 0.3
    assert abs(r["M2"]["diff"]) < 0.06


def test_m2_ci_is_exactly_zero_when_genus_and_class_cells_coincide():
    # one genus per class: the class cells and genus cells hold identical photos
    cells = {(c, g, m): 30 for c, g in (("A", "a1"), ("B", "b1"), ("C", "c1"))
             for m in ("m1", "m2", "m3")}
    r = analyse(*make(cells, museum_shift=1.0), n_boot=200, chunk=100)
    assert r["M2"]["diff"] == 0 and r["M2"]["ci"] == [0.0, 0.0]


def test_eligibility_needs_20_groups_and_two_museums():
    gen = np.array(["g1"] * 45 + ["g2"] * 45)
    inst = np.array(["m1"] * 25 + ["m2"] * 20 + ["m1"] * 25 + ["m2"] * 20)
    groups = np.array([f"s{i}" for i in range(90)])
    groups[25:45] = "same"  # g1 at m2 is one specimen group: not eligible, so g1 drops
    keep = eligible(gen, inst, groups)
    assert not keep[:45].any() and keep[45:].all()


def test_verdicts():
    assert m2_verdict(0.12, 0.01) == "supported"
    assert m2_verdict(0.06, 0.01) == "inconclusive"
    assert m2_verdict(0.02, 0.01) == "refuted"
    assert m2_verdict(0.12, -0.01) == "refuted"
    a = {"M1": {"verdict": "supported"}, "M3": {"verdict": "supported"}}
    b = {"M1": {"verdict": "supported"}, "M3": {"verdict": "inconclusive"}}
    assert m4_verdict(a, a) == "supported" and m4_verdict(a, b) == "refuted"


def test_museum_not_held_out_still_trains_a_out():
    # m4 has one eligible genus, so it isn't held out; a1 lives only at m1 and m4, so a1 at m1 is
    # scorable only if m4 stays in the training set when m1 is held out
    cells = {(c, g, m): 30 for c, g in (("A", "a2"), ("B", "b1"), ("B", "b2"))
             for m in ("m1", "m2", "m3")}
    cells[("A", "a1", "m1")] = 30
    cells[("A", "a1", "m4")] = 30
    x, cls, gen, inst, groups = make(cells, museum_shift=1.0)
    r = analyse(x, cls, gen, inst, groups, n_boot=200, chunk=100)
    assert r["museums_held_out"] == ["m1", "m2", "m3"]
    assert r["M3"]["held_out_photos"] == 300
    assert r["M3"]["scored_photos_out"] == 300
