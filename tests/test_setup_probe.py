import numpy as np

from src.vision.setup_attributes import consensus, gate, majority, parse_attrs
from src.vision.setup_probe import analyse, cell_weights, p1n_stat


def make(n_gen=8, per=50, museums=("m1", "m2"), d=24, museum_shift=0.0, attr_shift=0.0,
         attr_by_museum=False, seed=0):
    """Genera in their own directions; each (genus, museum) has `per` photos, one group each.
    Attributes: one binary attribute (plus a constant one), either set by museum or random; the
    attribute shows in the embedding through attr_shift (setup the backbone can see)."""
    rng = np.random.default_rng(seed)
    x, gen, inst, att = [], [], [], []
    for g in range(n_gen):
        for mi, m in enumerate(museums):
            v = rng.standard_normal((per, d))
            v[:, g] += 3.0
            v[:, 16 + mi] += museum_shift
            x.append(v)
            gen += [f"c|g{g}"] * per
            inst += [m] * per
            a = (np.full(per, "light" if mi == 0 else "dark") if attr_by_museum
                 else rng.choice(["light", "dark"], per))
            v[np.arange(per), 20 + (a == "dark").astype(int)] += attr_shift
            att += [[b, "yes"] for b in a]
    x = np.concatenate(x)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    groups = np.array([f"s{i}" for i in range(len(gen))])
    return x, np.array(att), np.array(gen), np.array(inst), groups


def test_p1n_is_zero_at_chance_and_one_at_perfect():
    for k in (2, 5):
        inst = np.repeat([f"m{i}" for i in range(k)], 10)
        cells = [("g", np.arange(len(inst)), k)]
        perfect = [[inst.copy()]]
        wrong_cycle = [[np.roll(inst, 10)]]  # every photo named as the next museum
        const = [[np.full(len(inst), "m0")]]
        w = np.ones(len(inst))
        assert p1n_stat(w, inst, cells, perfect) == 1.0
        assert abs(p1n_stat(w, inst, cells, const)) < 1e-12
        assert p1n_stat(w, inst, cells, wrong_cycle) < 0


def test_museum_set_by_one_attribute():
    # the museum is only visible through the attribute, which the embedding also sees
    x, att, gen, inst, groups = make(attr_by_museum=True, attr_shift=2.0)
    r = analyse(x, att, gen, inst, groups, n_boot=200, chunk=100)
    assert r["S1"]["P1n_attr"] > 0.95
    assert r["S2"]["R"] > 0.9
    assert r["S3"]["verdict"] == "not testable"  # no two museums share a profile


def test_museum_offset_independent_of_attributes():
    x, att, gen, inst, groups = make(museum_shift=2.0)
    r = analyse(x, att, gen, inst, groups, n_boot=200, chunk=100)
    assert abs(r["S1"]["P1n_attr"]) < 0.15
    assert r["S3"]["n_cells"] >= 15 and r["S3"]["P1n_matched"] > 0.6


def test_equal_weights_give_zero_gain():
    # every (genus, profile) cell the same size -> all weights 1 -> identical probe
    x, att, gen, inst, groups = make(per=40)
    att[:, 0] = np.tile(np.repeat(["light", "dark"], 20), len(gen) // 40)
    assert np.allclose(cell_weights(gen, np.array(["|".join(a) for a in att])), 1.0)
    r = analyse(x, att, gen, inst, groups, n_boot=200, chunk=100)
    assert r["S4"]["gain"] == 0 and r["S4"]["ci"] == [0.0, 0.0]


def test_cell_weights_equalise_cells_and_keep_genus_total():
    gen = np.array(["a"] * 6 + ["b"] * 2)
    prof = np.array(["p"] * 4 + ["q"] * 2 + ["p", "q"])
    w = cell_weights(gen, prof)
    assert np.isclose(w[:4].sum(), w[4:6].sum()) and np.isclose(w[:6].sum(), 6)
    assert np.allclose(w[6:], 1)


def test_parse_consensus_and_gate():
    a = parse_attrs('```json\n{"background": "Dark", "scale": "yes", "label": "maybe"}\n```')
    assert a["background"] == "dark" and a["scale"] == "yes"
    assert a["label"] == "unknown" and a["fill"] == "unknown"
    assert consensus(["yes", "no", "unknown"], ["yes", "yes", "unknown"]) == [
        "yes", "unknown", "unknown"]
    # hand-worked kappa: 4 photos, A = y y n n, B = y n n n -> po 0.75, pe 0.5, kappa 0.5
    base = {"background": "light", "colour_chart": "no", "label": "no", "fill": "large",
            "views": "one"}
    yn = {"y": "yes", "n": "no"}
    qa = {f"p{i}": {**base, "scale": yn[v]} for i, v in enumerate("yynn")}
    ca = {f"p{i}": {**base, "scale": yn[v]} for i, v in enumerate("ynnn")}
    ref = {"p0": {**base, "scale": "yes"}, "p2": {**base, "scale": "no"}}
    g = gate(qa, ca, ref)
    assert abs(g["scale"]["kappa"] - 0.5) < 1e-12
    assert g["scale"]["ref_agree"] == 1.0 and not g["scale"]["passes"]  # kappa under 0.60


def test_reference_majority_and_unknown_left_out_of_gate():
    base = {"scale": "no", "colour_chart": "no", "label": "no", "fill": "large", "views": "one"}
    p1 = {"a": {**base, "background": "light"}, "b": {**base, "background": "dark"},
          "c": {**base, "background": "light"}}
    p2 = {"a": {**base, "background": "light"}, "b": {**base, "background": "light"},
          "c": {**base, "background": "dark"}}
    p3 = {"b": {**base, "background": "light"}, "c": {**base, "background": "natural"}}
    ref = majority(p1, p2, p3)
    assert [ref[p]["background"] for p in "abc"] == ["light", "light", "unknown"]
    # an unknown reference value is left out of the agreement, not counted as a miss
    g = gate(p1, p1, ref)
    assert g["background"]["ref_n"] == 2 and g["background"]["ref_agree"] == 0.5
