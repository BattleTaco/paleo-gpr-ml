"""Experiment 10c code checks 1 to 3 (section 6), synthetic data only. Check 4 runs BiRefNet
and lives outside the test suite."""
import numpy as np

from src.vision.elongation_probe import analyse, e1_verdict, e2_verdict, elongation, pick_component


def _ellipse(a, b, size=400, angle=0.0):
    yy, xx = np.mgrid[:size, :size] - size / 2
    t = np.radians(angle)
    u, v = xx * np.cos(t) + yy * np.sin(t), -xx * np.sin(t) + yy * np.cos(t)
    return (u / a) ** 2 + (v / b) ** 2 <= 1


def test_elongation_values_and_invariance():
    assert abs(elongation(_ellipse(80, 80))) < 0.02
    assert abs(elongation(_ellipse(150, 50)) - np.log(3)) < 0.02
    assert abs(elongation(_ellipse(150, 50, angle=37)) - np.log(3)) < 0.02
    assert abs(elongation(_ellipse(75, 25)) - np.log(3)) < 0.02


def test_component_choice():
    fg = np.zeros((100, 100), bool)
    fg[10:30, 10:30] = True      # the fossil
    fg[60:90, 50:95] = True      # a bigger label
    s = np.zeros_like(fg)
    s[12:28, 12:28] = True
    r = pick_component(fg, s)
    assert r[20, 20] and not r[70, 70]
    s2 = np.zeros_like(fg)
    s2[40:50, 40:50] = True
    assert not pick_component(fg, s2).any()


def _pool(signal: bool, seed=0):
    rng = np.random.default_rng(seed)
    gen, inst = [], []
    for g in ("c|g1", "c|g2"):
        for mu in ("A", "B"):
            gen += [g] * 25
            inst += [mu] * 25
    gen, inst = np.array(gen), np.array(inst)
    e = rng.normal(0, 0.3, len(gen)) + (np.where(inst == "A", 0.8, 0.0) if signal else 0)
    return e, gen, inst, np.arange(len(gen))


def test_one_feature_probe_finds_signal_only_when_there():
    e, gen, inst, groups = _pool(True)
    ok = np.ones(len(e), bool)
    r = analyse(e, e + 0.01, ok, np.ones(len(e)), gen, inst, groups, n_boot=200)
    assert r["E1"]["P1n_S"] > 0.5 and r["E1"]["verdict"] == "supported"
    assert r["E2"]["verdict"] == "supported"
    e, gen, inst, groups = _pool(False)
    r = analyse(e, e, ok, np.ones(len(e)), gen, inst, groups, n_boot=200)
    assert abs(r["E1"]["P1n_S"]) < 0.2


def test_verdict_bars():
    assert e1_verdict(0.10, 0.01) == "supported" and e1_verdict(0.3, 0.0) == "refuted"
    assert e1_verdict(0.05, 0.01) == "inconclusive"
    assert e2_verdict(0.8, 0.51) == "supported" and e2_verdict(0.49, 0.2) == "refuted"
    assert e2_verdict(0.8, 0.5) == "inconclusive"


def test_r0_failure_blocks_e2():
    e, gen, inst, groups = _pool(True)
    ok = np.zeros(len(e), bool)
    r = analyse(e, e, ok, np.zeros(len(e)), gen, inst, groups, n_boot=50)
    assert not r["R0"]["passes"] and r["E2"]["verdict"] == "not decided"
