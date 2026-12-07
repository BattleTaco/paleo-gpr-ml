"""Experiment 13's T1 rule (code check 3)."""

from src.vision.third_backbone import EARLIER, T1_VERDICTS, decide_t1

BASE = {
    "04 P1": "supported",
    "04 P2": "supported",
    "07 M1": "supported",
    "07 M3": "supported",
    "10 M1": "refuted",
    "10 M2": "supported",
    "10b O2": "supported",
    "11 S1": "supported",
}


def earlier():
    return {b: dict(BASE) for b in EARLIER}


def test_all_same_is_supported():
    r = decide_t1(dict(BASE), earlier(), t0=True)
    assert r["verdict"] == "supported"
    assert r["judged_on"] == T1_VERDICTS


def test_one_flip_is_refuted():
    new = dict(BASE, **{"10 M1": "supported"})
    r = decide_t1(new, earlier(), t0=True)
    assert r["verdict"] == "refuted"
    assert r["flips"] == ["10 M1"]


def test_inconclusive_without_flip():
    new = dict(BASE, **{"11 S1": "inconclusive"})
    r = decide_t1(new, earlier(), t0=True)
    assert r["verdict"] == "inconclusive"
    assert r["not_matching"] == ["11 S1"]


def test_failed_guard_drops_the_cutout_verdicts():
    new = dict(BASE, **{"10 M1": "not decided", "10 M2": "not decided"})
    r = decide_t1(new, earlier(), t0=False)
    assert r["verdict"] == "supported"
    assert "10 M1" not in r["judged_on"] and len(r["judged_on"]) == 6
