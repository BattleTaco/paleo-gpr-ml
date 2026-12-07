"""F6 panel labels: only the mismatch note 15 D3 settled is called a wrong hand string."""
from src.data.check_gprmax_fidelity import SCHETTINO_VARIANTS
from src.visualization.plot_f6_fidelity import hand_note


def seq(s: str) -> list:
    return [(x, 0.0, 0.0) for x in s.split()]


def test_match_gives_no_note():
    hand = SCHETTINO_VARIANTS["bone_e9"][2]
    assert hand_note({"bone_e9_sequence": seq(hand)}, "bone_e9") == ""


def test_settled_mismatch_cites_d3():
    note = hand_note({"bone_e15_mn_sequence": seq("- - + -")}, "bone_e15_mn")
    assert "was wrong (D3)" in note


def test_other_mismatch_is_unexplained():
    note = hand_note({"bone_e9_sequence": seq("+ + +")}, "bone_e9")
    assert "unexplained" in note and "D3" not in note


def test_missing_sequence_gives_no_note():
    assert hand_note({}, "bone_e9") == ""
