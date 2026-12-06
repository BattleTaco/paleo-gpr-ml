"""Mask screen flag rule."""
from src.vision.mask_screen import flag


def test_flag_rule():
    assert flag("", "0", "0") == "rock_closeup"
    assert flag("nan", "", "0") == "rock_closeup"
    assert flag("0.4", "0.49", "0.3") == "masks_disagree"
    assert flag("0.4", "0.5", "0.3") == "ok"
    assert flag("0.4", "0.98", "0.3") == "ok"
