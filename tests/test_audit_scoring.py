from src.vision.audit_photo_type import gate_scores


def _filt(keep: dict[str, bool]) -> dict[str, dict]:
    return {f: {"keep": str(k), "photo_type": "specimen"} for f, k in keep.items()}


def test_no_consensus_dropped_counts_as_missed_specimen():
    hand = {"a": "specimen", "b": "specimen", "c": "no_consensus"}
    filt = _filt({"a": True, "b": True, "c": False})
    precision, recall, n_kept, n_spec = gate_scores(list(hand), hand, filt)
    assert precision == 1.0 and n_kept == 2
    assert n_spec == 3 and abs(recall - 2 / 3) < 1e-9


def test_no_consensus_kept_counts_as_wrong_keep():
    hand = {"a": "specimen", "b": "no_consensus"}
    filt = _filt({"a": True, "b": True})
    precision, recall, _, n_spec = gate_scores(list(hand), hand, filt)
    assert precision == 0.5 and recall == 1.0 and n_spec == 1


def test_plain_scores_without_no_consensus():
    hand = {"a": "specimen", "b": "label", "c": "specimen_with_label"}
    filt = _filt({"a": True, "b": True, "c": False})
    precision, recall, _, _ = gate_scores(list(hand), hand, filt)
    assert precision == 0.5 and recall == 0.5
