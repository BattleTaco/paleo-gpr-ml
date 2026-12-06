"""T1 is built from the H1 summaries; a missing arm is skipped, not invented."""

from __future__ import annotations

import json

from src.visualization.paper_figures import load_arms, t1_rows, write_t1


def _est(p):
    return {"point": p, "lo": p - 0.05, "hi": p + 0.05, "supported": p > 0.1}


def _summary(with_h1c: bool) -> dict:
    iou = {}
    for m in ("0.5", "0.3", "hit"):
        iou[m] = {"H1a": _est(0.5), "H1b_D": _est(0.02)}
        if with_h1c:
            iou[m]["H1c_recovery"] = _est(0.4)
    return {
        "iou": iou,
        "H1a_verdict": "supported",
        "H1b_D_verdict": "box-confounded",
        "min_effect": 0.1,
    }


def test_t1_skips_missing_arms_and_estimates(tmp_path):
    (tmp_path / "transfer_h1_summary_a9_geomclust.json").write_text(json.dumps(_summary(True)))
    (tmp_path / "transfer_h1_summary_a10_geomclust.json").write_text(json.dumps(_summary(False)))
    arms = load_arms(tmp_path)
    assert [a[0] for a in arms] == ["a9", "a10"]  # a9env and a9a6 absent, so skipped
    rows = t1_rows(arms)
    assert len(rows) == 3 * 3 + 2 * 3  # a10 has no H1c
    assert {r["verdict"] for r in rows if r["estimate"] == "mirror D"} == {"box-confounded"}
    write_t1(rows, tmp_path / "out")
    md = (tmp_path / "out" / "t1_h1_by_arm.md").read_text(encoding="utf-8")
    assert md.count("\n") == 2 + 5  # header, rule, five arm x estimate rows
    assert "0.500 [0.450, 0.550]" in md


def test_recall_table_reads_tagged_summaries_and_drops_verdicts(tmp_path):
    (tmp_path / "transfer_h1_summary_a9_geomclust.json").write_text(json.dumps(_summary(True)))
    (tmp_path / "transfer_h1_summary_a9_geomclust_recall01.json").write_text(
        json.dumps(_summary(False))
    )
    arms = load_arms(tmp_path, tag="_recall01")
    assert len(arms) == 1 and "H1c_recovery" not in arms[0][2]["iou"]["0.5"]
    rows = t1_rows(arms, verdicts=False)
    assert {r["verdict"] for r in rows} == {"reading only"}
    write_t1(rows, tmp_path, "t1b_recall_by_arm")
    assert (tmp_path / "t1b_recall_by_arm.md").exists()
