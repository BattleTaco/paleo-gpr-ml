"""Paper table T1 and figures F2 to F4 from the H1 summaries on A9 (geometry-grouped) folds.

Every number comes from ``results/tables/transfer_h1_summary_<arm>_geomclust.json``, written by
``src.models.analyze_transfer --cluster geometry`` (16-group bootstrap, 10,000 draws, 800 MHz).
An arm whose summary isn't there yet (e.g. A10 while it trains) is skipped, so rerunning this
after a new arm lands is enough.

- ``t1_h1_by_arm.csv`` and ``.md``: arm x metric x estimate, point and 95% interval, verdicts.
- ``t1b_recall_by_arm.csv`` and ``.md``: the same estimates on the registered secondary metric,
  recall at 0.1 false positives per image (``--metric recall`` summaries). The 0.10 bar was set
  for AP, so this table carries no verdicts.
- ``f2_h1a_by_arm.png``: the transfer gap H1a per arm, IoU 0.5 and column hit, against the
  registered 0.10 minimum effect.
- ``f3_mirror_d_by_arm.png``: the sign control (mirror D) per arm, same layout.
- ``f4_h1c_recovery.png``: flip-augmentation recovery of the gap, per metric (main arm only).

    python -m src.visualization.paper_figures
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from src.config import RESULTS_DIR

TABLES = RESULTS_DIR / "tables"
OUT = RESULTS_DIR / "figures" / "paper"
# (suffix, label). Order is the reading order in the paper.
ARMS = (
    ("a9", "YOLOv8n, A3 labels (main)"),
    ("a9env", "YOLOv8n, envelope input (A5)"),
    ("a9a6", "YOLOv8n, physics labels (A6)"),
    ("a10", "RT-DETR-l, A3 labels (A10)"),
)
METRICS = (("0.5", "IoU 0.5"), ("0.3", "IoU 0.3"), ("hit", "column hit"))
PLOT_METRICS = (("0.5", "IoU 0.5"), ("hit", "column hit"))
ESTIMATES = (("H1a", "H1a gap"), ("H1b_D", "mirror D"), ("H1c_recovery", "H1c recovery"))
BLUE, ORANGE = "#257de0", "#f47230"  # same slots as the showcase figures
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {"0.5": BLUE, "hit": ORANGE}


def load_arms(tables: Path = TABLES, tag: str = "") -> list[tuple[str, str, dict]]:
    """*tag* picks the metric: "" for AP, "_recall01" for recall at 0.1 FPPI."""
    out = []
    for suffix, label in ARMS:
        p = tables / f"transfer_h1_summary_{suffix}_geomclust{tag}.json"
        if p.exists():
            out.append((suffix, label, json.loads(p.read_text())))
    return out


def t1_rows(arms: list[tuple[str, str, dict]], verdicts: bool = True) -> list[dict]:
    rows = []
    for suffix, label, d in arms:
        for key, name in ESTIMATES:
            for m, mname in METRICS:
                e = d["iou"].get(m, {}).get(key)
                if e is None:
                    continue
                verdict = {
                    "H1a": d.get("H1a_verdict"),
                    "H1b_D": d.get("H1b_D_verdict"),
                    "H1c_recovery": d.get("H1c_recovery_verdict"),
                }[key]
                rows.append(
                    {
                        "arm": suffix,
                        "arm_label": label,
                        "estimate": name,
                        "metric": mname,
                        "point": round(e["point"], 3),
                        "lo": round(e["lo"], 3),
                        "hi": round(e["hi"], 3),
                        "verdict": (verdict or "") if verdicts else "reading only",
                    }
                )
    return rows


def write_t1(rows: list[dict], out: Path, stem: str = "t1_h1_by_arm") -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"{stem}.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = [
        "| arm | estimate | IoU 0.5 | IoU 0.3 | column hit | verdict |",
        "|---|---|---|---|---|---|",
    ]
    seen = []
    for r in rows:
        if (r["arm"], r["estimate"]) not in seen:
            seen.append((r["arm"], r["estimate"]))
    for arm, est in seen:
        cells = {r["metric"]: r for r in rows if r["arm"] == arm and r["estimate"] == est}
        first = next(iter(cells.values()))

        def fmt(m: str, cells=cells) -> str:
            r = cells.get(m)
            return f"{r['point']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]" if r else "n/a"

        lines.append(
            f"| {first['arm_label']} | {est} | {fmt('IoU 0.5')} | {fmt('IoU 0.3')} | "
            f"{fmt('column hit')} | {first['verdict']} |"
        )
    (out / f"{stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _style(ax) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.tick_params(colors=INK2, labelsize=10, length=0)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def forest(
    arms, key: str, title: str, xlabel: str, out: Path, ref: float | None, min_effect: float | None
) -> None:
    """One row per arm, one marker per metric (offset vertically), 95% interval as a line."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [(label, d) for _, label, d in arms if key in d["iou"]["0.5"]]
    fig, ax = plt.subplots(figsize=(9, 1.2 + 0.85 * len(rows)), dpi=150, facecolor="white")
    offs = {"0.5": -0.14, "hit": 0.14}
    for i, (label, d) in enumerate(rows):
        for m, mname in PLOT_METRICS:
            e = d["iou"][m][key]
            y = i + offs[m]
            ax.plot([e["lo"], e["hi"]], [y, y], color=COLORS[m], lw=2, solid_capstyle="round")
            ax.plot(e["point"], y, "o", color=COLORS[m], ms=8, mec="white", mew=1.5, zorder=3)
            ax.text(
                e["hi"] + 0.015,
                y,
                f"{e['point']:.2f}",
                va="center",
                fontsize=9,
                color=INK,
                bbox={"fc": "white", "ec": "none", "pad": 1},
                zorder=4,
            )
    if ref is not None:
        ax.axvline(ref, color=INK2, lw=1, ls="-")
    if min_effect is not None:
        ax.axvline(min_effect, color=INK2, lw=1, ls="--")
        ax.text(
            min_effect,
            -0.62,
            f" registered minimum effect {min_effect:.2f}",
            fontsize=9,
            color=INK2,
            va="bottom",
        )
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=10, color=INK)
    ax.set_ylim(len(rows) - 0.5, -0.65)
    ax.set_xlabel(xlabel, color=INK2, fontsize=10)
    _style(ax)
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=12, fontweight="bold")
    handles = [
        plt.Line2D([], [], color=COLORS[m], marker="o", lw=2, mec="white", label=mname)
        for m, mname in PLOT_METRICS
    ]
    ax.legend(
        handles=handles,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.0),
        ncol=2,
        frameon=False,
        fontsize=9,
        labelcolor=INK,
    )
    fig.text(
        0.01,
        0.01,
        "800 MHz, A9 geometry-grouped folds, 5 folds x 5 seeds, "
        "95% interval from a 16-group bootstrap (10,000 draws).",
        fontsize=8,
        color=INK2,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out-dir", type=Path, default=OUT)
    a = p.parse_args()
    arms = load_arms()
    min_effect = arms[0][2].get("min_effect", 0.10)
    write_t1(t1_rows(arms), a.out_dir)
    recall = load_arms(tag="_recall01")
    if recall:
        write_t1(t1_rows(recall, verdicts=False), a.out_dir, "t1b_recall_by_arm")
    forest(
        arms,
        "H1a",
        "F2  The transfer gap: dense-trained minus void-trained AP on r = -0.2",
        "AP difference (positive: the void-trained detector loses dense targets)",
        a.out_dir / "f2_h1a_by_arm.png",
        0.0,
        min_effect,
    )
    forest(
        arms,
        "H1b_D",
        ("F3  The sign control: void-trained AP on +|r| minus -|r|, |r| = 0.1, 0.2, 0.3"),
        "mirror-pair AP difference (same |r|, opposite sign)",
        a.out_dir / "f3_mirror_d_by_arm.png",
        0.0,
        min_effect,
    )
    forest(
        arms,
        "H1c_recovery",
        "F4  How much of the gap flip augmentation recovers",
        "recovery ratio (1 closes the gap, 0 does nothing, below 0 makes it worse)",
        a.out_dir / "f4_h1c_recovery.png",
        0.0,
        None,
    )
    print(f"arms: {[s for s, _, _ in arms]}; wrote T1 and F2 to F4 in {a.out_dir}")


if __name__ == "__main__":
    main()
