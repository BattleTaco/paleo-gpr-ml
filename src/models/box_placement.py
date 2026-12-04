"""Where does the void-trained detector put its box on each target? (exploratory, note 15)

Label boxes are geometry only and identical across r within a cell (A3), so any change in IoU
across r comes from the predicted box, not the label. For the top-scoring detection on every
800 MHz target image this reports, relative to the label box (height H, top edge y0):

- dy_top:  (pred top edge - label top edge) / H
- dy_bot:  (pred bottom edge - label bottom edge) / H
- h_ratio: pred height / label height
- iou:     IoU with the label box
- hit:     the column-hit test (A4)

Medians and quartiles per (host, r) over 5 seeds of pooled out-of-fold predictions, written to
``results/tables/box_placement_void.csv``.

    python -m src.models.box_placement [--cond void]
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict

import numpy as np

from src.config import RESULTS_DIR
from src.models.analyze_transfer import _r_of, load
from src.models.transfer_stats import box_iou


def placement(rec: dict) -> dict | None:
    if rec["target_type"] == "null" or not rec["scores"]:
        return None
    g = np.asarray(rec["gt"], float).reshape(-1, 4)[0]
    b = np.asarray(rec["boxes"], float).reshape(-1, 4)[int(np.argmax(rec["scores"]))]
    h = g[3] - g[1]
    px = np.asarray(rec["gt_pts"], float).reshape(-1, 2)[0][0]
    hit = b[0] <= px <= b[2] and b[1] < g[3] and b[3] > g[1]
    return {
        "dy_top": (b[1] - g[1]) / h,
        "dy_bot": (b[3] - g[3]) / h,
        "h_ratio": (b[3] - b[1]) / h,
        "iou": float(box_iou(b[None], g[None])[0, 0]),
        "hit": float(hit),
        "score": float(max(rec["scores"])),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cond", default="void")
    p.add_argument("--freq", type=float, default=800.0)
    a = p.parse_args()
    acc: dict = defaultdict(lambda: defaultdict(list))
    for run in load(RESULTS_DIR / "transfer_cv", a.cond):
        for rec in run:
            if rec["freq_mhz"] != a.freq:
                continue
            m = placement(rec)
            if m:
                for k, v in m.items():
                    acc[(rec["host"], _r_of(rec))][k].append(v)
    rows = []
    for (host, rr), d in sorted(acc.items()):
        row = {"host": host, "r": "void" if rr == 9.0 else rr, "n": len(d["iou"])}
        for k, v in d.items():
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            row[k] = round(float(med), 3)
            if k in ("dy_top", "dy_bot", "h_ratio", "iou"):
                row[f"{k}_iqr"] = f"{q1:.2f}..{q3:.2f}"
        rows.append(row)
    out = RESULTS_DIR / "tables" / f"box_placement_{a.cond}.csv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(
            {
                k: r[k]
                for k in ("host", "r", "n", "dy_top", "dy_bot", "h_ratio", "iou", "hit", "score")
            }
        )


if __name__ == "__main__":
    main()
