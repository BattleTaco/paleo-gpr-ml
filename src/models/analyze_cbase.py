"""Cbase curves: AP vs r for the blind and void-gated physics baseline (amendment A4 metrics).

Same evaluation sets and metrics as the detectors (``analyze_transfer.ap_curve``): each r value
plus the same cells' nulls, at IoU 0.5, IoU 0.3 and column hit. Cbase is deterministic, so the
interval is over geometry cells only. Also writes its polarity accuracy per (host, freq, r).

    python -m src.models.analyze_cbase
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from src.config import RESULTS_DIR
from src.models.analyze_transfer import ap_curve, load
from src.models.transfer_stats import HIT, N_BOOT


def polarity_table(recs: list[dict]) -> list[dict]:
    acc: dict = defaultdict(lambda: [0, 0, 0])  # right, wrong, abstain
    for r in recs:
        if r["target_type"] == "null":
            continue
        truth = 1 if (r["target_type"] == "void" or r["r"] > 0) else -1
        key = (r["host"], r["freq_mhz"], "void" if r["target_type"] == "void" else r["r"])
        p = r["polarity"]
        acc[key][0 if p == truth else 2 if p == 0 else 1] += 1
    return [
        {"host": h, "freq_mhz": f, "r": rr, "right": a, "wrong": b, "abstain": c}
        for (h, f, rr), (a, b, c) in sorted(acc.items(), key=lambda kv: str(kv[0]))
    ]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", type=Path, default=RESULTS_DIR / "transfer_cv")
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    a = p.parse_args()
    tables = RESULTS_DIR / "tables"
    for variant in ("blind", "void"):
        runs = load(a.root, f"cbase_{variant}")
        for t in (0.5, 0.3, HIT):
            tag = "hit" if t == HIT else f"iou{int(t * 10):02d}"
            rows = [
                {k: v for k, v in r.items() if k != "iou"}
                for r in ap_curve(runs, t, a.n_boot)
                if r["r"] != "void"
            ]
            with (tables / f"cbase_curve_{tag}_{variant}.csv").open("w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    pol = polarity_table(load(a.root, "cbase_blind")[0])
    with (tables / "cbase_polarity.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(pol[0]))
        w.writeheader()
        w.writerows(pol)
    tot = defaultdict(lambda: [0, 0, 0])
    for r in pol:
        for i, k in enumerate(("right", "wrong", "abstain")):
            tot[r["freq_mhz"]][i] += r[k]
    print(
        json.dumps(
            {f"{f:.0f} MHz": dict(zip(("right", "wrong", "abstain"), v)) for f, v in tot.items()}
        )
    )


if __name__ == "__main__":
    main()
