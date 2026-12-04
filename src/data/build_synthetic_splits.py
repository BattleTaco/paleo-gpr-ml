"""Train / val / test splits for the controlled gprMax sets, by geometry cell.

Why by cell (experiment_03 section 3.2, amendment A1): every cell is simulated at all 10 sweep
values (void plus r = +0.30 ... -0.30). If a cell's void went to train and its r = -0.20 copy went
to test, a void-trained detector would be scored on bone in a geometry it already learned. So the
unit of the split is the geometry cell, and all 10 values of a cell land in the same split.

The split is stratified by (host, frequency), so each split has both hosts and both conditions
in proportion. It is deterministic in the seed and depends only on the cell ids, so it can be
built from the manifest before a single B-scan exists.

Usage:
    python -m src.data.build_synthetic_splits \
        --manifest data/processed/synthetic/a1_full/manifest.csv \
        --out results/tables/a1_full_splits.csv
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

SPLITS = ("train", "val", "test")


def split_cells(
    rows: list[dict], seed: int = 42, val_frac: float = 0.15, test_frac: float = 0.15
) -> dict[str, str]:
    """Map scene_id (geometry cell) -> split, stratified by (host_name, freq_mhz).

    Each stratum gets round(n * frac) cells for val and test, with at least one each when the
    stratum has 3 or more cells, so no condition is missing from any split.
    """
    strata: dict[tuple[str, float], set[str]] = defaultdict(set)
    for r in rows:
        strata[(r["host_name"], float(r["freq_mhz"]))].add(r["scene_id"])
    rng = random.Random(seed)
    out: dict[str, str] = {}
    for key in sorted(strata):
        cells = sorted(strata[key])
        rng.shuffle(cells)
        n = len(cells)
        n_test = round(n * test_frac)
        n_val = round(n * val_frac)
        if n >= 3:
            n_test, n_val = max(1, n_test), max(1, n_val)
        for c in cells[:n_test]:
            out[c] = "test"
        for c in cells[n_test : n_test + n_val]:
            out[c] = "val"
        for c in cells[n_test + n_val :]:
            out[c] = "train"
    return out


def split_rows(rows: list[dict], cell_split: dict[str, str]) -> list[dict]:
    """One row per model: scene_id, target_type, r_target, host, freq, split."""
    return [
        {
            "scene_id": r["scene_id"],
            "target_type": r["target_type"],
            "r_target": r["r_target"],
            "host_name": r["host_name"],
            "freq_mhz": r["freq_mhz"],
            "split": cell_split[r["scene_id"]],
        }
        for r in rows
    ]


def summary(rows: list[dict]) -> dict[tuple[str, float, str], int]:
    """Cells per (host, freq, split)."""
    seen: dict[tuple[str, float, str], set[str]] = defaultdict(set)
    for r in rows:
        seen[(r["host_name"], float(r["freq_mhz"]), r["split"])].add(r["scene_id"])
    return {k: len(v) for k, v in sorted(seen.items())}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    rows = list(csv.DictReader(a.manifest.open()))
    out_rows = split_rows(rows, split_cells(rows, seed=a.seed))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    for (host, freq, split), n in summary(out_rows).items():
        print(f"{host:10s} {freq:5.0f} MHz {split:5s} {n:3d} cells")
    print(f"wrote {len(out_rows)} rows -> {a.out}")


if __name__ == "__main__":
    main()
