"""Train / val / test splits for the controlled gprMax sets, by geometry cell.

Why by cell (experiment_03 section 3.2, amendment A1): every cell is simulated at all 10 sweep
values (void plus r = +0.30 ... -0.30). If a cell's void went to train and its r = -0.20 copy went
to test, a void-trained detector would be scored on bone in a geometry it already learned. So the
unit of the split is the geometry cell, and all 10 values of a cell land in the same split.

The split is stratified by (host, frequency), so each split has both hosts and both conditions
in proportion. It is deterministic in the seed and depends only on the cell ids, so it can be
built from the manifest before a single B-scan exists.

Amendment A2 (2026-12-04, experiment_03 section 11): the analysis uses grouped 5-fold
cross-validation over cells instead of one fixed split. Each round tests one fold, validates on
the next and trains on the other three, so every cell is a test cell exactly once and the cell
bootstrap runs over all 80 cells instead of 12. ``split_cells`` (the fixed split) stays for
quick runs only.

Usage:
    python -m src.data.build_synthetic_splits \
        --manifest data/processed/synthetic/a1_full/manifest.csv \
        --out results/tables/a1_full_folds.csv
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


def fold_cells(rows: list[dict], k: int = 5, seed: int = 42) -> dict[str, int]:
    """Map scene_id -> fold in 0..k-1, stratified by (host_name, freq_mhz). Amendment A2.

    Within each stratum the cells are shuffled and dealt round-robin, so fold sizes differ by at
    most one per stratum and every fold holds both hosts and both frequencies when the stratum
    has at least k cells. The 400 MHz strata (8 cells per host) give 1 or 2 cells per fold.
    """
    strata: dict[tuple[str, float], set[str]] = defaultdict(set)
    for r in rows:
        strata[(r["host_name"], float(r["freq_mhz"]))].add(r["scene_id"])
    rng = random.Random(seed)
    out: dict[str, int] = {}
    offset = 0
    for key in sorted(strata):
        cells = sorted(strata[key])
        rng.shuffle(cells)
        for i, c in enumerate(cells):
            out[c] = (i + offset) % k
        offset += len(cells)  # rotate so small strata don't all start at fold 0
    return out


def geometry_of(scene_id: str) -> str:
    """Geometry group of a scene: host, depth and radius, without lateral position or frequency
    (``dry_sand_d010_r040_x19_f0800`` -> ``dry_sand_d010_r040``). Amendment A9."""
    return scene_id.rsplit("_x", 1)[0]


def fold_geometry(rows: list[dict], k: int = 5, seed: int = 42) -> dict[str, int]:
    """Map scene_id -> fold with every scene of a geometry group in one fold (A9).

    A2 folds the scenes themselves, so siblings that differ only in lateral position or frequency
    can sit in train and test of the same round. Here whole groups are dealt round-robin per host
    after a seeded shuffle, so each fold holds 1 or 2 groups per host.
    """
    by_host: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        by_host[r["host_name"]].add(geometry_of(r["scene_id"]))
    rng = random.Random(seed)
    group_fold: dict[str, int] = {}
    offset = 0
    for host in sorted(by_host):
        groups = sorted(by_host[host])
        rng.shuffle(groups)
        for i, g in enumerate(groups):
            group_fold[g] = (i + offset) % k
        offset += len(groups)
    return {r["scene_id"]: group_fold[geometry_of(r["scene_id"])] for r in rows}


def fold_split(folds: dict[str, int], test_fold: int, k: int = 5) -> dict[str, str]:
    """Train / val / test for one CV round: test = test_fold, val = the next fold, train = rest."""
    val_fold = (test_fold + 1) % k
    return {
        c: "test" if f == test_fold else "val" if f == val_fold else "train"
        for c, f in folds.items()
    }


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
    p.add_argument(
        "--folds", type=int, default=5, help="grouped k-fold CV over cells (A2); 0 = fixed split"
    )
    p.add_argument(
        "--group",
        choices=("cell", "geometry"),
        default="cell",
        help="fold unit: the scene (A2) or its geometry group, host + depth + radius (A9)",
    )
    a = p.parse_args()
    rows = list(csv.DictReader(a.manifest.open()))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.folds:
        fold_fn = fold_geometry if a.group == "geometry" else fold_cells
        folds = fold_fn(rows, k=a.folds, seed=a.seed)
        cells = sorted(folds)
        host = {r["scene_id"]: (r["host_name"], r["freq_mhz"]) for r in rows}
        with a.out.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["scene_id", "host_name", "freq_mhz", "fold"])
            for c in cells:
                w.writerow([c, *host[c], folds[c]])
        for f in range(a.folds):
            n = defaultdict(int)
            for c, ff in folds.items():
                if ff == f:
                    n[host[c]] += 1
            print(
                f"fold {f}: "
                + ", ".join(f"{h} {float(q):.0f} MHz {v}" for (h, q), v in sorted(n.items()))
            )
        print(f"wrote {len(cells)} cells -> {a.out}")
        return
    out_rows = split_rows(rows, split_cells(rows, seed=a.seed))
    with a.out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    for (host, freq, split), n in summary(out_rows).items():
        print(f"{host:10s} {freq:5.0f} MHz {split:5s} {n:3d} cells")
    print(f"wrote {len(out_rows)} rows -> {a.out}")


if __name__ == "__main__":
    main()
