"""A9: geometry-grouped folds keep every sibling of a geometry in one fold."""

from __future__ import annotations

from collections import defaultdict

from src.data.build_synthetic_splits import fold_geometry, geometry_of


def _rows():
    rows = []
    for host in ("dry_sand", "limestone"):
        for d in ("d010", "d013", "d016", "d020"):
            for r in ("r040", "r050"):
                for x in ("x19", "x23", "x27"):
                    for f in ("f0800", "f0400"):
                        sid = f"{host}_{d}_{r}_{x}_{f}"
                        for tt in ("void", "null"):
                            rows.append({"scene_id": sid, "host_name": host, "target_type": tt})
    return rows


def test_geometry_of():
    assert geometry_of("dry_sand_d010_r040_x19_f0800") == "dry_sand_d010_r040"


def test_no_geometry_straddles_folds_and_folds_are_balanced():
    folds = fold_geometry(_rows(), k=5, seed=42)
    by_group = defaultdict(set)
    for sid, f in folds.items():
        by_group[geometry_of(sid)].add(f)
    assert all(len(v) == 1 for v in by_group.values())
    per_fold_host = defaultdict(int)
    for g, fs in by_group.items():
        per_fold_host[(fs.pop(), g.startswith("dry"))] += 1
    assert set(per_fold_host.values()) <= {1, 2}
