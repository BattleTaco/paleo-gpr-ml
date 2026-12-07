"""The deposit picks exactly the reported conditions' files."""

from __future__ import annotations

import importlib.util
import zipfile
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "build_zenodo_bundle",
    Path(__file__).resolve().parents[1] / "scripts" / "build_zenodo_bundle.py",
)
bz = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bz)


def _touch(p: Path) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("x")
    return p


def test_only_reported_conditions_are_packed(tmp_path):
    cv = tmp_path / "transfer_cv"
    for cond in (
        "void_a9",
        "void_flip_a9",
        "rm020_a9env",
        "void_a9a6",
        "rm020_a10",
        "void",
        "void_a6",
        "void_env",
        "void_a9x",
        "cbase_void",
    ):
        for f in (0, 1):
            for s in (0, 1):
                _touch(cv / cond / f"fold{f}" / f"seed{s}" / "predictions.jsonl")
                _touch(cv / cond / f"fold{f}" / f"seed{s}" / "train" / "weights" / "best.pt")
    names = [c.name for c in bz.reported_conditions(cv)]
    assert names == ["rm020_a10", "rm020_a9env", "void_a9", "void_a9a6", "void_flip_a9"]
    assert len(bz.prediction_files(cv)) == 5 * 2 * 2
    w = bz.weight_files(cv)
    assert len(w) == 5 * 2 and all("seed0" in p.as_posix() for p in w)


def test_zip_keeps_repo_relative_paths(tmp_path):
    f = _touch(tmp_path / "results" / "a.txt")
    out = tmp_path / "o.zip"
    bz.write_zip(out, [f], tmp_path)
    assert zipfile.ZipFile(out).namelist() == ["results/a.txt"]
