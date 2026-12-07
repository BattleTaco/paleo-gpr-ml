"""Package the paper A data deposit for Zenodo (outline section 7.2). Builds files, uploads nothing.

Writes to ``dist/zenodo/`` (gitignored):

- ``a1_synthetic_set.zip``: the gprMax input files, the manifest and run log, the image and label
  sets the detectors trained on (A3 labels, A6 labels, envelope), and the A9 fold assignment.
- ``predictions_a9_a10.zip``: every ``predictions.jsonl`` on the reported folds (225 files, one per
  detector). Every number in T1, T1b and S-P1 is computed from these.
- ``weights_seed0.zip``: ``best.pt`` for seed 0 of every fold of every reported arm.
- ``a1_raw_bscans.zip`` (only with ``--with-h5``): the merged gprMax HDF5 output, about 4.5 GB.
- ``SHA256SUMS`` and ``README.md``.

    python scripts/build_zenodo_bundle.py [--with-h5]

Upload is manual: create the record on zenodo.org (or let the GitHub integration make the software
record), attach these files, and put the DOI in the paper's data statement.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYN = ROOT / "data" / "processed" / "synthetic"
CV = ROOT / "results" / "transfer_cv"
REPORTED = {"a9", "a9env", "a9a6", "a10"}  # arm tags of the conditions on the A9 folds


def reported_conditions(cv: Path) -> list[Path]:
    """Condition folders on the reported folds (void_a9, void_flip_a9, rm020_a10, ...). The last
    underscore-separated tag has to match exactly, so void_a6 or void_a9x are left out."""
    return sorted(p for p in cv.iterdir() if p.is_dir() and p.name.rsplit("_", 1)[-1] in REPORTED)


def synthetic_files(syn: Path, root: Path) -> list[Path]:
    a1 = syn / "a1_full"
    files = [a1 / "manifest.csv", a1 / "run_log.csv", *sorted(a1.glob("*.in"))]
    for d in ("a1_full_images", "a1_full_images_a6", "a1_full_images_env"):
        files += sorted(p for p in (syn / d).rglob("*") if p.is_file())
    files.append(root / "results" / "tables" / "a1_full_folds.csv")
    return files


def prediction_files(cv: Path) -> list[Path]:
    return [
        p for c in reported_conditions(cv) for p in sorted(c.glob("fold*/seed*/predictions.jsonl"))
    ]


def weight_files(cv: Path, seed: int = 0) -> list[Path]:
    return [
        p
        for c in reported_conditions(cv)
        for p in sorted(c.glob(f"fold*/seed{seed}/train/weights/best.pt"))
    ]


def write_zip(out: Path, files: list[Path], root: Path, compress: bool = True) -> None:
    mode = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED
    with zipfile.ZipFile(out, "w", mode) as z:
        for f in files:
            z.write(f, f.relative_to(root).as_posix())


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


README = """# paleo-gpr-ml, paper A data deposit

Data behind "The detector finds the bone and boxes the wrong echo" (Michael Ramirez). Code:
https://github.com/BattleTaco/paleo-gpr-ml (MIT), commit {commit}.

- a1_synthetic_set.zip: 800 gprMax B-scans as model inputs (*.in), manifest and run log, the
  images and YOLO labels used for training (A3 labels, A6 velocity labels, envelope input), and the
  geometry-grouped fold assignment (A9).
- predictions_a9_a10.zip: {n_pred} prediction files, one per detector (5 folds x 5 seeds per
  condition) on the reported folds. `python -m src.models.analyze_transfer --cluster geometry`
  recomputes T1 from them.
- weights_seed0.zip: best.pt for seed 0 of every fold of each reported condition ({n_w} files).
{h5_line}
Licence: Creative Commons Attribution 4.0 International (CC BY 4.0),
https://creativecommons.org/licenses/by/4.0/. Cite the paper and this record when you reuse it.
The weights in weights_seed0.zip are YOLOv8n and RT-DETR-l checkpoints trained with Ultralytics,
which licenses its models under AGPL-3.0; using them with Ultralytics software is subject to those
terms as well.
Checksums: SHA256SUMS.
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "dist" / "zenodo")
    ap.add_argument("--with-h5", action="store_true", help="also pack the 4.5 GB of raw HDF5")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    import subprocess

    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    preds, weights = prediction_files(CV), weight_files(CV)
    if len(preds) != 225:
        print(f"expected 225 prediction files on the reported folds, found {len(preds)}")
        return 1
    parts = {
        "a1_synthetic_set.zip": (synthetic_files(SYN, ROOT), True),
        "predictions_a9_a10.zip": (preds, True),
        "weights_seed0.zip": (weights, False),  # already compressed
    }
    if a.with_h5:
        parts["a1_raw_bscans.zip"] = (sorted((SYN / "a1_full").glob("*_merged.h5")), False)
    for name, (files, comp) in parts.items():
        write_zip(a.out / name, files, ROOT, comp)
        print(
            f"{name}: {len(files)} files, {(a.out / name).stat().st_size / 1e6:.0f} MB", flush=True
        )
    h5_line = (
        "- a1_raw_bscans.zip: the merged gprMax HDF5 output for all 800 B-scans.\n"
        if a.with_h5
        else ""
    )
    (a.out / "README.md").write_text(
        README.format(commit=commit, n_pred=len(preds), n_w=len(weights), h5_line=h5_line),
        encoding="utf-8",
    )
    sums = [f"{sha256(a.out / n)}  {n}" for n in [*parts, "README.md"]]
    (a.out / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
