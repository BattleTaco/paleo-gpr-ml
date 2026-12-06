"""Re-score existing CV predictions against another set of label boxes (amendment A6, part 2).

Copies ``results/transfer_cv/<cond>/fold*/seed*/predictions.jsonl`` to ``<cond><suffix>/...``
with every record's ``gt`` replaced by the box in ``<labels-dir>/<target_type>/labels``. Boxes,
scores, apex points and everything else are untouched, so the only thing that changes in the
analysis is the label. Pixel conversion is the one ``run_transfer_cv`` uses (YOLO normalized
centre/size times the image size).

    python -m src.models.rescore_labels --labels-dir data/processed/synthetic/a1_full_images_a6
    python -m src.models.analyze_transfer --suffix _a6gt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import RESULTS_DIR


def yolo_to_xyxy(text: str, size: int) -> list[list[float]]:
    out = []
    for line in text.strip().splitlines():
        _, cx, cy, bw, bh = map(float, line.split())
        out.append(
            [(cx - bw / 2) * size, (cy - bh / 2) * size, (cx + bw / 2) * size, (cy + bh / 2) * size]
        )
    return out


def rescore(root: Path, cond: str, labels_dir: Path, suffix: str, size: int) -> int:
    n = 0
    for src in sorted((root / cond).glob("fold*/seed*/predictions.jsonl")):
        dst = root / f"{cond}{suffix}" / src.parent.parent.name / src.parent.name
        dst.mkdir(parents=True, exist_ok=True)
        with src.open() as fin, (dst / "predictions.jsonl").open("w") as fout:
            for line in fin:
                rec = json.loads(line)
                lbl = labels_dir / rec["target_type"] / "labels" / f"{rec['stem']}.txt"
                rec["gt"] = yolo_to_xyxy(lbl.read_text(), size)
                fout.write(json.dumps(rec) + "\n")
                n += 1
    return n


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--labels-dir", type=Path, required=True)
    p.add_argument("--root", type=Path, default=RESULTS_DIR / "transfer_cv")
    p.add_argument("--conditions", nargs="+", default=["void", "rm020", "void_flip"])
    p.add_argument("--suffix", default="_a6gt")
    p.add_argument("--imgsz", type=int, default=416)
    a = p.parse_args()
    for cond in a.conditions:
        n = rescore(a.root, cond, a.labels_dir, a.suffix, a.imgsz)
        print(f"{cond}{a.suffix}: {n} records")


if __name__ == "__main__":
    main()
