"""Train and score the H1 transfer conditions with grouped 5-fold CV over geometry cells.

Design (experiment_03 sections 2 and 6, amendments A1 to A3):

- Folds come from ``results/tables/a1_full_folds.csv``. Round f tests fold f, validates on
  f + 1 (early stopping) and trains on the rest. All 10 sweep values of a cell share its fold.
- A condition is a set of training target types. Every trained model then scores **every**
  target type on its test fold, so one void-trained run yields C0a (void), C1 (the whole r
  curve), C2 (the mirror pairs) and Cnull (r = 0) at once.
- Conditions here (synthetic only):
    void      train on void                      -> C0a, C1, C2, Cnull
    rm020     train on r = -0.20                 -> C0b / C3a (target-domain ceiling)
    void_flip train on void + sign-flipped void  -> C3b (polarity augmentation)
  C1 with real infrastructure data mixed in, C3c (DANN) and C4 (real fossils) are not here yet.
- Polarity flip: images are a signed map (0 = most negative, 255 = most positive, see
  ``to_uint8_image``), so a sign flip of the field is 255 - pixel. Boxes don't move.
- Output per (condition, fold, seed): ``predictions.jsonl`` with every test image's boxes
  (xyxy, pixels) and scores at conf >= 0.001, plus its cell, target type and r. The analysis
  (``analyze_transfer.py``) pools folds per seed and runs the cell bootstrap.

    python -m src.models.run_transfer_cv --images data/processed/synthetic/a1_full_images \
        --manifest data/processed/synthetic/a1_full/manifest.csv --seeds 0 1 2 3 4
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np

from src.config import RESULTS_DIR
from src.data.build_synthetic_splits import fold_split

CONDITIONS: dict[str, dict] = {
    "void": {"train_types": ["void"], "flip": False},
    "rm020": {"train_types": ["rm020"], "flip": False},
    "void_flip": {"train_types": ["void"], "flip": True},
}


def load_model(path: str):
    """YOLO for YOLO weights, RTDETR for RT-DETR ones (A10, the second architecture)."""
    from ultralytics import RTDETR, YOLO

    return (
        RTDETR(path) if "rtdetr" in Path(path).name.lower() or "rtdetr" in str(path) else YOLO(path)
    )


def load_folds(path: Path) -> dict[str, int]:
    return {r["scene_id"]: int(r["fold"]) for r in csv.DictReader(path.open())}


def image_index(images_dir: Path, manifest: Path) -> list[dict]:
    """One entry per processed image: stem, cell, target type, r, image and label paths."""
    apex = {}
    pm = images_dir / "processed_manifest.csv"
    if pm.exists():
        for q in csv.DictReader(pm.open()):
            if q.get("apex_x"):
                apex[Path(q["image"]).stem] = (float(q["apex_x"]), float(q["apex_y"]))
    out = []
    for r in csv.DictReader(manifest.open()):
        stem = Path(r["in_file"]).stem
        img = images_dir / r["target_type"] / "images" / f"{stem}.png"
        if img.exists():
            out.append(
                {
                    "stem": stem,
                    "cell": r["scene_id"],
                    "target_type": r["target_type"],
                    "r": float(r["r_target"]),
                    "host": r["host_name"],
                    "freq_mhz": float(r["freq_mhz"]),
                    "image": img,
                    "label": images_dir / r["target_type"] / "labels" / f"{stem}.txt",
                    "apex": apex.get(stem),
                }
            )
    return out


def flip_copy(entry: dict, out_dir: Path) -> Path:
    """Write the sign-flipped image (255 - x) and its label under out_dir; return image path."""
    from PIL import Image

    img_dir, lbl_dir = out_dir / "images", out_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    dst = img_dir / f"{entry['stem']}__flip.png"
    if not dst.exists():
        a = np.asarray(Image.open(entry["image"]))
        Image.fromarray((255 - a).astype(np.uint8)).save(dst)
        shutil.copy(entry["label"], lbl_dir / f"{entry['stem']}__flip.txt")
    return dst


def build_dataset(
    index: list[dict], folds: dict[str, int], cond: str, test_fold: int, work: Path
) -> tuple[Path, list[dict]]:
    """Write the YOLO data.yaml for one round; return it and the test entries (all types)."""
    spec = CONDITIONS[cond]
    split = fold_split(folds, test_fold)
    train = [
        e for e in index if split[e["cell"]] == "train" and e["target_type"] in spec["train_types"]
    ]
    val = [
        e for e in index if split[e["cell"]] == "val" and e["target_type"] in spec["train_types"]
    ]
    test = [e for e in index if split[e["cell"]] == "test"]
    train_imgs = [e["image"] for e in train]
    if spec["flip"]:
        train_imgs += [flip_copy(e, work / "flip") for e in train]
    work.mkdir(parents=True, exist_ok=True)
    (work / "train.txt").write_text("\n".join(str(p.resolve()) for p in train_imgs) + "\n")
    (work / "val.txt").write_text("\n".join(str(e["image"].resolve()) for e in val) + "\n")
    data = work / "data.yaml"
    data.write_text(
        f"path: {work.resolve().as_posix()}\ntrain: train.txt\nval: val.txt\nnames:\n  0: anomaly\n"
    )
    return data, test


def train_and_predict(
    data: Path, test: list[dict], seed: int, out_dir: Path, epochs: int, imgsz: int, model: str
) -> Path:

    m = load_model(model)
    m.train(
        data=str(data),
        epochs=epochs,
        imgsz=imgsz,
        seed=seed,
        deterministic=True,
        project=str(out_dir),
        name="train",
        exist_ok=True,
        verbose=False,
        plots=False,
        # Geometry-preserving augmentation only. No vertical flip (time runs down) and no
        # HSV/colour, which on a signed grayscale map would change amplitude meaning.
        fliplr=0.5,
        flipud=0.0,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
        mosaic=0.0,
        mixup=0.0,
    )
    best = out_dir / "train" / "weights" / "best.pt"
    det = type(m)(str(best))  # same architecture as the trained model
    pred_path = out_dir / "predictions.jsonl"
    with pred_path.open("w") as fh:
        for e in test:
            res = det.predict(str(e["image"]), imgsz=imgsz, conf=0.001, verbose=False)[0]
            h, w = res.orig_shape
            gt = []
            txt = e["label"].read_text().strip()
            for line in txt.splitlines():
                _, cx, cy, bw, bh = map(float, line.split())
                gt.append(
                    [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]
                )
            fh.write(
                json.dumps(
                    {
                        "stem": e["stem"],
                        "cell": e["cell"],
                        "target_type": e["target_type"],
                        "r": e["r"],
                        "host": e["host"],
                        "freq_mhz": e["freq_mhz"],
                        "gt": gt,
                        "gt_pts": []
                        if e["apex"] is None
                        else [[e["apex"][0] * w, e["apex"][1] * h]],
                        "boxes": res.boxes.xyxy.cpu().numpy().round(2).tolist(),
                        "scores": res.boxes.conf.cpu().numpy().round(5).tolist(),
                    }
                )
                + "\n"
            )
    return pred_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--images", type=Path, required=True, help="process_gprmax_output out dir")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--folds", type=Path, default=RESULTS_DIR / "tables" / "a1_full_folds.csv")
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--test-folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=416)
    p.add_argument("--model", default="yolov8n.pt")
    p.add_argument("--out", type=Path, default=RESULTS_DIR / "transfer_cv")
    p.add_argument(
        "--suffix",
        default="",
        help="appended to each condition's output dir, e.g. _env for the A5 envelope arm",
    )
    a = p.parse_args()
    folds = load_folds(a.folds)
    index = [e for e in image_index(a.images, a.manifest) if e["cell"] in folds]
    print(f"{len(index)} images over {len({e['cell'] for e in index})} cells")
    for cond in a.conditions:
        for f in a.test_folds:
            for s in a.seeds:
                run_dir = a.out / f"{cond}{a.suffix}" / f"fold{f}" / f"seed{s}"
                if (run_dir / "predictions.jsonl").exists():
                    print(f"[skip] {run_dir}")
                    continue
                data, test = build_dataset(index, folds, cond, f, run_dir / "data")
                print(f"{cond} fold {f} seed {s}: test {len(test)} images")
                train_and_predict(data, test, s, run_dir, a.epochs, a.imgsz, a.model)


if __name__ == "__main__":
    main()
