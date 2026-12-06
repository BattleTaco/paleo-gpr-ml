"""A7 part 2: antenna B-scans through the 25 main void-trained detectors (P4 box slide, P5 hit).

Images follow the registered rule: raw B-scan (direct coupling kept, as in A1), sign set so the
null's largest-magnitude sample has the sign of the A1 null's for the same cell at 800 MHz, then
the A1 pipeline (t^2 gain, 99th-percentile clip, 416 px). The apex column is the image centre
(the traces are symmetric about it). Per detector and image, the highest-confidence box that
contains the apex column is kept (score 0 if none).

    python -m src.models.antenna_bscan_detect   # writes results/tables/a7_bscan_detect.csv
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.config import PROCESSED_DATA_DIR, RESULTS_DIR
from src.data.antenna_check import T_WINDOW_S, WORK, bscan_dir, cells_from_manifest, read_bscan
from src.data.process_gprmax_output import (
    merged_bscan_path,
    read_merged_bscan,
    time_gain,
    to_uint8_image,
)

A1 = PROCESSED_DATA_DIR / "synthetic" / "a1_full"
KINDS = ("gssi1500", "mala1200")
TARGETS = ("null", "void", "rm020", "rm030")
SIZE = 416


def a1_null_sign(host: str, tag: str) -> float:
    for r in csv.DictReader((A1 / "manifest.csv").open()):
        stem = Path(r["in_file"]).stem
        if r["target_type"] == "null" and r["freq_mhz"] == "800.0" and stem.startswith(tag):
            b, _ = read_merged_bscan(merged_bscan_path(A1, stem))
            return float(np.sign(b.flat[np.argmax(np.abs(b))]))
    raise FileNotFoundError(f"no A1 800 MHz null for {tag}")


def image(bscan: np.ndarray) -> np.ndarray:
    from PIL import Image

    img = to_uint8_image(time_gain(bscan))
    return np.asarray(Image.fromarray(img).resize((SIZE, SIZE), Image.Resampling.BILINEAR))


def best_in_column(res, col_px: float) -> dict:
    b = res.boxes
    if b is not None and len(b):
        xyxy, conf = b.xyxy.cpu().numpy(), b.conf.cpu().numpy()
        ok = np.flatnonzero((xyxy[:, 0] <= col_px) & (col_px <= xyxy[:, 2]))
        if ok.size:
            k = ok[np.argmax(conf[ok])]
            to_ns = T_WINDOW_S * 1e9 / SIZE
            y0, y1 = xyxy[k, 1] * to_ns, xyxy[k, 3] * to_ns
            return {
                "score": float(conf[k]),
                "top_ns": y0,
                "bottom_ns": y1,
                "centre_ns": (y0 + y1) / 2,
            }
    return {"score": 0.0, "top_ns": np.nan, "bottom_ns": np.nan, "centre_ns": np.nan}


def main() -> None:
    import argparse

    from PIL import Image
    from ultralytics import YOLO

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cond", default="void", help="detector set under results/transfer_cv")
    ap.add_argument("--suffix", default="", help="appended to the output table name")
    a = ap.parse_args()
    cells = [
        c
        for c in cells_from_manifest(A1 / "manifest.csv", hosts=("limestone",), targets=TARGETS)
        if bscan_dir(c, KINDS[0]).exists()
    ]
    tag = cells[0].tag
    ref = a1_null_sign(cells[0].host, tag)
    images = {}
    img_dir = WORK / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for kind in KINDS:
        null = next(c for c in cells if c.target == "null")
        bn, _ = read_bscan(null, kind)
        sign = ref * np.sign(bn.flat[np.argmax(np.abs(bn))])
        for c in cells:
            b, _ = read_bscan(c, kind)
            images[(kind, c.target)] = image(sign * b)
            Image.fromarray(images[(kind, c.target)]).save(img_dir / f"{kind}__{c.target}.png")
    rows = []
    for w in sorted(
        (RESULTS_DIR / "transfer_cv" / a.cond).glob("fold*/seed*/train/weights/best.pt")
    ):
        det = YOLO(str(w))
        fold, seed = w.parts[-5], w.parts[-4]
        for (kind, tt), img in images.items():
            rgb = np.repeat(img[..., None], 3, axis=2)
            res = det.predict(rgb, imgsz=SIZE, conf=0.001, device="cpu", verbose=False)[0]
            rows.append(
                {"fold": fold, "seed": seed, "source": kind, "target": tt}
                | best_in_column(res, SIZE / 2)
            )
    out = RESULTS_DIR / "tables" / f"a7_bscan_detect{a.suffix}.csv"
    with out.open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    agg = defaultdict(list)
    for r in rows:
        agg[(r["source"], r["target"])].append(r)
    for (kind, tt), rs in sorted(agg.items()):
        sc = np.array([r["score"] for r in rs])
        cen = np.array([r["centre_ns"] for r in rs])
        q = np.nanpercentile(cen, [25, 50, 75]) if np.isfinite(cen).any() else [np.nan] * 3
        print(
            f"{kind:9s} {tt:6s} score median {np.median(sc):.3f}  box centre {q[1]:.2f} ns "
            f"(IQR {q[0]:.2f} to {q[2]:.2f}), boxes {np.isfinite(cen).sum()}/{len(rs)}"
        )
    print(f"wrote {out}; images in {img_dir}")


if __name__ == "__main__":
    main()
