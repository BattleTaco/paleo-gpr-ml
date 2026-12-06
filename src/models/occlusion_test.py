"""Which echo does the void-trained detector rely on? Occlusion test (exploratory, note 15).

For each fold's void-trained detector (seed 0) on its own held-out 800 MHz cells, one horizontal
band of the image is set to zero amplitude (pixel 127 on the signed map) and the detector rerun:

- ``top``: rows within half a period of the top echo (apex time, ``apex_point``).
- ``base``: rows within half a period of the base echo, top + 4R sqrt(eps_target)/c (the A6
  model, ``scripts/check_base_echo_model.py``). Reported for r < 0 only: for voids and r > 0
  the base echo sits inside the top band.

Score = the highest confidence among boxes that contain the apex column (0 if none). Output:
``results/tables/occlusion_void.csv`` (per image) and a summary per (target, band) printed.
Runs on CPU so it can share the machine with training.

    python -m src.models.occlusion_test
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.config import PROCESSED_DATA_DIR, RESULTS_DIR
from src.data.forward_model_1d import C_M_PER_NS
from src.data.process_gprmax_output import apex_point, merged_bscan_path, read_merged_bscan

TARGETS = ("void", "rp020", "rm020", "rm030")
NEUTRAL = 127  # zero amplitude on the signed 0..255 map


def column_score(res, apex_x_px: float) -> float:
    b = res.boxes
    if b is None or len(b) == 0:
        return 0.0
    xyxy, conf = b.xyxy.cpu().numpy(), b.conf.cpu().numpy()
    ok = (xyxy[:, 0] <= apex_x_px) & (apex_x_px <= xyxy[:, 2])
    return float(conf[ok].max()) if ok.any() else 0.0


def band_rows(t_ns: float, half_ns: float, n_samples: int, dt_ns: float, size: int) -> slice:
    scale = size / (n_samples * dt_ns)
    return slice(
        max(int((t_ns - half_ns) * scale), 0), min(int((t_ns + half_ns) * scale) + 1, size)
    )


def main() -> None:
    from PIL import Image
    from ultralytics import YOLO

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--images", type=Path, default=PROCESSED_DATA_DIR / "synthetic" / "a1_full_images"
    )
    p.add_argument("--raw-dir", type=Path, default=PROCESSED_DATA_DIR / "synthetic" / "a1_full")
    p.add_argument("--folds", type=Path, default=RESULTS_DIR / "tables" / "a1_full_folds.csv")
    p.add_argument("--cond", default="void")
    p.add_argument("--imgsz", type=int, default=416)
    a = p.parse_args()
    fold_of = {r["scene_id"]: int(r["fold"]) for r in csv.DictReader(a.folds.open())}
    rows_by = defaultdict(dict)
    for r in csv.DictReader((a.raw_dir / "manifest.csv").open()):
        if r["freq_mhz"] == "800.0" and r["target_type"] in TARGETS:
            rows_by[r["scene_id"]][r["target_type"]] = r
    out = []
    for f in sorted(set(fold_of.values())):
        weights = RESULTS_DIR / "transfer_cv" / a.cond / f"fold{f}" / "seed0" / "train" / "weights"
        det = YOLO(str(weights / "best.pt"))
        for cell in sorted(c for c in rows_by if fold_of.get(c) == f):
            for tt, row in rows_by[cell].items():
                stem = Path(row["in_file"]).stem
                b, dt = read_merged_bscan(merged_bscan_path(a.raw_dir, stem))
                n, dt_ns = b.shape[0], dt * 1e9
                ax, ay = apex_point(row, n, dt)
                t_top = ay * n * dt_ns
                period = 1e3 / float(row["freq_mhz"])
                lens = 4 * float(row["radius_m"]) * np.sqrt(float(row["eps_target"])) / C_M_PER_NS
                img = np.asarray(Image.open(a.images / tt / "images" / f"{stem}.png").convert("L"))
                bands = {"none": None, "top": t_top}
                if float(row["r_target"]) < 0:
                    bands["base"] = t_top + lens
                for band, t_ns in bands.items():
                    x = img.copy()
                    if t_ns is not None:
                        x[band_rows(t_ns, period / 2, n, dt_ns, a.imgsz)] = NEUTRAL
                    rgb = np.repeat(x[..., None], 3, axis=2)
                    res = det.predict(rgb, imgsz=a.imgsz, conf=0.001, device="cpu", verbose=False)[
                        0
                    ]
                    out.append(
                        {
                            "fold": f,
                            "cell": cell,
                            "host": row["host_name"],
                            "target": tt,
                            "band": band,
                            "score": column_score(res, ax * a.imgsz),
                        }
                    )
    path = RESULTS_DIR / "tables" / f"occlusion_{a.cond}.csv"
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    base = {(r["cell"], r["target"]): r["score"] for r in out if r["band"] == "none"}
    summ = defaultdict(list)
    for r in out:
        if r["band"] != "none":
            ref = base[(r["cell"], r["target"])]
            summ[(r["target"], r["band"])].append((ref, r["score"]))
    for (tt, band), v in sorted(summ.items()):
        ref, sc = np.array(v).T
        print(
            f"{tt:6s} mask {band:4s}: score {np.median(ref):.2f} -> {np.median(sc):.2f} "
            f"(median), kept {np.median(sc / np.maximum(ref, 1e-6)):.0%} of it, n {len(v)}"
        )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
