"""Segment the specimen in every photo of a manifest with SAM 2.

    python -m src.vision.segment_specimens --data-dir data/raw/specimen_photos/gbif_pilot

How SAM 2 is prompted (--prompt):
- box (default): Grounding DINO looks for "fossil. ruler. label." and I give SAM the best box
  labelled fossil. Naming rulers and labels gives them their own boxes, so they stop winning as
  "fossil". If no fossil box clears the threshold, it falls back to the click.
- click: one positive click at the image center. This was my first version. In the 60-photo test
  it gave tiny masks on 20% of photos, because the center often lands on matrix, a ruler or the
  edge of a small specimen.

SAM returns three candidate masks and I keep the one it scores highest, then its largest connected
piece. Outputs, next to the photos in <data-dir>/_seg/:

- masks/<label>/<id>.png   binary mask
- cutouts/<label>/<id>.jpg specimen on a plain white background
- segmentation.csv         per-photo stats and quality flags
- review_grid_<n>.jpg      random sample of overlays for eyeballing

Flags I care about before trusting a mask:
- tiny:  mask under 2% of the frame, the click probably hit background or a scale bar
- huge:  mask over 90% of the frame, SAM grabbed the whole tray or background
- edge:  mask touches the image border on 3 or more sides

Shape numbers (area fraction, aspect ratio, solidity, eccentricity) are in pixels and unitless
ratios. No scale bar parsing yet, so no millimetres.
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from skimage.measure import label as cc_label
from skimage.measure import regionprops

SAM_ID = "facebook/sam2.1-hiera-large"
DET_ID = "IDEA-Research/grounding-dino-base"
DET_TEXT = "fossil. ruler. label."
DET_THRESHOLD = 0.25


def largest_component(mask: np.ndarray) -> np.ndarray:
    lab = cc_label(mask)
    if lab.max() == 0:
        return mask
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    return lab == sizes.argmax()


def shape_stats(mask: np.ndarray) -> dict:
    h, w = mask.shape
    frac = float(mask.mean())
    border = sum([mask[0].any(), mask[-1].any(), mask[:, 0].any(), mask[:, -1].any()])
    out = {"mask_fraction": round(frac, 4), "border_sides": int(border),
           "flag_tiny": frac < 0.02, "flag_huge": frac > 0.90, "flag_edge": border >= 3}
    props = regionprops(mask.astype(np.uint8))
    if props:
        p = props[0]
        out.update({"aspect_ratio": round(p.major_axis_length / max(p.minor_axis_length, 1), 3),
                    "solidity": round(float(p.solidity), 4),
                    "eccentricity": round(float(p.eccentricity), 4)})
    return out


def find_fossil_box(img: Image.Image, det, det_proc, device: str) -> tuple[list | None, float]:
    """Best Grounding DINO box labelled fossil, as [x0, y0, x1, y1] in pixels, and its score."""
    inputs = det_proc(images=img, text=DET_TEXT, return_tensors="pt").to(device)
    with torch.inference_mode():
        o = det(**inputs)
    r = det_proc.post_process_grounded_object_detection(
        o, inputs["input_ids"], threshold=DET_THRESHOLD, text_threshold=DET_THRESHOLD,
        target_sizes=[img.size[::-1]])[0]
    names = [str(n) for n in r.get("text_labels", r.get("labels"))]
    boxes = [[float(v) for v in b] for b in r["boxes"]]
    scores = [float(x) for x in r["scores"]]
    # Grounding DINO sometimes calls a ruler "fossil" as well as "ruler". If a fossil box sits
    # on the same spot as a ruler or label box that scores higher, I don't trust it.
    others = [(b, sc) for b, sc, n in zip(boxes, scores, names) if "fossil" not in n]
    best, best_s = None, 0.0
    for box, sc, name in zip(boxes, scores, names):
        if "fossil" not in name or sc <= best_s:
            continue
        if any(iou(box, ob) > 0.6 and osc > sc for ob, osc in others):
            continue
        best, best_s = [round(v, 1) for v in box], sc
    return best, round(best_s, 4)


def iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def review_grid(items: list[tuple[Path, Path]], dest: Path, n: int = 48, tile: int = 256) -> None:
    cols = 8
    rows = (min(n, len(items)) + cols - 1) // cols
    grid = Image.new("RGB", (cols * tile, rows * tile), "white")
    for i, (img_p, mask_p) in enumerate(items[:n]):
        img = Image.open(img_p).convert("RGB")
        m = np.array(Image.open(mask_p)) > 0
        arr = np.array(img)
        arr[m] = (0.55 * arr[m] + 0.45 * np.array([0, 255, 0])).astype(np.uint8)
        t = Image.fromarray(arr)
        t.thumbnail((tile, tile))
        grid.paste(t, ((i % cols) * tile, (i // cols) * tile))
        ImageDraw.Draw(grid).text(((i % cols) * tile + 4, (i // cols) * tile + 4),
                                  img_p.parent.name[:14], fill=(255, 0, 0))
    grid.save(dest, quality=88)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--review", type=int, default=48, help="photos in the review grid")
    ap.add_argument("--prompt", choices=["box", "click"], default="box")
    ap.add_argument("--out-name", default="_seg", help="output folder name inside data-dir")
    args = ap.parse_args()
    data = Path(args.data_dir)
    out = data / args.out_name
    with open(data / "manifest.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    from transformers import Sam2Model, Sam2Processor

    device = "cuda"
    proc = Sam2Processor.from_pretrained(SAM_ID)
    model = Sam2Model.from_pretrained(SAM_ID).to(device).eval()
    if args.prompt == "box":
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        det_proc = AutoProcessor.from_pretrained(DET_ID)
        det = AutoModelForZeroShotObjectDetection.from_pretrained(DET_ID).to(device).eval()

    results, pairs = [], []
    for i, row in enumerate(rows):
        img_p = data / row["file"]
        mask_p = out / "masks" / Path(row["file"]).with_suffix(".png")
        cut_p = out / "cutouts" / row["file"]
        img = Image.open(img_p).convert("RGB")
        w, h = img.size
        box, det_score = (find_fossil_box(img, det, det_proc, device) if args.prompt == "box"
                          else (None, 0.0))
        if box is not None:
            inputs = proc(images=img, input_boxes=[[box]], return_tensors="pt").to(device)
        else:
            inputs = proc(images=img, input_points=[[[[w // 2, h // 2]]]], input_labels=[[[1]]],
                          return_tensors="pt").to(device)
        with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16):
            o = model(**inputs)
        masks = proc.post_process_masks(o.pred_masks.float().cpu(), inputs["original_sizes"])[0]
        scores = o.iou_scores.float().cpu().squeeze()
        best = int(scores.argmax())
        mask = largest_component(masks[0, best].numpy().astype(bool))

        mask_p.parent.mkdir(parents=True, exist_ok=True)
        cut_p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray((mask * 255).astype(np.uint8)).save(mask_p)
        arr = np.array(img)
        arr[~mask] = 255
        Image.fromarray(arr).save(cut_p, quality=92)

        results.append({"file": row["file"], "label": row["label"],
                        "institution": row["institution"],
                        "prompt": "box" if box is not None else "click",
                        "det_score": det_score, "sam_score": round(float(scores[best]), 4),
                        **shape_stats(mask)})
        pairs.append((img_p, mask_p))
        if (i + 1) % 250 == 0:
            print(f"  {i + 1}/{len(rows)}", flush=True)

    keys = list(dict.fromkeys(k for r in results for k in r))
    with open(out / "segmentation.csv", "w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(results)
    random.Random(0).shuffle(pairs)
    review_grid(pairs, out / f"review_grid_{args.review}.jpg", n=args.review)

    n = len(results)
    nb = sum(r['prompt'] == 'box' for r in results)
    print(f"box prompts {nb} / {n}, rest fell back to click")
    for flag in ("flag_tiny", "flag_huge", "flag_edge"):
        k = sum(r[flag] for r in results)
        print(f"{flag:<10} {k:>5} / {n}  ({100 * k / max(n, 1):.1f}%)")
    print(f"masks, cutouts and segmentation.csv in {out}")


if __name__ == "__main__":
    main()
