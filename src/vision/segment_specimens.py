"""Segment the specimen in every photo of a manifest with SAM 2.

    python -m src.vision.segment_specimens --data-dir data/raw/specimen_photos/gbif_pilot

How SAM 2 is prompted (--prompt box, the default), first step that gives a box wins:
1. box: Grounding DINO looks for "fossil. ruler. label." and SAM gets the best box labelled
   fossil. Naming rulers and labels gives them their own boxes, so they stop winning as "fossil".
2. box_low: the same, with the fossil threshold dropped from 0.25 to 0.15.
3. contrast: the backdrop colour is the median of a thin strip around the border. Pixels far from
   it, outside any ruler or label box, are foreground, and SAM gets the box of the largest piece.
   This catches amber and small specimens on plain white or black backdrops.
4. click: one positive click at the image center (--prompt click forces this). In the first mask
   gate every click mask was rated partial or bad, mostly backdrop.

SAM returns three candidate masks. I take the highest scoring one that passes mask_ok (not
touching 3 or more borders, which is backdrop or a whole slab filling the frame; under half of it
inside ruler or label boxes; at least 0.2% of the frame), then its largest connected piece. If no
candidate passes, the best one is kept and mask_ok is False, and the photo is left out of the
cutout comparison. Outputs, next to the photos in <data-dir>/_seg/:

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
from scipy import ndimage
from skimage.measure import label as cc_label
from skimage.measure import regionprops

SAM_ID = "facebook/sam2.1-hiera-large"
DET_ID = "IDEA-Research/grounding-dino-base"
DET_TEXT = "fossil. ruler. label."
DET_THRESHOLD = 0.25
LOW_THRESHOLD = 0.15
BG_DIST, BORDER_STRIP = 40.0, 0.03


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


def detect(img: Image.Image, det, det_proc, device: str) -> list[tuple[str, list, float]]:
    """Every Grounding DINO box at or above LOW_THRESHOLD, as (name, [x0, y0, x1, y1], score)."""
    inputs = det_proc(images=img, text=DET_TEXT, return_tensors="pt").to(device)
    with torch.inference_mode():
        o = det(**inputs)
    r = det_proc.post_process_grounded_object_detection(
        o, inputs["input_ids"], threshold=LOW_THRESHOLD, text_threshold=LOW_THRESHOLD,
        target_sizes=[img.size[::-1]])[0]
    names = [str(n) for n in r.get("text_labels", r.get("labels"))]
    return [(n, [float(v) for v in b], float(sc))
            for n, b, sc in zip(names, r["boxes"], r["scores"])]


def is_fossil(name: str) -> bool:
    """A box named only fossil. Grounding DINO can name one box "fossil ruler"; that is neither."""
    return "fossil" in name and "ruler" not in name and "label" not in name


def find_fossil_box(dets: list, min_score: float) -> tuple[list | None, float]:
    """Best box labelled fossil at or above min_score, and its score."""
    # Grounding DINO sometimes calls a ruler "fossil" as well as "ruler". If a fossil box sits
    # on the same spot as a ruler or label box that scores higher, I don't trust it.
    others = [(b, sc) for n, b, sc in dets if not is_fossil(n)]
    best, best_s = None, 0.0
    for name, box, sc in dets:
        if not is_fossil(name) or sc < min_score or sc <= best_s:
            continue
        if any(iou(box, ob) > 0.6 and osc > sc for ob, osc in others):
            continue
        best, best_s = [round(v, 1) for v in box], sc
    return best, round(best_s, 4)


def overlap(a: list[float], b: list[float]) -> float:
    """Intersection over the smaller box: 1.0 when one box sits inside the other."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / small if small > 0 else 0.0


def prop_boxes(dets: list, size: tuple[int, int], fossil: list | None) -> list[list]:
    """Boxes named only ruler or label. A box named "fossil ruler" is left out: on the first gate
    sample it was the specimen once and the label once. Also left out: boxes over half the frame
    (the detector sometimes boxes the whole photo as "ruler") and boxes that mostly overlap the
    fossil box I kept (a "ruler" box around the whole slab, a label stuck on the specimen)."""
    w, h = size
    out = []
    for n, b, _ in dets:
        if "fossil" in n or (b[2] - b[0]) * (b[3] - b[1]) > 0.5 * w * h:
            continue
        if fossil is not None and overlap(b, fossil) > 0.6:
            continue
        out.append(b)
    return out


def contrast_box(img: Image.Image, props: list[list]) -> list | None:
    """Box around the largest region that differs from the backdrop, props blanked out."""
    small = img.copy()
    small.thumbnail((512, 512))
    a = np.asarray(small).astype(np.float32)
    h, w = a.shape[:2]
    k = max(2, round(BORDER_STRIP * min(h, w)))
    strip = np.concatenate([a[:k].reshape(-1, 3), a[-k:].reshape(-1, 3),
                            a[:, :k].reshape(-1, 3), a[:, -k:].reshape(-1, 3)])
    fg = np.linalg.norm(a - np.median(strip, axis=0), axis=2) > BG_DIST
    sx, sy = w / img.width, h / img.height
    for b in props:
        fg[int(b[1] * sy):int(np.ceil(b[3] * sy)), int(b[0] * sx):int(np.ceil(b[2] * sx))] = False
    fg = ndimage.binary_opening(fg, iterations=2)
    lab, n = ndimage.label(fg)
    best, best_area = None, 0.001 * h * w
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        ys, xs = sl
        if (ys.start == 0) + (ys.stop == h) + (xs.start == 0) + (xs.stop == w) >= 2:
            continue
        area = int((lab[sl] == i).sum())
        if area > best_area:
            best, best_area = (xs.start, ys.start, xs.stop, ys.stop), area
    if best is None:
        return None
    pad = 0.02 * max(w, h)
    x0, y0, x1, y1 = best
    return [round(max(0, x0 - pad) / sx, 1), round(max(0, y0 - pad) / sy, 1),
            round(min(w, x1 + pad) / sx, 1), round(min(h, y1 + pad) / sy, 1)]


def mask_ok(mask: np.ndarray, props: list[list]) -> bool:
    """False for a mask that is backdrop, a frame-filling slab, mostly a prop, or a speck."""
    area = mask.sum()
    if area < 0.002 * mask.size:
        return False
    if sum([mask[0].any(), mask[-1].any(), mask[:, 0].any(), mask[:, -1].any()]) >= 3:
        return False
    in_props = np.zeros_like(mask)
    for b in props:
        in_props[int(b[1]):int(np.ceil(b[3])), int(b[0]):int(np.ceil(b[2]))] = True
    return (mask & in_props).sum() <= 0.5 * area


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
    ap.add_argument("--only", help="csv with a file column: segment just those photos")
    args = ap.parse_args()
    data = Path(args.data_dir)
    out = data / args.out_name
    with open(data / "manifest.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if args.only:
        with open(args.only, encoding="utf-8", newline="") as f:
            only = {r["file"] for r in csv.DictReader(f)}
        rows = [r for r in rows if r["file"] in only]

    from transformers import Sam2Model, Sam2Processor

    device = "cuda"
    proc = Sam2Processor.from_pretrained(SAM_ID)
    model = Sam2Model.from_pretrained(SAM_ID).to(device).eval()
    det = det_proc = None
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
        dets = detect(img, det, det_proc, device) if args.prompt == "box" else []
        prompt, box, det_score, props = "click", None, 0.0, []
        if args.prompt == "box":
            for name, thr in (("box", DET_THRESHOLD), ("box_low", LOW_THRESHOLD)):
                box, det_score = find_fossil_box(dets, thr)
                if box is not None:
                    prompt = name
                    break
            props = prop_boxes(dets, img.size, box)
            if box is None:
                box = contrast_box(img, props)
                prompt = "contrast" if box is not None else "click"
        if box is not None:
            inputs = proc(images=img, input_boxes=[[box]], return_tensors="pt").to(device)
        else:
            inputs = proc(images=img, input_points=[[[[w // 2, h // 2]]]], input_labels=[[[1]]],
                          return_tensors="pt").to(device)
        with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16):
            o = model(**inputs)
        masks = proc.post_process_masks(o.pred_masks.float().cpu(), inputs["original_sizes"])[0]
        scores = o.iou_scores.float().cpu().squeeze()
        cands = [largest_component(masks[0, j].numpy().astype(bool))
                 for j in scores.argsort(descending=True).tolist()]
        oks = [mask_ok(m, props) for m in cands]
        pick = oks.index(True) if any(oks) else 0
        best = int(scores.argsort(descending=True)[pick])
        mask = cands[pick]

        mask_p.parent.mkdir(parents=True, exist_ok=True)
        cut_p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray((mask * 255).astype(np.uint8)).save(mask_p)
        arr = np.array(img)
        arr[~mask] = 255
        Image.fromarray(arr).save(cut_p, quality=92)

        results.append({"file": row["file"], "label": row["label"],
                        "institution": row["institution"],
                        "prompt": prompt, "mask_ok": oks[pick],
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
    for p in ("box", "box_low", "contrast", "click"):
        print(f"prompt {p:<9}{sum(r['prompt'] == p for r in results):>6} / {n}")
    print(f"mask_ok False {sum(not r['mask_ok'] for r in results):>5} / {n}")
    for flag in ("flag_tiny", "flag_huge", "flag_edge"):
        k = sum(r[flag] for r in results)
        print(f"{flag:<10} {k:>5} / {n}  ({100 * k / max(n, 1):.1f}%)")
    print(f"masks, cutouts and segmentation.csv in {out}")


if __name__ == "__main__":
    main()
