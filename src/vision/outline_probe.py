"""Experiment 10b: outline probe. Is the museum signal in the SAM silhouette (experiment 10's
SilCrop) in the fossil's shape, or in how SAM cuts each museum's photos?

    python -m src.vision.outline_probe build   --data-dir D   # masks and views, experiment 10 pool
    python -m src.vision.outline_probe embed   --data-dir D   # both backbones, every view
    python -m src.vision.outline_probe analyse --data-dir D   # G0, O1 to O4 (+ --explore)

Definitions are experiment 10b sections 1 to 4. Every view is a black shape on white, cropped to
its box plus 5% and padded square (experiment 10's crop_square), JPEG quality 92. S: SAM mask.
Sm: S smoothed (Gaussian, sigma 3% of the box's longest side, threshold 0.5, holes filled).
H: convex hull of S. G: OpenCV GrabCut from S's box plus 5%, 5 iterations. Exploratory: E (moment
ellipse of S), Hrot and Erot (H and E turned so the major axis is horizontal).
"""
from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.measure import perimeter
from skimage.morphology import convex_hull_image

from src.vision.annotate_consensus import read_csv, write_csv
from src.vision.cutout_probe import (
    CROP_MARGIN,
    QUALITY,
    WHITE,
    cell_p1n,
    crop_square,
    pct,
    pool_rows,
    ratio_boot,
)
from src.vision.cutout_probe import cdir as cutout_dir
from src.vision.genus_probe import museum_cells
from src.vision.shortcut_probe import BACKBONES

VIEWS = ["S", "Sm", "H", "G"]
EXPLORE_VIEWS = ["E", "Hrot", "Erot"]
SMOOTH_SIGMA, GC_ITERS, GC_SEED = 0.03, 5, 0
G0_MIN = 0.70
LOW_SUPPORT, LOW_UPPER, LOW_REFUTE = 0.50, 0.80, 0.80     # O1
HIGH_SUPPORT, HIGH_LOWER, HIGH_REFUTE = 0.80, 0.50, 0.50  # O2, O3


def odir(data: Path) -> Path:
    return data / "_outline"


# ---------------------------------------------------------------- masks

def box(mask: np.ndarray, margin: float = 0.0) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    pad = round(margin * max(y1 - y0, x1 - x0))
    H, W = mask.shape
    return max(0, y0 - pad), min(H, y1 + pad), max(0, x0 - pad), min(W, x1 + pad)


def smooth(mask: np.ndarray) -> np.ndarray:
    y0, y1, x0, x1 = box(mask)
    sigma = SMOOTH_SIGMA * max(y1 - y0, x1 - x0)
    out = ndimage.gaussian_filter(mask.astype(np.float64), sigma) >= 0.5
    out = ndimage.binary_fill_holes(out)
    return out if out.any() else mask.copy()


def hull(mask: np.ndarray) -> np.ndarray:
    return convex_hull_image(mask)


def moments(mask: np.ndarray):
    ys, xs = np.nonzero(mask)
    c = np.array([ys.mean(), xs.mean()])
    cov = np.cov(np.vstack([ys, xs]).astype(np.float64)) + np.eye(2) * 1e-9
    return c, cov


def ellipse(mask: np.ndarray) -> np.ndarray:
    """Filled ellipse with the mask's centroid and second moments (a uniform ellipse with semi
    axis a has variance a^2 / 4 along it)."""
    c, cov = moments(mask)
    yy, xx = np.mgrid[:mask.shape[0], :mask.shape[1]]
    d = np.stack([yy - c[0], xx - c[1]], -1)
    q = np.einsum("...i,ij,...j->...", d, np.linalg.inv(4 * cov), d)
    out = q <= 1
    return out if out.any() else mask.copy()


def to_horizontal(mask: np.ndarray) -> np.ndarray:
    """Rotate so the major axis is horizontal (nearest neighbour, frame grows to fit)."""
    _, cov = moments(mask)
    w, v = np.linalg.eigh(cov)
    major = v[:, np.argmax(w)]                     # (dy, dx)
    angle = np.degrees(np.arctan2(major[0], major[1]))
    out = ndimage.rotate(mask.astype(np.uint8), angle, reshape=True, order=0) > 0
    return out if out.any() else mask.copy()


def grabcut(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """A box that reaches the frame edge is pulled in by 1 px, so GrabCut always has some
    background to learn from. If it still fails, no foreground (a blank G view)."""
    y0, y1, x0, x1 = box(mask, CROP_MARGIN)
    H, W = mask.shape
    y0, x0, y1, x1 = max(y0, 1), max(x0, 1), min(y1, H - 1), min(x1, W - 1)
    gc = np.zeros(mask.shape, np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.setRNGSeed(GC_SEED)
    try:
        cv2.grabCut(np.ascontiguousarray(img[..., ::-1]), gc,
                    (int(x0), int(y0), int(x1 - x0), int(y1 - y0)),
                    bgd, fgd, GC_ITERS, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return np.zeros_like(mask)
    return (gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def raggedness(mask: np.ndarray) -> float:
    """perimeter^2 / (4 pi area): 1 for a disc, larger for ragged or elongated shapes."""
    return float(perimeter(mask) ** 2 / (4 * np.pi * max(mask.sum(), 1)))


def sil_view(mask: np.ndarray) -> np.ndarray:
    sil = np.repeat(np.where(mask, 0, WHITE).astype(np.uint8)[..., None], 3, axis=2)
    return crop_square(sil, mask)


def make_masks(img: np.ndarray, mask: np.ndarray, explore: bool = True) -> dict[str, np.ndarray]:
    out = {"S": mask, "Sm": smooth(mask), "H": hull(mask), "G": grabcut(img, mask)}
    if not out["G"].any():                         # GrabCut found nothing: keep the frame blank
        out["G"] = np.zeros_like(mask)
    if explore:
        out["E"] = ellipse(mask)
        out["Hrot"] = to_horizontal(out["H"])
        out["Erot"] = to_horizontal(out["E"])
    return out


def save_view(mask: np.ndarray, path: Path) -> None:
    arr = sil_view(mask) if mask.any() else np.full((64, 64, 3), WHITE, np.uint8)
    Image.fromarray(arr).save(path, quality=QUALITY)


# ---------------------------------------------------------------- build / embed

def _build_one(args):
    data, i, f = args
    from src.vision.background_swap import load_pair

    img, m = load_pair(data, f)
    ms = make_masks(img, m)
    out = odir(data)
    for v, mk in ms.items():
        save_view(mk, out / v / f"{i}.jpg")
    Image.fromarray((ms["G"] * 255).astype(np.uint8)).save(out / "G_masks" / f"{i}.png")
    return [i, f, f"{iou(ms['G'], m):.4f}", f"{raggedness(m):.4f}",
            f"{raggedness(ms['G']) if ms['G'].any() else float('nan'):.4f}"]


def cmd_build(data: Path, workers: int) -> None:
    rows10 = read_csv(cutout_dir(data) / "files.csv")
    _, _, _, _, files = pool_rows(data)
    assert [r["file"] for r in rows10] == list(files)
    out = odir(data)
    for v in VIEWS + EXPLORE_VIEWS + ["G_masks"]:
        (out / v).mkdir(parents=True, exist_ok=True)
    jobs = [(data, r["id"], r["file"]) for r in rows10]
    rows = []
    with Pool(workers) as p:
        for n, r in enumerate(p.imap(_build_one, jobs, chunksize=4)):
            rows.append(r)
            if n % 100 == 0:
                print(f"  {n} of {len(jobs)}", flush=True)
    write_csv(out / "files.csv", ["id", "file", "iou_G", "rag_S", "rag_G"], rows)
    ious = np.array([float(r[2]) for r in rows])
    blank = sum(r[4] == "nan" for r in rows)
    print(f"{len(rows)} photos; IoU_G median {np.median(ious):.3f}; blank G views {blank}")


def cmd_embed(data: Path) -> None:
    import torch
    from transformers import AutoImageProcessor, AutoModel

    from src.vision.embed_specimens import BACKBONES as BB
    from src.vision.embed_specimens import embed

    ids = [r["id"] for r in read_csv(odir(data) / "files.csv")]
    for b in BACKBONES:
        mid, rev = BB[b]
        proc = AutoImageProcessor.from_pretrained(mid, revision=rev)
        model = AutoModel.from_pretrained(mid, revision=rev).to("cuda").eval()
        out = {}
        for v in VIEWS + EXPLORE_VIEWS:
            out[v] = embed([odir(data) / v / f"{i}.jpg" for i in ids], model, proc, "cuda")
            print(f"  {b} {v}: {out[v].shape}", flush=True)
        np.savez(odir(data) / f"emb_{b}.npz", ids=np.array(ids), **out)
        del model
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- analysis

def low_verdict(k: float, hi: float) -> str:
    if k <= LOW_SUPPORT and hi < LOW_UPPER:
        return "supported"
    if k >= LOW_REFUTE:
        return "refuted"
    return "inconclusive"


def high_verdict(k: float, lo: float) -> str:
    if k >= HIGH_SUPPORT and lo > HIGH_LOWER:
        return "supported"
    if k < HIGH_REFUTE:
        return "refuted"
    return "inconclusive"


def shares(xs: dict, gen, inst, groups, n_boot: int | None = None) -> dict:
    cells = museum_cells(gen, inst, groups)
    p1n = {v: cell_p1n(x, inst, groups, cells) for v, x in xs.items()}
    res = {"n_cells": len(cells), "P1n": {v: float(p.mean()) for v, p in p1n.items()},
           "P1n_per_cell": {v: p.tolist() for v, p in p1n.items()}, "K": {}}
    for v in xs:
        if v == "S":
            continue
        val, bs = ratio_boot(p1n[v], p1n["S"], **({"n": n_boot} if n_boot else {}))
        res["K"][v] = {"value": val, "ci": pct(bs)}
    return res


def decide(res: dict, g0: bool) -> dict:
    k = res["K"]
    return {"O1": low_verdict(k["Sm"]["value"], k["Sm"]["ci"][1]),
            "O2": high_verdict(k["H"]["value"], k["H"]["ci"][0]),
            "O3": high_verdict(k["G"]["value"], k["G"]["ci"][0]) if g0 else "not decided"}


def load_xs(data: Path, backbone: str, views: list[str]) -> dict:
    z = np.load(odir(data) / f"emb_{backbone}.npz")
    ids = [r["id"] for r in read_csv(odir(data) / "files.csv")]
    assert list(z["ids"]) == ids
    return {v: z[v] for v in views}


def cmd_analyse(data: Path, out_dir: Path, explore: bool) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    gen, _, inst, groups, files = pool_rows(data)
    rows = read_csv(odir(data) / "files.csv")
    assert [r["file"] for r in rows] == list(files)
    ious = np.array([float(r["iou_G"]) for r in rows])
    g0 = {"IoU_G": float(np.median(ious)), "passes": bool(np.median(ious) >= G0_MIN)}
    print(f"G0: median IoU(G, S) {g0['IoU_G']:.3f} -> {'pass' if g0['passes'] else 'FAIL'}")
    res = {"G0": g0}
    for b in BACKBONES:
        views = VIEWS + (EXPLORE_VIEWS if explore else [])
        r = shares(load_xs(data, b, views), gen, inst, groups)
        r["verdicts"] = decide(r, g0["passes"])
        res[b] = r
        print(f"== {b}: {len(gen)} photos, {r['n_cells']} genus cells")
        print("  P1n " + "  ".join(f"{v} {p:.3f}" for v, p in r["P1n"].items()))
        for v, q in r["K"].items():
            print(f"  K_{v} {q['value']:.3f} [{q['ci'][0]:.3f}, {q['ci'][1]:.3f}]")
        print("  " + "  ".join(f"{h} -> {v}" for h, v in r["verdicts"].items()), flush=True)
    if explore:
        museums = sorted(set(inst))
        rag_s = np.array([float(r["rag_S"]) for r in rows])
        rag_g = np.array([float(r["rag_G"]) for r in rows])
        res["per_museum"] = {m: {"n": int((inst == m).sum()),
                                 "IoU_G": float(np.median(ious[inst == m])),
                                 "rag_S": float(np.nanmedian(rag_s[inst == m])),
                                 "rag_G": float(np.nanmedian(rag_g[inst == m]))}
                             for m in museums}
        for m, q in res["per_museum"].items():
            print(f"  {m:6s} n {q['n']:4d}  IoU_G {q['IoU_G']:.3f}  "
                  f"ragged S {q['rag_S']:.2f} G {q['rag_G']:.2f}")
        (out_dir / "explore.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        return
    v1, v2 = (res[b]["verdicts"] for b in BACKBONES)
    o4 = "supported" if v1 == v2 else "refuted"
    print(f"O4 -> {o4}")
    res["O4"] = o4
    (out_dir / "result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["build", "embed", "analyse"])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", default="results/experiment_10b")
    ap.add_argument("--explore", action="store_true", help="section 5 views (exploratory)")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    data = Path(a.data_dir)
    if a.command == "build":
        cmd_build(data, a.workers)
    elif a.command == "embed":
        cmd_embed(data)
    else:
        cmd_analyse(data, Path(a.out_dir), a.explore)


if __name__ == "__main__":
    main()
