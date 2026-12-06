"""Experiment 10: cutout probe. How much of the within-genus museum signal survives when only the
fossil (cutout) or only the setup (background) is left?

    python -m src.vision.cutout_probe build   --data-dir D   # views of the 09b pool
    python -m src.vision.cutout_probe embed   --data-dir D   # both backbones, every view
    python -m src.vision.cutout_probe analyse --data-dir D   # D0, M1 to M3 (+ exploratory)

Definitions are experiment 10 sections 1 to 4. Views, each resized to longest side 1024 and saved
as JPEG quality 92: F full, C cutout (outside the mask white, no crop), B background only (the
mask dilated by 2% of the longest side, white). Exploratory: Ccrop (C cropped to the mask's box
plus 5%, padded square with white) and Cgw (C with grey-world white balance on the fossil).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from src.vision.annotate_consensus import read_csv, write_csv
from src.vision.genus_probe import eligible, museum_cells, museum_preds
from src.vision.shortcut_probe import (
    BACKBONES,
    BOOT_SEED,
    CHUNK,
    FOLD_SEEDS,
    N_BOOT,
    balanced_acc,
    group_weights,
    oof_predict,
)

VIEWS = ["F", "C", "B"]
EXPLORE_VIEWS = ["Ccrop", "Cgw"]
DILATE, CROP_MARGIN, QUALITY, WHITE = 0.02, 0.05, 92, 255
D0_MIN = 0.80
M1_SUPPORT, M1_UPPER, M1_REFUTE = 0.50, 0.80, 0.80
M2_SUPPORT, M2_LOWER, M2_REFUTE = 0.80, 0.50, 0.50


def cdir(data: Path) -> Path:
    return data / "_cutout"


# ---------------------------------------------------------------- views

def make_views(img: np.ndarray, mask: np.ndarray) -> dict[str, np.ndarray]:
    m = mask[..., None]
    c = np.where(m, img, WHITE).astype(np.uint8)
    it = max(1, round(DILATE * max(mask.shape)))
    dil = ndimage.binary_dilation(mask, iterations=it)[..., None]
    b = np.where(dil, WHITE, img).astype(np.uint8)
    return {"F": img.copy(), "C": c, "B": b, "Ccrop": crop_square(c, mask),
            "Cgw": grey_world(img, mask)}


def crop_square(c: np.ndarray, mask: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    pad = round(CROP_MARGIN * max(y1 - y0, x1 - x0))
    H, W = mask.shape
    crop = c[max(0, y0 - pad):min(H, y1 + pad), max(0, x0 - pad):min(W, x1 + pad)]
    s = max(crop.shape[:2])
    out = np.full((s, s, 3), WHITE, np.uint8)
    oy, ox = (s - crop.shape[0]) // 2, (s - crop.shape[1]) // 2
    out[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
    return out


def grey_world(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Cutout whose fossil pixels are rescaled so each channel's mean equals their grey mean."""
    px = img[mask].astype(np.float64)
    mean = px.mean(0)
    gain = mean.mean() / np.maximum(mean, 1e-6)
    out = np.full_like(img, WHITE)
    out[mask] = np.clip(px * gain, 0, 255).astype(np.uint8)
    return out


def pool_rows(data: Path):
    """Experiment 07 analysis rows inside the 09b pool, then 07's eligibility on that subset.
    Returns (genus, class, museum, group, file) arrays."""
    import src.vision.background_swap as bs

    bs.EXP.update(bs.EXPS["09b"])
    _, gen, inst, groups, files = bs.load(data, "dinov2")
    pool = bs.pool(data)
    keep = np.array([f in pool for f in files])
    gen, inst, groups, files = gen[keep], inst[keep], groups[keep], files[keep]
    ok = eligible(gen, inst, groups)
    gen, inst, groups, files = gen[ok], inst[ok], groups[ok], files[ok]
    cls = np.array([g.split("|")[0] for g in gen])
    return gen, cls, inst, groups, files


def cmd_build(data: Path) -> None:
    from src.vision.background_swap import load_pair

    gen, _, inst, _, files = pool_rows(data)
    out = cdir(data)
    for v in VIEWS + EXPLORE_VIEWS:
        (out / v).mkdir(parents=True, exist_ok=True)
    rows = []
    for i, f in enumerate(files):
        img, m = load_pair(data, str(f))
        for v, arr in make_views(img, m).items():
            Image.fromarray(arr).save(out / v / f"{i:05d}.jpg", quality=QUALITY)
        rows.append([f"{i:05d}", f])
        if i % 250 == 0:
            print(f"  {i} of {len(files)}", flush=True)
    write_csv(out / "files.csv", ["id", "file"], rows)
    print(f"{len(files)} photos, {len(set(gen))} genera, museums {sorted(set(inst))}")


def cmd_embed(data: Path) -> None:
    import torch
    from transformers import AutoImageProcessor, AutoModel

    from src.vision.embed_specimens import BACKBONES as BB
    from src.vision.embed_specimens import embed

    ids = [r["id"] for r in read_csv(cdir(data) / "files.csv")]
    for b in BACKBONES:
        mid, rev = BB[b]
        proc = AutoImageProcessor.from_pretrained(mid, revision=rev)
        model = AutoModel.from_pretrained(mid, revision=rev).to("cuda").eval()
        out = {}
        for v in VIEWS + EXPLORE_VIEWS:
            out[v] = embed([cdir(data) / v / f"{i}.jpg" for i in ids], model, proc, "cuda")
            print(f"  {b} {v}: {out[v].shape}", flush=True)
        np.savez(cdir(data) / f"emb_{b}.npz", ids=np.array(ids), **out)
        del model
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- analysis

def norm_ba(ba: float, k: int) -> float:
    return (ba - 1 / k) / (1 - 1 / k)


def cell_p1n(x, inst, groups, cells) -> np.ndarray:
    """Per museum cell: normalised museum balanced accuracy, fold-seed mean (experiment 07)."""
    preds = museum_preds(x, inst, groups, cells)
    ones = np.ones(len(inst))
    return np.array([norm_ba(float(np.mean([balanced_acc(ones[rows], inst[rows],
                                                         p[j] == inst[rows]) for p in preds])), k)
                     for j, (_, rows, k) in enumerate(cells)])


def genus_cells(cls, gen) -> list[tuple]:
    """(class, rows, k) for classes with at least 2 genera in the pool."""
    out = []
    for c in np.unique(cls):
        rows = np.flatnonzero(cls == c)
        k = len(set(gen[rows]))
        if k >= 2:
            out.append((c, rows, k))
    return out


def genus_preds(x, gen, groups, gcells) -> list[list[np.ndarray]]:
    return [[oof_predict(x[rows], gen[rows], groups[rows], s, "logreg") for _, rows, _ in gcells]
            for s in FOLD_SEEDS]


def genus_stat(w, gen, gcells, preds) -> np.ndarray:
    """Mean over classes of normalised genus balanced accuracy (fold-seed mean). w: B x n or n."""
    out = []
    for j, (_, rows, k) in enumerate(gcells):
        y = gen[rows]
        ba = np.mean([balanced_acc(w[..., rows], y, p[j] == y) for p in preds], 0)
        out.append((ba - 1 / k) / (1 - 1 / k))
    return np.mean(out, axis=0)


def ratio_boot(num: np.ndarray, den: np.ndarray, n: int = N_BOOT, seed: int = BOOT_SEED):
    """Ratio of cell means, bootstrap over genus cells (whole cells with replacement)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), (n, len(num)))
    return float(num.mean() / den.mean()), num[idx].mean(1) / den[idx].mean(1)


def pct(v: np.ndarray) -> list[float]:
    lo, hi = np.nanpercentile(v, [2.5, 97.5])
    return [float(lo), float(hi)]


def m1_verdict(r: float, hi: float) -> str:
    if r <= M1_SUPPORT and hi < M1_UPPER:
        return "supported"
    if r >= M1_REFUTE:
        return "refuted"
    return "inconclusive"


def m2_verdict(r: float, lo: float) -> str:
    if r >= M2_SUPPORT and lo > M2_LOWER:
        return "supported"
    if r < M2_REFUTE:
        return "refuted"
    return "inconclusive"


def analyse_views(xs: dict, gen, cls, inst, groups, n_boot: int = N_BOOT,
                  chunk: int = CHUNK) -> dict:
    """Everything after loading; xs maps view -> embeddings (rows aligned with gen etc.)."""
    cells = museum_cells(gen, inst, groups)
    gcells = genus_cells(cls, gen)
    p1n = {v: cell_p1n(x, inst, groups, cells) for v, x in xs.items()}
    res = {"n_photos": int(len(gen)), "n_cells": len(cells), "n_classes": len(gcells),
           "cells": [c[0] for c in cells], "P1n_per_cell": {v: p.tolist() for v, p in p1n.items()},
           "P1n": {v: float(p.mean()) for v, p in p1n.items()}, "R": {}}
    for v in xs:
        if v == "F":
            continue
        r, bs = ratio_boot(p1n[v], p1n["F"], n_boot)
        res["R"][v] = {"value": r, "ci": pct(bs)}
    # genus guard D0: same group-weight draw for F and C, strata class
    gp = {v: genus_preds(xs[v], gen, groups, gcells) for v in ("F", "C")}
    ones = np.ones(len(gen))
    gF, gC = (float(genus_stat(ones, gen, gcells, gp[v])) for v in ("F", "C"))
    rng, qs = np.random.default_rng(BOOT_SEED), []
    for start in range(0, n_boot, chunk):
        w = group_weights(rng, min(chunk, n_boot - start), cls, groups)
        qs.append(genus_stat(w, gen, gcells, gp["C"]) / genus_stat(w, gen, gcells, gp["F"]))
    res["genus"] = {"F": gF, "C": gC, "Q_C": gC / gF, "ci": pct(np.concatenate(qs)),
                    "passes": bool(gC / gF >= D0_MIN)}
    res["M1"] = {**res["R"]["C"], "verdict": m1_verdict(res["R"]["C"]["value"],
                                                        res["R"]["C"]["ci"][1])}
    res["M2"] = {**res["R"]["B"], "verdict": m2_verdict(res["R"]["B"]["value"],
                                                        res["R"]["B"]["ci"][0])}
    return res


def m3_verdict(r1: dict, r2: dict) -> str:
    same = all(r1[k]["verdict"] == r2[k]["verdict"] for k in ("M1", "M2"))
    return "supported" if same else "refuted"


def load_xs(data: Path, backbone: str, views: list[str]) -> dict:
    z = np.load(cdir(data) / f"emb_{backbone}.npz")
    ids = [r["id"] for r in read_csv(cdir(data) / "files.csv")]
    assert list(z["ids"]) == ids
    return {v: z[v] for v in views}


def cmd_analyse(data: Path, out_dir: Path, explore: bool) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    gen, cls, inst, groups, files = pool_rows(data)
    assert [r["file"] for r in read_csv(cdir(data) / "files.csv")] == list(files)
    res = {}
    for b in BACKBONES:
        views = VIEWS + (EXPLORE_VIEWS if explore else [])
        r = analyse_views(load_xs(data, b, views), gen, cls, inst, groups)
        res[b] = r
        name = f"{b}_explore.json" if explore else f"{b}.json"
        (out_dir / name).write_text(json.dumps(r, indent=2), encoding="utf-8")
        g = r["genus"]
        print(f"== {b}: {r['n_photos']} photos, {r['n_cells']} genus cells, "
              f"{r['n_classes']} classes")
        print("  P1n " + "  ".join(f"{v} {p:.3f}" for v, p in r["P1n"].items()))
        print(f"  D0 genus F {g['F']:.3f} C {g['C']:.3f} Q_C {g['Q_C']:.3f} "
              f"[{g['ci'][0]:.3f}, {g['ci'][1]:.3f}] -> {'pass' if g['passes'] else 'FAIL'}")
        for v, q in r["R"].items():
            print(f"  R_{v} {q['value']:.3f} [{q['ci'][0]:.3f}, {q['ci'][1]:.3f}]")
        print(f"  M1 -> {r['M1']['verdict']}   M2 -> {r['M2']['verdict']}", flush=True)
    if explore:
        return
    d0 = all(r["genus"]["passes"] for r in res.values())
    m3 = m3_verdict(*res.values()) if d0 else "not decided"
    print(f"D0 {'pass' if d0 else 'FAIL: M1 to M3 not decided'}; M3 -> {m3}")
    (out_dir / "M3.json").write_text(json.dumps({"D0": d0, "verdict": m3}, indent=2),
                                     encoding="utf-8")


def cmd_silhouette(data: Path, out_dir: Path) -> None:
    """Exploratory, added after the M1 to M3 result: the mask alone (black fossil outline on
    white, same size and save), to see how much museum signal the outline itself carries, since
    both C and B show it; SilCrop crops it like Ccrop, which keeps the shape but drops position
    and size in the frame. Also per-cell results with and without cells holding both FMNH and
    YPM. Writes <out_dir>/explore_silhouette.json."""
    import torch
    from transformers import AutoImageProcessor, AutoModel

    from src.vision.background_swap import load_pair
    from src.vision.embed_specimens import BACKBONES as BB
    from src.vision.embed_specimens import embed

    gen, cls, inst, groups, files = pool_rows(data)
    sd, sdc = cdir(data) / "Sil", cdir(data) / "SilCrop"
    sd.mkdir(exist_ok=True)
    sdc.mkdir(exist_ok=True)
    ids = [r["id"] for r in read_csv(cdir(data) / "files.csv")]
    for i, f in zip(ids, files):
        _, m = load_pair(data, str(f))
        sil = np.repeat(np.where(m, 0, WHITE).astype(np.uint8)[..., None], 3, axis=2)
        Image.fromarray(sil).save(sd / f"{i}.jpg", quality=QUALITY)
        Image.fromarray(crop_square(sil, m)).save(sdc / f"{i}.jpg", quality=QUALITY)
    cells = museum_cells(gen, inst, groups)
    both = np.array([{"FMNH", "YPM"} <= set(inst[rows]) for _, rows, _ in cells])
    res = {"cells": [c[0] for c in cells], "cells_with_FMNH_and_YPM": int(both.sum())}
    for b in BACKBONES:
        mid, rev = BB[b]
        proc = AutoImageProcessor.from_pretrained(mid, revision=rev)
        model = AutoModel.from_pretrained(mid, revision=rev).to("cuda").eval()
        xs = load_xs(data, b, VIEWS)
        xs["Sil"] = embed([sd / f"{i}.jpg" for i in ids], model, proc, "cuda")
        xs["SilCrop"] = embed([sdc / f"{i}.jpg" for i in ids], model, proc, "cuda")
        del model
        torch.cuda.empty_cache()
        p1n = {v: cell_p1n(x, inst, groups, cells) for v, x in xs.items()}
        r = {"P1n": {v: float(p.mean()) for v, p in p1n.items()}, "R": {}, "R_without_FMNH_YPM": {}}
        for v in ("C", "B", "Sil", "SilCrop"):
            val, bs = ratio_boot(p1n[v], p1n["F"])
            r["R"][v] = {"value": val, "ci": pct(bs)}
            val, bs = ratio_boot(p1n[v][~both], p1n["F"][~both])
            r["R_without_FMNH_YPM"][v] = {"value": val, "ci": pct(bs)}
        res[b] = r
        print(f"== {b}: P1n " + "  ".join(f"{v} {q:.3f}" for v, q in r["P1n"].items()))
        for k in ("R", "R_without_FMNH_YPM"):
            print(f"  {k}: " + "  ".join(f"{v} {q['value']:.3f} [{q['ci'][0]:.3f}, "
                                         f"{q['ci'][1]:.3f}]" for v, q in r[k].items()))
    print(f"cells with both FMNH and YPM: {int(both.sum())} of {len(cells)}")
    (out_dir / "explore_silhouette.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["build", "embed", "analyse", "silhouette"])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", default="results/experiment_10")
    ap.add_argument("--explore", action="store_true", help="section 5 views (exploratory)")
    a = ap.parse_args()
    data = Path(a.data_dir)
    if a.command == "analyse":
        cmd_analyse(data, Path(a.out_dir), a.explore)
    elif a.command == "silhouette":
        cmd_silhouette(data, Path(a.out_dir))
    else:
        {"build": cmd_build, "embed": cmd_embed}[a.command](data)


if __name__ == "__main__":
    main()
