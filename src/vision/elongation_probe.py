"""Experiment 10c: elongation probe. Does a box-free segmenter (BiRefNet) see the same museum
difference in elongation as the box-prompted SAM masks?

    python -m src.vision.elongation_probe build   --data-dir D   # BiRefNet masks, elongations
    python -m src.vision.elongation_probe analyse --data-dir D   # R0, E1, E2

Definitions are experiment 10c sections 1 to 4. Elongation e = log(sqrt(l1 / l2)) from the
covariance of a mask's pixel coordinates. R = the BiRefNet component (prob >= 0.5, 8-connected)
that overlaps the SAM mask S the most; empty if none does. The probe gets one number per photo.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from src.vision.annotate_consensus import read_csv, write_csv
from src.vision.cutout_probe import cell_p1n, pct, pool_rows, ratio_boot
from src.vision.cutout_probe import cdir as cutout_dir
from src.vision.genus_probe import museum_cells
from src.vision.shortcut_probe import BOOT_SEED, N_BOOT

BIREFNET, BIREFNET_REV = "ZhengPeng7/BiRefNet", "e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4"
SIZE, THRESH = 1024, 0.5
R0_NONEMPTY, R0_IOU = 0.90, 0.50
E1_MIN = 0.10
E2_SUPPORT, E2_LOWER, E2_REFUTE = 0.80, 0.50, 0.50
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def edir(data: Path) -> Path:
    return data / "_elong"


# ---------------------------------------------------------------- masks

def elongation(mask: np.ndarray) -> float:
    ys, xs = np.nonzero(mask)
    if len(ys) < 3:
        return float("nan")
    w = np.linalg.eigvalsh(np.cov(np.vstack([ys, xs]).astype(np.float64)))
    return float(np.log(np.sqrt(max(w[1], 1e-12) / max(w[0], 1e-12))))


def pick_component(fg: np.ndarray, s: np.ndarray) -> np.ndarray:
    lab, n = ndimage.label(fg, structure=np.ones((3, 3), int))
    if n == 0:
        return np.zeros_like(s)
    overlap = np.bincount(lab[s], minlength=n + 1)
    overlap[0] = 0
    if overlap.max() == 0:
        return np.zeros_like(s)
    return lab == int(overlap.argmax())


def iou(a: np.ndarray, b: np.ndarray) -> float:
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def load_birefnet():
    import torch
    from transformers import AutoModelForImageSegmentation

    m = AutoModelForImageSegmentation.from_pretrained(BIREFNET, revision=BIREFNET_REV,
                                                      trust_remote_code=True)
    return m.to("cuda").eval().half(), torch


def birefnet_prob(model, torch, img: np.ndarray) -> np.ndarray:
    """Foreground probability at the photo's own size."""
    h, w = img.shape[:2]
    x = np.asarray(Image.fromarray(img).resize((SIZE, SIZE), Image.BILINEAR), np.float64) / 255
    x = torch.tensor((x - MEAN) / STD).permute(2, 0, 1)[None].half().cuda()
    with torch.no_grad():
        p = model(x)[-1].sigmoid()[0, 0].float().cpu().numpy()
    return np.asarray(Image.fromarray(p).resize((w, h), Image.BILINEAR))


# ---------------------------------------------------------------- build

def cmd_build(data: Path) -> None:
    from src.vision.background_swap import load_pair

    rows10 = read_csv(cutout_dir(data) / "files.csv")
    _, _, _, _, files = pool_rows(data)
    assert [r["file"] for r in rows10] == list(files)
    out = edir(data)
    (out / "R_masks").mkdir(parents=True, exist_ok=True)
    model, torch = load_birefnet()
    rows = []
    for n, r in enumerate(rows10):
        img, s = load_pair(data, r["file"])
        rm = pick_component(birefnet_prob(model, torch, img) >= THRESH, s)
        Image.fromarray((rm * 255).astype(np.uint8)).save(out / "R_masks" / f"{r['id']}.png")
        rows.append([r["id"], r["file"], f"{elongation(s):.6f}", f"{elongation(rm):.6f}",
                     f"{iou(rm, s):.4f}", f"{s.mean():.4f}", f"{rm.mean():.4f}"])
        if n % 100 == 0:
            print(f"  {n} of {len(rows10)}", flush=True)
    write_csv(out / "elong.csv", ["id", "file", "e_S", "e_R", "iou_R", "area_S", "area_R"], rows)
    print(f"{len(rows)} photos")


# ---------------------------------------------------------------- analysis

def e2_verdict(k: float, lo: float) -> str:
    if k >= E2_SUPPORT and lo > E2_LOWER:
        return "supported"
    if k < E2_REFUTE:
        return "refuted"
    return "inconclusive"


def e1_verdict(p: float, lo: float) -> str:
    if p >= E1_MIN and lo > 0:
        return "supported"
    if lo <= 0:
        return "refuted"
    return "inconclusive"


def mean_boot(v: np.ndarray, n: int = N_BOOT, seed: int = BOOT_SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return v[rng.integers(0, len(v), (n, len(v)))].mean(1)


def analyse(e_s, e_r, nonempty, ious, gen, inst, groups, n_boot: int = N_BOOT) -> dict:
    cells = museum_cells(gen, inst, groups)
    fill = np.where(np.isnan(e_r), 0.0, e_r)      # empty R: e = 0, photo stays in
    ps = cell_p1n(e_s[:, None], inst, groups, cells)
    pr = cell_p1n(fill[:, None], inst, groups, cells)
    r0 = {"nonempty": float(nonempty.mean()), "IoU_median": float(np.median(ious))}
    r0["passes"] = bool(r0["nonempty"] >= R0_NONEMPTY and r0["IoU_median"] >= R0_IOU)
    e1 = {"P1n_S": float(ps.mean()), "ci": pct(mean_boot(ps, n_boot))}
    e1["verdict"] = e1_verdict(e1["P1n_S"], e1["ci"][0])
    k, bs = ratio_boot(pr, ps, n_boot)
    e2 = {"P1n_R": float(pr.mean()), "K_R": k, "ci": pct(bs)}
    e2["verdict"] = (e2_verdict(k, e2["ci"][0]) if r0["passes"] and e1["verdict"] == "supported"
                     else "not decided")
    return {"n_photos": int(len(gen)), "n_cells": len(cells), "R0": r0, "E1": e1, "E2": e2,
            "P1n_per_cell": {"S": ps.tolist(), "R": pr.tolist()}}


def cmd_analyse(data: Path, out_dir: Path) -> None:
    from scipy.stats import spearmanr

    out_dir.mkdir(parents=True, exist_ok=True)
    gen, _, inst, groups, files = pool_rows(data)
    rows = read_csv(edir(data) / "elong.csv")
    assert [r["file"] for r in rows] == list(files)
    e_s = np.array([float(r["e_S"]) for r in rows])
    e_r = np.array([float(r["e_R"]) for r in rows])
    ious = np.array([float(r["iou_R"]) for r in rows])
    nonempty = np.array([float(r["area_R"]) > 0 for r in rows])
    res = analyse(e_s, e_r, nonempty, ious, gen, inst, groups)
    ok = ~np.isnan(e_r)
    res["spearman_eS_eR"] = float(spearmanr(e_s[ok], e_r[ok]).statistic)
    res["per_museum"] = {m: {"n": int((inst == m).sum()),
                             "e_S": float(np.median(e_s[inst == m])),
                             "e_R": float(np.nanmedian(e_r[inst == m])),
                             "IoU": float(np.median(ious[inst == m])),
                             "area_S": float(np.median([float(r["area_S"]) for r, i in
                                                        zip(rows, inst) if i == m])),
                             "area_R": float(np.median([float(r["area_R"]) for r, i in
                                                        zip(rows, inst) if i == m]))}
                         for m in sorted(set(inst))}
    (out_dir / "result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    r0, e1, e2 = res["R0"], res["E1"], res["E2"]
    print(f"{res['n_photos']} photos, {res['n_cells']} genus cells")
    print(f"R0: non-empty {r0['nonempty']:.3f}, median IoU {r0['IoU_median']:.3f} -> "
          f"{'pass' if r0['passes'] else 'FAIL'}")
    print(f"E1: P1n_S {e1['P1n_S']:.3f} [{e1['ci'][0]:.3f}, {e1['ci'][1]:.3f}] -> "
          f"{e1['verdict']}")
    print(f"E2: P1n_R {e2['P1n_R']:.3f}, K_R {e2['K_R']:.3f} [{e2['ci'][0]:.3f}, "
          f"{e2['ci'][1]:.3f}] -> {e2['verdict']}")
    print(f"Spearman e(S) vs e(R): {res['spearman_eS_eR']:.3f}")
    for m, q in res["per_museum"].items():
        print(f"  {m:6s} n {q['n']:4d}  e S {q['e_S']:.3f} R {q['e_R']:.3f}  IoU {q['IoU']:.3f}"
              f"  area S {q['area_S']:.3f} R {q['area_R']:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["build", "analyse"])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", default="results/experiment_10c")
    a = ap.parse_args()
    data = Path(a.data_dir)
    if a.command == "build":
        cmd_build(data)
    else:
        cmd_analyse(data, Path(a.out_dir))


if __name__ == "__main__":
    main()
