"""Experiment 09: background swap inside a genus. Does the museum probe follow the fossil or the
setup around it?

    python -m src.vision.segment_specimens --data-dir D --only D/_swap/analysis_files.csv
    python -m src.vision.background_swap maskgate --data-dir D   # 50 masks + 10 inverted, blind
    (judge: Claude Sonnet, blind, writes _swap/maskcheck/annot_sonnet.csv: id,rating)
    python -m src.vision.background_swap k0       --data-dir D   # decide the mask gate
    python -m src.vision.background_swap compose  --data-dir D   # quadruples and composites
    python -m src.vision.background_swap embed    --data-dir D   # both backbones
    python -m src.vision.background_swap analyse  --data-dir D   # K1, W1 to W3
    (add --exp 09b for the single-view rerun: views = one pool, fresh K0 sample, bar 0.80)

Definitions and decision rules are experiment 09 sections 1 to 4. A quadruple is a, a' from
museum A and b, b' from museum B, all in one genus cell and one held-out fold. Composites:
S = fossil a on background b, CA = fossil a on background a', CB = fossil b' on background b.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
from sklearn.model_selection import StratifiedGroupKFold

from src.vision.annotate_consensus import read_csv, write_csv
from src.vision.genus_probe import museum_cells
from src.vision.shortcut_probe import make_probe

BACKBONES = ["dinov2", "siglip2"]
FOLD_SEED, N_FOLDS, PER_PAIR_FOLD, QUAD_SEED = 0, 5, 4, 9
MASK_MIN, MASK_MAX = 0.02, 0.60
K0_N, K0_SEED, K0_CTRL, K0_CTRL_SEED, K0_MIN, K0_CTRL_MIN = 50, 19, 10, 29, 0.70, 8
K1_MIN = 0.70
W_SUPPORT, W_LOW = 0.50, 0.20
N_BOOT, BOOT_SEED = 10_000, 2026
SIDE, DILATE, INPAINT_R, FEATHER = 1024, 0.02, 5, 1.5
KINDS = ["S", "CA", "CB"]

# Experiment 09b (single-view rerun) changes only the pool and the mask gate.
EXPS = {
    "09": {"dir": "_swap", "k0_seed": 19, "ctrl_seed": 29, "shuffle": 48, "k0_min": 0.70,
           "views_one": False, "exclude_from": None},
    "09b": {"dir": "_swap_09b", "k0_seed": 119, "ctrl_seed": 129, "shuffle": 248,
            "k0_min": 0.80, "views_one": True, "exclude_from": "_swap"},
}
EXP = dict(EXPS["09"])


def sdir(data: Path) -> Path:
    return data / EXP["dir"]


def load(data: Path, backbone: str):
    """Experiment 07 analysis rows: x, genus, museum, specimen group, file."""
    from src.vision.genus_probe import eligible

    z = np.load(data / "_emb" / f"{backbone}_full_probe.npz", allow_pickle=False)
    genus_of = {r["file"]: f"{r['label']}|{r['cell_genus']}"
                for r in read_csv(data / "manifest.csv")}
    gen = np.array([genus_of[f] for f in z["files"]])
    keep = eligible(gen, z["institutions"], z["groups"])
    return (z["x"][keep], gen[keep], z["institutions"][keep], z["groups"][keep],
            np.array([str(f) for f in z["files"][keep]]))


# ---------------------------------------------------------------- masks and the K0 gate

def usable(data: Path) -> set[str]:
    """Photos whose mask passed mask_ok and covers 2% to 60% of the frame."""
    out = set()
    for r in read_csv(data / "_seg" / "segmentation.csv"):
        if r["mask_ok"] == "True" and MASK_MIN <= float(r["mask_fraction"]) <= MASK_MAX:
            out.add(r["file"])
    return out


def pool(data: Path) -> set[str]:
    """Usable photos; for 09b also experiment 08b consensus views = one."""
    ok = usable(data)
    if EXP["views_one"]:
        views = {r["file"]: r["views"] for r in read_csv(data / "_setup" / "attributes_08b.csv")}
        ok = {f for f in ok if views.get(f) == "one"}
    return ok


def excluded(data: Path) -> set[str]:
    """Photos an earlier mask gate already showed to the judge."""
    if not EXP["exclude_from"]:
        return set()
    return {r["file"] for r in read_csv(data / EXP["exclude_from"] / "maskcheck" / "key.csv")}


def mask_path(data: Path, f: str) -> Path:
    return data / "_seg" / "masks" / Path(f).with_suffix(".png")


def cmd_maskgate(data: Path) -> None:
    from src.vision.mask_judges import overlay_pair

    files = sorted(pool(data) - excluded(data))
    picked = random.Random(EXP["k0_seed"]).sample(files, K0_N)
    rest = [f for f in files if f not in set(picked)]
    ctrl = random.Random(EXP["ctrl_seed"]).sample(rest, K0_CTRL)
    items = [(f, False) for f in picked] + [(f, True) for f in ctrl]
    random.Random(EXP["shuffle"]).shuffle(items)
    out = sdir(data) / "maskcheck" / "blind"
    out.mkdir(parents=True, exist_ok=True)
    key = []
    for k, (f, inv) in enumerate(items):
        mid = f"m{k:03d}"
        overlay_pair(data / f, mask_path(data, f), out / f"{mid}.jpg", invert=inv)
        key.append([mid, f, inv])
    write_csv(sdir(data) / "maskcheck" / "key.csv", ["id", "file", "control"], key)
    print(f"{len(key)} blind mask images in {out}")


def k0_decide(ratings: dict[str, str], control: dict[str, bool],
              k0_min: float = K0_MIN) -> dict:
    real = [r for i, r in ratings.items() if not control[i]]
    ctrl = [r for i, r in ratings.items() if control[i]]
    good = sum(r == "good" for r in real) / len(real)
    caught = sum(r in ("partial", "bad") for r in ctrl)
    return {"good_share": good, "n_real": len(real), "controls_caught": caught,
            "n_controls": len(ctrl), "ratings": dict(Counter(real)),
            "k0_min": k0_min, "passes": bool(good >= k0_min and caught >= K0_CTRL_MIN)}


def cmd_k0(data: Path) -> None:
    md = sdir(data) / "maskcheck"
    control = {r["id"]: r["control"] == "True" for r in read_csv(md / "key.csv")}
    ratings = {r["id"]: r["rating"].strip().lower() for r in read_csv(md / "annot_sonnet.csv")}
    if set(ratings) != set(control):
        raise SystemExit("judge ids don't match the key")
    res = k0_decide(ratings, control, EXP["k0_min"])
    (md / "k0.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


# ---------------------------------------------------------------- compositing

def load_pair(data: Path, f: str) -> tuple[np.ndarray, np.ndarray]:
    img = Image.open(data / f).convert("RGB")
    m = Image.open(mask_path(data, f)).convert("L").resize(img.size, Image.NEAREST)
    s = SIDE / max(img.size)
    if s < 1:
        size = (round(img.width * s), round(img.height * s))
        img, m = img.resize(size, Image.BILINEAR), m.resize(size, Image.NEAREST)
    return np.array(img), np.array(m) > 127


def inpaint(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Remove the masked object: dilate by 2% of the longest side, OpenCV Telea."""
    it = max(1, round(DILATE * max(mask.shape)))
    m = ndimage.binary_dilation(mask, iterations=it).astype(np.uint8) * 255
    return cv2.inpaint(img, m, INPAINT_R, cv2.INPAINT_TELEA)


def bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    return int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1


def paste(bg: np.ndarray, bg_mask: np.ndarray, donor: np.ndarray,
          donor_mask: np.ndarray) -> np.ndarray:
    """Donor fossil scaled to the bounding-box area of the background's own (removed) fossil,
    aspect kept, centred on that fossil's mask centroid, soft edge, clipped to the frame."""
    y0, y1, x0, x1 = bbox(donor_mask)
    crop, cm = donor[y0:y1, x0:x1], donor_mask[y0:y1, x0:x1].astype(np.float32)
    by0, by1, bx0, bx1 = bbox(bg_mask)
    s = np.sqrt(((by1 - by0) * (bx1 - bx0)) / ((y1 - y0) * (x1 - x0)))
    h, w = max(1, round((y1 - y0) * s)), max(1, round((x1 - x0) * s))
    crop = cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    cm = cv2.resize(cm, (w, h), interpolation=cv2.INTER_LINEAR)
    cm = np.clip(ndimage.gaussian_filter(cm, FEATHER), 0, 1)[..., None]
    cy, cx = ndimage.center_of_mass(bg_mask)
    ty, tx = round(cy - h / 2), round(cx - w / 2)
    out = bg.astype(np.float32).copy()
    H, W = bg.shape[:2]
    sy0, sx0 = max(0, -ty), max(0, -tx)
    dy0, dx0 = max(0, ty), max(0, tx)
    dy1, dx1 = min(H, ty + h), min(W, tx + w)
    if dy1 <= dy0 or dx1 <= dx0:
        return bg.copy()
    c = crop[sy0:sy0 + dy1 - dy0, sx0:sx0 + dx1 - dx0].astype(np.float32)
    a = cm[sy0:sy0 + dy1 - dy0, sx0:sx0 + dx1 - dx0]
    out[dy0:dy1, dx0:dx1] = a * c + (1 - a) * out[dy0:dy1, dx0:dx1]
    return np.clip(out, 0, 255).astype(np.uint8)


def cell_folds(inst: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Fold index per row of one cell, 5-fold StratifiedGroupKFold, fold seed 0."""
    fold = np.empty(len(inst), int)
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=FOLD_SEED)
    for k, (_, te) in enumerate(cv.split(np.zeros(len(inst)), inst, groups)):
        fold[te] = k
    return fold


def sample_quads(files, inst, groups, fold, ok: set[str], rng: random.Random) -> list[tuple]:
    """Per fold and ordered museum pair (A, B), up to 4 quadruples (a, a2, b, b2) from usable
    held-out photos, four different specimen groups."""
    out = []
    museums = sorted(set(inst))
    for k in range(N_FOLDS):
        by = {m: [i for i in np.flatnonzero((fold == k) & (inst == m)) if files[i] in ok]
              for m in museums}
        for A in museums:
            for B in museums:
                if A == B:
                    continue
                for _ in range(PER_PAIR_FOLD):
                    q = draw(by[A], by[B], groups, rng)
                    if q is None:
                        break
                    out.append((k, A, B, *q))
    return out


def draw(ra: list[int], rb: list[int], groups, rng: random.Random, tries: int = 50):
    if len(ra) < 2 or len(rb) < 2:
        return None
    for _ in range(tries):
        a, a2 = rng.sample(ra, 2)
        b, b2 = rng.sample(rb, 2)
        if len({groups[a], groups[a2], groups[b], groups[b2]}) == 4:
            return a, a2, b, b2
    return None


def cmd_compose(data: Path) -> None:
    _, gen, inst, groups, files = load(data, "dinov2")
    ok = pool(data)
    rng = random.Random(QUAD_SEED)
    out = sdir(data) / "composites"
    out.mkdir(parents=True, exist_ok=True)
    cache: dict[str, tuple] = {}

    def get(i: int):
        f = str(files[i])
        if f not in cache:
            img, m = load_pair(data, f)
            cache[f] = (img, m, inpaint(img, m))
        return cache[f]

    rows = []
    for g, idx, _ in museum_cells(gen, inst, groups):
        fold = cell_folds(inst[idx], groups[idx])
        quads = sample_quads(files[idx], inst[idx], groups[idx], fold, ok, rng)
        for k, A, B, a, a2, b, b2 in quads:
            a, a2, b, b2 = idx[a], idx[a2], idx[b], idx[b2]
            qid = f"q{len(rows) // 3:05d}"
            ia, ma, _ = get(a)
            _, ma2, ba2 = get(a2)
            _, mb, bb = get(b)
            ib2, mb2, _ = get(b2)
            comps = {"S": paste(bb, mb, ia, ma), "CA": paste(ba2, ma2, ia, ma),
                     "CB": paste(bb, mb, ib2, mb2)}
            for kind, arr in comps.items():
                p = out / f"{qid}_{kind}.jpg"
                Image.fromarray(arr).save(p, quality=92)
                rows.append([qid, kind, g, k, A, B, files[a], files[a2], files[b], files[b2],
                             p.name])
        cache.clear()
        print(f"  {g}: {len(quads)} quadruples", flush=True)
    write_csv(sdir(data) / "quads.csv",
              ["qid", "kind", "genus", "fold", "A", "B", "a", "a2", "b", "b2", "image"], rows)
    print(f"{len(rows) // 3} quadruples, {len(rows)} composites")


def cmd_embed(data: Path) -> None:
    import torch
    from transformers import AutoImageProcessor, AutoModel

    from src.vision.embed_specimens import BACKBONES as BB
    from src.vision.embed_specimens import embed

    rows = read_csv(sdir(data) / "quads.csv")
    paths = [sdir(data) / "composites" / r["image"] for r in rows]
    for b in BACKBONES:
        mid, rev = BB[b]
        proc = AutoImageProcessor.from_pretrained(mid, revision=rev)
        model = AutoModel.from_pretrained(mid, revision=rev).to("cuda").eval()
        x = embed(paths, model, proc, "cuda")
        np.savez(sdir(data) / f"emb_{b}.npz", x=x, image=np.array([r["image"] for r in rows]))
        del model
        torch.cuda.empty_cache()
        print(f"  {b}: {x.shape}", flush=True)


# ---------------------------------------------------------------- analysis

def shares(pS_A, pS_B, pCA_A, pCA_B, pCB_A, pCB_B, w=None) -> dict:
    """Background and fossil share from per-quadruple indicators (ratio of weighted means)."""
    def m(v) -> float:
        return float(np.average(v, weights=w))

    sB, caB, cbB = m(pS_B), m(pCA_B), m(pCB_B)
    sA, caA, cbA = m(pS_A), m(pCA_A), m(pCB_A)
    bg = (sB - caB) / (cbB - caB) if cbB != caB else float("nan")
    fo = (sA - cbA) / (caA - cbA) if caA != cbA else float("nan")
    return {"background_share": bg, "fossil_share": fo, "P_B_S": sB, "P_B_CA": caB,
            "P_B_CB": cbB, "P_A_S": sA, "P_A_CA": caA, "P_A_CB": cbA,
            "control_acc": (caA + cbB) / 2}


def genus_boot(genus: np.ndarray, n: int = N_BOOT, seed: int = BOOT_SEED):
    """Yield per-quadruple weights for a bootstrap over genera (multiplicity of each genus)."""
    gs = np.unique(genus)
    pos = {g: i for i, g in enumerate(gs)}
    gi = np.array([pos[g] for g in genus])
    rng = np.random.default_rng(seed)
    for _ in range(n):
        cnt = np.bincount(rng.integers(0, len(gs), len(gs)), minlength=len(gs))
        yield cnt[gi].astype(float)


def w_verdict(v: float, lo: float) -> str:
    if v >= W_SUPPORT and lo > W_LOW:
        return "supported"
    if v < W_LOW or lo <= 0:
        return "refuted"
    return "inconclusive"


def analyse_backbone(ind: dict, genus: np.ndarray, n_boot: int = N_BOOT) -> dict:
    point = shares(*[ind[k] for k in ("S_A", "S_B", "CA_A", "CA_B", "CB_A", "CB_B")])
    bs = {"background_share": [], "fossil_share": []}
    for w in genus_boot(genus, n_boot):
        s = shares(*[ind[k] for k in ("S_A", "S_B", "CA_A", "CA_B", "CB_A", "CB_B")], w=w)
        for k in bs:
            bs[k].append(s[k])
    out = {"point": point, "k1_passes": bool(point["control_acc"] >= K1_MIN)}
    for k, v in bs.items():
        lo, hi = np.nanpercentile(v, [2.5, 97.5])
        out[k] = {"value": point[k], "ci": [float(lo), float(hi)],
                  "verdict": w_verdict(point[k], float(lo))}
    return out


def indicators(data: Path, backbone: str) -> tuple[dict, np.ndarray, list[dict]]:
    """Fit each cell's fold probe on original embeddings, score that fold's composites."""
    x, gen, inst, groups, files = load(data, backbone)
    pos = {f: i for i, f in enumerate(files)}
    rows = read_csv(sdir(data) / "quads.csv")
    e = np.load(sdir(data) / f"emb_{backbone}.npz")
    ex = {str(n): v for n, v in zip(e["image"], e["x"])}
    by_q: dict[str, dict] = {}
    for r in rows:
        by_q.setdefault(r["qid"], {})[r["kind"]] = r
    probes: dict[tuple, object] = {}
    cells = {g: idx for g, idx, _ in museum_cells(gen, inst, groups)}
    ind = {k: [] for k in ("S_A", "S_B", "CA_A", "CA_B", "CB_A", "CB_B")}
    gq, meta = [], []
    for qid, d in sorted(by_q.items()):
        r0 = d["S"]
        g, k, A, B = r0["genus"], int(r0["fold"]), r0["A"], r0["B"]
        if (g, k) not in probes:
            idx = cells[g]
            fold = cell_folds(inst[idx], groups[idx])
            tr = idx[fold != k]
            probes[(g, k)] = make_probe("logreg").fit(x[tr], inst[tr])
            for f in (r0["a"], r0["a2"], r0["b"], r0["b2"]):
                assert fold[np.flatnonzero(idx == pos[f])[0]] == k
        clf = probes[(g, k)]
        pred = clf.predict(np.stack([ex[d[kind]["image"]] for kind in KINDS]))
        for kind, p in zip(KINDS, pred):
            ind[f"{kind}_A"].append(float(p == A))
            ind[f"{kind}_B"].append(float(p == B))
        gq.append(g)
        meta.append({"qid": qid, "genus": g, "A": A, "B": B,
                     **{kind: str(p) for kind, p in zip(KINDS, pred)}})
    return {k: np.array(v) for k, v in ind.items()}, np.array(gq), meta


def w3_verdict(r1: dict, r2: dict) -> str:
    same = all(r1[k]["verdict"] == r2[k]["verdict"] for k in ("background_share", "fossil_share"))
    return "supported" if same else "refuted"


def cmd_analyse(data: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {}
    for b in BACKBONES:
        ind, genus, meta = indicators(data, b)
        r = analyse_backbone(ind, genus)
        r["n_quadruples"], r["n_genera"] = len(genus), len(set(genus))
        res[b] = r
        (out_dir / f"{b}.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
        write_csv(out_dir / f"{b}_predictions.csv", list(meta[0]),
                  [list(m.values()) for m in meta])
        p = r["point"]
        print(f"== {b}: {len(genus)} quadruples, {len(set(genus))} genera")
        print(f"  K1 control accuracy {p['control_acc']:.3f} -> "
              f"{'pass' if r['k1_passes'] else 'FAIL'}")
        for k in ("background_share", "fossil_share"):
            v = r[k]
            print(f"  {k} {v['value']:.3f} [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}] -> {v['verdict']}")
    k1 = all(r["k1_passes"] for r in res.values())
    w3 = w3_verdict(*res.values()) if k1 else "not decided"
    print(f"K1 {'pass' if k1 else 'FAIL: W1 to W3 not decided'}; W3 -> {w3}")
    (out_dir / "W3.json").write_text(json.dumps({"k1": k1, "verdict": w3}, indent=2),
                                     encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["maskgate", "k0", "compose", "embed", "analyse"])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--exp", choices=list(EXPS), default="09")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()
    EXP.update(EXPS[a.exp])
    a.out_dir = a.out_dir or f"results/experiment_{a.exp}"
    data = Path(a.data_dir)
    if a.command == "analyse":
        cmd_analyse(data, Path(a.out_dir))
    else:
        {"maskgate": cmd_maskgate, "k0": cmd_k0, "compose": cmd_compose,
         "embed": cmd_embed}[a.command](data)


if __name__ == "__main__":
    main()
