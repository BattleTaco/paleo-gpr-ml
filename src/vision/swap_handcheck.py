"""Experiment 09b section 6b: blind hand-check of composites (are S composites plausible, and no
more visibly edited than the controls?).

    python -m src.vision.swap_handcheck build  --data-dir D   # 80 blind images + key
    (judges write _swap_09b/handcheck/annot_<judge>.csv: id,rating,note)
    python -m src.vision.swap_handcheck decide --data-dir D --judge sonnet
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from PIL import Image

from src.vision.annotate_consensus import read_csv, write_csv

N_QUADS, QUAD_SEED, CTRL_SEED, N_ORIG, ORIG_SEED, SHUFFLE_SEED = 30, 309, 319, 20, 329, 339
SIDE, QUALITY = 1024, 92
H0_MAX_ORIG, H1_MAX, H2_MAX = 2, 0.30, 0.15
RATINGS = ("natural", "subtle", "obvious")


def draw(qids: list[str], pool: list[str], used: set[str], example: str):
    """Quadruples (example excluded), one control per quadruple, untouched photos not used
    anywhere. Returns (picked qids, control kind per qid, original files)."""
    cand = sorted(q for q in qids if q != example)
    picked = sorted(random.Random(QUAD_SEED).sample(cand, N_QUADS))
    rng = random.Random(CTRL_SEED)
    ctrl = {q: rng.choice(["CA", "CB"]) for q in picked}
    free = sorted(f for f in pool if f not in used)
    orig = random.Random(ORIG_SEED).sample(free, N_ORIG)
    return picked, ctrl, orig


def save_like_composite(src: Path, dst: Path) -> None:
    img = Image.open(src).convert("RGB")
    s = SIDE / max(img.size)
    if s < 1:
        img = img.resize((round(img.width * s), round(img.height * s)), Image.BILINEAR)
    img.save(dst, quality=QUALITY)


def cmd_build(data: Path) -> None:
    import src.vision.background_swap as bs

    bs.EXP.update(bs.EXPS["09b"])
    sw = bs.sdir(data)
    rows = read_csv(sw / "quads.csv")
    by: dict[str, dict] = {}
    for r in rows:
        by.setdefault(r["qid"], {})[r["kind"]] = r
    used = {r[k] for r in rows for k in ("a", "a2", "b", "b2")}
    used |= {r["file"] for d in ("_swap", "_swap_09b")
             for r in read_csv(data / d / "maskcheck" / "key.csv")}
    picked, ctrl, orig = draw(list(by), sorted(bs.pool(data)), used, rows[0]["qid"])
    items = []
    for q in picked:
        items.append((sw / "composites" / by[q]["S"]["image"], "S", q))
        items.append((sw / "composites" / by[q][ctrl[q]]["image"], ctrl[q], q))
    items += [(data / f, "original", f) for f in orig]
    random.Random(SHUFFLE_SEED).shuffle(items)
    out = sw / "handcheck" / "blind"
    out.mkdir(parents=True, exist_ok=True)
    key = []
    for k, (src, kind, ref) in enumerate(items):
        hid = f"h{k:03d}"
        save_like_composite(src, out / f"{hid}.jpg")
        key.append([hid, kind, ref])
    write_csv(sw / "handcheck" / "key.csv", ["id", "kind", "ref"], key)
    print(f"{len(key)} blind images in {out}")


def decide(ratings: dict[str, str], kind: dict[str, str]) -> dict:
    def share(ks: set[str]) -> float:
        v = [ratings[i] for i in ratings if kind[i] in ks]
        return sum(r == "obvious" for r in v) / len(v)

    orig_obvious = sum(ratings[i] == "obvious" for i in ratings if kind[i] == "original")
    s, c = share({"S"}), share({"CA", "CB"})
    counts = {k: {r: sum(1 for i in ratings if kind[i] in ks and ratings[i] == r) for r in RATINGS}
              for k, ks in [("S", {"S"}), ("control", {"CA", "CB"}),
                            ("original", {"original"})]}
    h0 = orig_obvious <= H0_MAX_ORIG
    return {"counts": counts, "original_obvious": orig_obvious, "S_obvious": s,
            "control_obvious": c, "H0": h0,
            "H1": bool(s <= H1_MAX) if h0 else None,
            "H2": bool(s - c <= H2_MAX) if h0 else None}


def cmd_decide(data: Path, judge: str, out_dir: Path) -> None:
    hc = data / "_swap_09b" / "handcheck"
    kind = {r["id"]: r["kind"] for r in read_csv(hc / "key.csv")}
    ratings = {r["id"]: r["rating"].strip().lower() for r in read_csv(hc / f"annot_{judge}.csv")}
    if set(ratings) != set(kind) or not set(ratings.values()) <= set(RATINGS):
        raise SystemExit("ratings don't match the key or use other words")
    res = decide(ratings, kind)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"handcheck_{judge}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["build", "decide"])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--judge", default="sonnet")
    ap.add_argument("--out-dir", default="results/experiment_09b")
    a = ap.parse_args()
    if a.command == "build":
        cmd_build(Path(a.data_dir))
    else:
        cmd_decide(Path(a.data_dir), a.judge, Path(a.out_dir))


if __name__ == "__main__":
    main()
