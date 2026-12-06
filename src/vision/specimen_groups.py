"""Specimen groups for experiment 04 (section 3.3 and its amendment): no specimen on both sides.

    python -m src.vision.specimen_groups pairs  --data-dir D   # embed, pick the 60 threshold pairs
    python -m src.vision.specimen_groups sift   --data-dir D   # annotator B
    python -m src.vision.specimen_groups qwen   --data-dir D   # annotator A
    (annotator C, Claude Sonnet, writes _groups/blind/annot_sonnet.csv: id,same)
    python -m src.vision.specimen_groups decide --data-dir D   # vote, threshold rule, groups.csv
    python -m src.vision.specimen_groups dedupe --data-dir D   # mark exact copies use = False
    python -m src.vision.specimen_groups fixed  --data-dir D   # later sets: 0.97, no new vote

A group joins photos with the same institution + catalog number, plus any two kept photos whose
full-view DINOv2 cosine is at or above the threshold (connected components). The threshold starts
at 0.95 and can move once, by the pre-registered rule, after the 60 pairs around it are judged.

Annotators see only _groups/blind/<id>.jpg (side by side) and the two halves; pair ids are random
and the left/right order is random. The key with file names is _groups/threshold_pairs.csv.
"""
from __future__ import annotations

import argparse
import hashlib
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.vision.annotate_consensus import QWEN_ID, QWEN_REV, read_csv, write_csv

DINO_ID, DINO_REV = "facebook/dinov2-large", "47b73ee"
START, TOO_LOW_MOVE, TOO_HIGH_MOVE = 0.95, 0.97, 0.93
FIXED_THRESHOLD = 0.97  # what experiment 04 settled on (milestone 3)
N_SIDE = 30
SIFT_RATIO, SIFT_MIN_INLIERS = 0.75, 25

SAME_DEFINITION = """You are checking museum photos for duplicates. Look at the LEFT photo and the
RIGHT photo. Answer "same" if they show the same physical fossil specimen: the same object from
another angle or lighting, its part and counterpart (the two halves of one split rock), or a cast
of that very specimen. Answer "different" if they are two different specimens, even if they are
the same kind of fossil and look alike."""


def gdir(data: Path) -> Path:
    return data / "_groups"


def kept_rows(data: Path) -> list[dict]:
    filt = read_csv(data / "_filter" / "photo_type.csv")
    keep = {r["file"] for r in filt if r["keep"] == "True"}
    return [r for r in read_csv(data / "manifest.csv") if r["file"] in keep]


def load_embeddings(data: Path, rows: list[dict]) -> np.ndarray:
    cache = data / "_emb" / "dinov2_full_kept.npz"
    files = np.array([r["file"] for r in rows])
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if np.array_equal(z["files"], files):
            return z["x"]
    from transformers import AutoImageProcessor, AutoModel

    from src.vision.embed_specimens import embed

    proc = AutoImageProcessor.from_pretrained(DINO_ID, revision=DINO_REV)
    model = AutoModel.from_pretrained(DINO_ID, revision=DINO_REV).to("cuda").eval()
    x = embed([data / f for f in files], model, proc, "cuda")
    cache.parent.mkdir(exist_ok=True)
    np.savez_compressed(cache, x=x, files=files)
    return x


def all_pairs_at_or_above(x: np.ndarray, floor: float) -> list[tuple[int, int, float]]:
    t = torch.from_numpy(x).cuda()
    out = []
    for i in range(0, len(x), 512):
        s = t[i:i + 512] @ t.T
        r, c = torch.nonzero(s >= floor, as_tuple=True)
        for a, b, v in zip((r + i).tolist(), c.tolist(), s[r, c].tolist()):
            if a < b:
                out.append((a, b, v))
    return out


def side_by_side(a: Path, b: Path, dest: Path, h: int = 512) -> None:
    ims = []
    for p in (a, b):
        im = Image.open(p).convert("RGB")
        ims.append(im.resize((max(1, round(im.width * h / im.height)), h)))
    canvas = Image.new("RGB", (ims[0].width + ims[1].width + 24, h), "white")
    canvas.paste(ims[0], (0, 0))
    canvas.paste(ims[1], (ims[0].width + 24, 0))
    canvas.save(dest, quality=90)


def cmd_pairs(data: Path) -> None:
    rows = kept_rows(data)
    x = load_embeddings(data, rows)
    pairs = all_pairs_at_or_above(x, 0.85)
    sims = np.array([v for _, _, v in pairs])
    print(f"{len(rows)} kept photos, {len(pairs)} pairs with cosine >= 0.85")
    for th in (0.85, 0.90, 0.93, 0.95, 0.97, 0.99):
        print(f"  >= {th}: {int((sims >= th).sum())}")
    above = sorted([p for p in pairs if p[2] >= START], key=lambda p: p[2])[:N_SIDE]
    below = sorted([p for p in pairs if p[2] < START], key=lambda p: -p[2])[:N_SIDE]
    chosen = [(*p, "above") for p in above] + [(*p, "below") for p in below]
    rng = random.Random(4321)
    rng.shuffle(chosen)
    out = gdir(data) / "blind"
    out.mkdir(parents=True, exist_ok=True)
    key = []
    for k, (a, b, v, side) in enumerate(chosen):
        if rng.random() < 0.5:
            a, b = b, a
        qid = f"q{k:03d}"
        fa, fb = data / rows[a]["file"], data / rows[b]["file"]
        side_by_side(fa, fb, out / f"{qid}.jpg")
        for tag, f in (("L", fa), ("R", fb)):
            im = Image.open(f).convert("RGB")
            im.thumbnail((768, 768))
            im.save(out / f"{qid}_{tag}.jpg", quality=90)
        key.append([qid, rows[a]["file"], rows[b]["file"], round(v, 4), side,
                    rows[a]["institution"], rows[b]["institution"]])
    write_csv(gdir(data) / "threshold_pairs.csv",
              ["id", "file_left", "file_right", "cosine", "side", "inst_left", "inst_right"], key)
    print(f"{len(above)} pairs just above {START}, {len(below)} just below; "
          f"cosine range above {above[0][2]:.4f} to {above[-1][2]:.4f}" if above else "none above")


def cmd_sift(data: Path) -> None:
    import cv2

    sift = cv2.SIFT_create()
    bf = cv2.BFMatcher(cv2.NORM_L2)
    rows = []
    for r in read_csv(gdir(data) / "threshold_pairs.csv"):
        q = r["id"]
        imgs = [cv2.imread(str(gdir(data) / "blind" / f"{q}_{t}.jpg"), cv2.IMREAD_GRAYSCALE)
                for t in ("L", "R")]
        (ka, da), (kb, db) = [sift.detectAndCompute(im, None) for im in imgs]
        inliers = 0
        if da is not None and db is not None and len(ka) >= 4 and len(kb) >= 4:
            good = [m for m, n in (p for p in bf.knnMatch(da, db, k=2) if len(p) == 2)
                    if m.distance < SIFT_RATIO * n.distance]
            if len(good) >= 4:
                src = np.float32([ka[m.queryIdx].pt for m in good])
                dst = np.float32([kb[m.trainIdx].pt for m in good])
                _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
                inliers = int(mask.sum()) if mask is not None else 0
        rows.append([q, "same" if inliers >= SIFT_MIN_INLIERS else "different", inliers])
    write_csv(gdir(data) / "blind" / "annot_sift.csv", ["id", "same", "inliers"], rows)
    print("sift:", Counter(r[1] for r in rows))


@torch.inference_mode()
def cmd_qwen(data: Path) -> None:
    from transformers import AutoModelForImageTextToText, AutoProcessor

    proc = AutoProcessor.from_pretrained(QWEN_ID, revision=QWEN_REV)
    model = AutoModelForImageTextToText.from_pretrained(
        QWEN_ID, revision=QWEN_REV, dtype=torch.bfloat16).to("cuda").eval()
    rows = []
    for r in read_csv(gdir(data) / "threshold_pairs.csv"):
        q = r["id"]
        msgs = [{"role": "user", "content": [
            {"type": "text", "text": "LEFT photo:"},
            {"type": "image", "image": str(gdir(data) / "blind" / f"{q}_L.jpg")},
            {"type": "text", "text": "RIGHT photo:"},
            {"type": "image", "image": str(gdir(data) / "blind" / f"{q}_R.jpg")},
            {"type": "text", "text": SAME_DEFINITION
             + '\n\nAnswer with exactly one word: same or different.'}]}]
        inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                       return_dict=True, return_tensors="pt").to("cuda")
        out = model.generate(**inp, max_new_tokens=8, do_sample=False)
        text = proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        t = text.strip().lower()
        ans = "different" if re.search(r"\bdifferent\b", t) else (
            "same" if re.search(r"\bsame\b", t) else "unparsed")
        rows.append([q, ans, text.strip()[:40]])
    write_csv(gdir(data) / "blind" / "annot_qwen.csv", ["id", "same", "raw"], rows)
    print("qwen:", Counter(r[1] for r in rows))


def components(n: int, edges: list[tuple[int, int]]) -> list[int]:
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    return [find(i) for i in range(n)]


def cmd_decide(data: Path) -> None:
    key = read_csv(gdir(data) / "threshold_pairs.csv")
    ann = {w: {r["id"]: r["same"].strip() for r in read_csv(gdir(data) / "blind" /
                                                             f"annot_{w}.csv")}
           for w in ("qwen", "sift", "sonnet")}
    bad = {w: [q for q in (r["id"] for r in key) if a.get(q) not in ("same", "different")]
           for w, a in ann.items()}
    if any(bad.values()):
        raise SystemExit(f"missing or unparsed answers: {bad}")
    vote = {}
    for r in key:
        c = Counter(ann[w][r["id"]] for w in ann)
        vote[r["id"]] = c.most_common(1)[0][0]
    for side in ("above", "below"):
        ps = [r for r in key if r["side"] == side]
        n_same = sum(vote[r["id"]] == "same" for r in ps)
        print(f"{side}: {n_same} of {len(ps)} pairs judged same")
    for w in ann:
        agree = sum(ann[w][q] == vote[q] for q in vote) / len(vote)
        print(f"  {w:<7} agrees with vote {agree:.3f}")

    above = [r for r in key if r["side"] == "above"]
    below = [r for r in key if r["side"] == "below"]
    too_low = bool(above) and sum(vote[r["id"]] == "same" for r in above) < len(above) / 2
    too_high = sum(vote[r["id"]] == "same" for r in below) >= len(below) / 2
    th = START
    if too_low and not too_high:
        th = TOO_LOW_MOVE
    elif too_high and not too_low:
        th = TOO_HIGH_MOVE
    print(f"too low: {too_low}, too high: {too_high} -> threshold {th}")

    write_csv(gdir(data) / "threshold_votes.csv",
              ["id", "side", "cosine", "vote", *[f"by_{w}" for w in ann], "file_left",
               "file_right"],
              [[r["id"], r["side"], r["cosine"], vote[r["id"]], *[ann[w][r["id"]] for w in ann],
                r["file_left"], r["file_right"]] for r in key])

    build_groups(data, th)


def build_groups(data: Path, th: float) -> None:
    """Connected components over kept photos: cosine >= th, or same institution + catalog."""
    rows = kept_rows(data)
    x = load_embeddings(data, rows)
    edges = [(a, b) for a, b, _ in all_pairs_at_or_above(x, th)]
    seen: dict[tuple[str, str], int] = {}
    for i, r in enumerate(rows):
        k = (r["institution"], r["catalog_number"])
        if r["catalog_number"] and k in seen:
            edges.append((seen[k], i))
        seen.setdefault(k, i)
    comp = components(len(rows), edges)
    ids = {c: f"g{j:05d}" for j, c in enumerate(dict.fromkeys(comp))}
    size = Counter(comp)
    write_csv(gdir(data) / "groups.csv", ["file", "group", "group_size", "label", "institution"],
              [[r["file"], ids[c], size[c], r["label"], r["institution"]]
               for r, c in zip(rows, comp)])
    multi = [c for c, s in size.items() if s > 1]
    by = {c: [r for r, cc in zip(rows, comp) if cc == c] for c in multi}
    print(f"threshold {th}: {len(rows)} photos in {len(size)} groups, {len(multi)} groups with "
          f"more than one photo ({sum(size[c] for c in multi)} photos), "
          f"largest {max(size.values())}")
    two_inst = sum(len({r["institution"] for r in g}) > 1 for g in by.values())
    two_cls = sum(len({r["label"] for r in g}) > 1 for g in by.values())
    print(f"  groups spanning two museums: {two_inst}, spanning two classes: {two_cls}")


def cmd_fixed(data: Path) -> None:
    """Groups at the threshold experiment 04 settled on (0.97), no new pair vote. For later
    datasets from the same museums (experiment 07)."""
    gdir(data).mkdir(exist_ok=True)
    build_groups(data, FIXED_THRESHOLD)


def cmd_dedupe(data: Path) -> None:
    """Keep one photo per set of byte-identical files (first file name), mark the rest unused."""
    rows = read_csv(gdir(data) / "groups.csv")
    first: dict[str, str] = {}
    for r in sorted(rows, key=lambda r: r["file"]):
        h = hashlib.md5((data / r["file"]).read_bytes()).hexdigest()
        r["md5"] = h
        first.setdefault(h, r["file"])
    for r in rows:
        r["use"] = first[r["md5"]] == r["file"]
    cols = ["file", "group", "group_size", "label", "institution", "md5", "use"]
    write_csv(gdir(data) / "groups.csv", cols, [[r[c] for c in cols] for r in rows])
    used = [r for r in rows if r["use"]]
    print(f"{len(rows)} kept photos, {len(rows) - len(used)} exact copies marked use = False, "
          f"{len(used)} photos in {len({r['group'] for r in used})} groups go to the probe")
    print("per class:", dict(sorted(Counter(r["label"] for r in used).items())))
    print("per museum:", dict(Counter(r["institution"] for r in used).most_common()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["pairs", "sift", "qwen", "decide", "fixed", "dedupe"])
    ap.add_argument("--data-dir", required=True)
    a = ap.parse_args()
    data = Path(a.data_dir)
    {"pairs": cmd_pairs, "sift": cmd_sift, "qwen": cmd_qwen, "decide": cmd_decide,
     "fixed": cmd_fixed, "dedupe": cmd_dedupe}[a.command](data)


if __name__ == "__main__":
    main()
