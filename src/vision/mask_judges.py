"""Mask gate for experiment 04 (section 3.4 as amended): three AI judges rate 50 SAM 2 masks.

    python -m src.vision.mask_judges sample  --data-dir D [--round 2]
    python -m src.vision.mask_judges judge   --data-dir D --model qwen    [--round 2]  # judge A
    python -m src.vision.mask_judges judge   --data-dir D --model pixtral [--round 2]  # judge B
    (judge C, Claude Sonnet, writes <round dir>/blind/annot_sonnet.csv: id,rating)
    python -m src.vision.mask_judges decide  --data-dir D [--round 2]

Each blind image is the photo on the left and the same photo with the mask tinted green and
outlined on the right. Class, museum and file names stay in the round's key.csv.

Round 1 (_maskcheck): 50 photos, seed 9, one-word answers, plain 2 of 3 vote. Two judges said
"good" to all 50, so the round was declared invalid (experiment 04, section 10).
Round 2 (_maskcheck2): 50 new photos (seed 19, mask_ok, none from round 1) plus 10 controls
(seed 29) whose green is the inverse of SAM's mask, so bad by definition. Ids are shuffled so a
judge can't tell controls apart. A judge counts only if it rates 8 of 10 controls partial or bad.
Judges write one sentence on what the green covers, then the rating alone on the last line.
"""
from __future__ import annotations

import argparse
import math
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

from src.vision.annotate_consensus import QWEN_ID, QWEN_REV, read_csv, write_csv

RATINGS = ["good", "partial", "bad"]
N, SEED, GATE = 50, 9, 0.80
SEED2, CTRL_SEED, N_CTRL, CTRL_PASS = 19, 29, 10, 8
JUDGES = {
    "qwen": (QWEN_ID, QWEN_REV),
    "pixtral": ("mistral-community/pixtral-12b", "c2756cb"),
    "internvl": ("OpenGVLab/InternVL3-8B-hf", "259a3b6"),  # fallback only
}

RATING_DEFINITION = """The LEFT half is a museum photo of a fossil. The RIGHT half is the same
photo with an automatic cut-out mask shown in green (tint plus outline). Rate the mask:
- good: the green covers the fossil, or the rock slab carrying it when the fossil sits in rock,
  and little else. No large part of the fossil is missing, and no large ruler, label, tray or
  background area is included.
- partial: the green covers the fossil but misses a noticeable part of it, or also takes in a
  noticeable ruler, label, tray or background area.
- bad: the green mostly misses the fossil, covers mainly background, a ruler or a label, or
  covers nearly the whole photo."""

ASK_1 = "\n\nAnswer with exactly one word: good, partial or bad."
ASK_2 = ("\n\nFirst write one short sentence saying what the green area covers. Then, on a new "
         "last line, write only the rating: good, partial or bad.")


ROUND = 1


def mdir(data: Path) -> Path:
    return data / ("_maskcheck" if ROUND == 1 else f"_maskcheck{ROUND}")


def overlay_pair(img_p: Path, mask_p: Path, dest: Path, h: int = 640, invert: bool = False) -> None:
    img = Image.open(img_p).convert("RGB")
    m = np.array(Image.open(mask_p)) > 0
    if invert:
        m = ~m
    arr = np.array(img).astype(np.float32)
    arr[m] = 0.55 * arr[m] + 0.45 * np.array([0, 255, 0])
    edge = m & ~ndimage.binary_erosion(m, iterations=max(2, img.width // 300))
    arr[edge] = (0, 255, 0)
    over = Image.fromarray(arr.astype(np.uint8))
    w = max(1, round(img.width * h / img.height))
    a, b = img.resize((w, h)), over.resize((w, h))
    canvas = Image.new("RGB", (2 * w + 24, h), "white")
    canvas.paste(a, (0, 0))
    canvas.paste(b, (w + 24, 0))
    canvas.save(dest, quality=90)


def cmd_sample(data: Path) -> None:
    rows = sorted((r for r in read_csv(data / "_groups" / "groups.csv") if r["use"] == "True"),
                  key=lambda r: r["file"])
    out = mdir(data) / "blind"
    out.mkdir(parents=True, exist_ok=True)
    if ROUND == 1:
        items = [(r, False) for r in random.Random(SEED).sample(rows, N)]
    else:
        ok = {r["file"] for r in read_csv(data / "_seg" / "segmentation.csv")
              if r["mask_ok"] == "True"}
        dev = {r["file"] for r in read_csv(data / "_maskcheck" / "key.csv")}
        pool = [r for r in rows if r["file"] in ok and r["file"] not in dev]
        picked = random.Random(SEED2).sample(pool, N)
        rest = [r for r in pool if r not in picked]
        ctrl = random.Random(CTRL_SEED).sample(rest, N_CTRL)
        items = [(r, False) for r in picked] + [(r, True) for r in ctrl]
        random.Random(SEED2 + CTRL_SEED).shuffle(items)
    key = []
    for k, (r, is_ctrl) in enumerate(items):
        mid = f"m{k:03d}"
        mask_p = data / "_seg" / "masks" / Path(r["file"]).with_suffix(".png")
        overlay_pair(data / r["file"], mask_p, out / f"{mid}.jpg", invert=is_ctrl)
        key.append([mid, r["file"], r["label"], r["institution"], is_ctrl])
    write_csv(mdir(data) / "key.csv", ["id", "file", "label", "institution", "control"], key)
    print(f"{len(key)} blind mask images in {out}")


def parse_rating(text: str) -> str:
    t = text.strip().lower()
    if ROUND > 1:
        t = t.splitlines()[-1] if t else t
    hits = [r for r in RATINGS if re.search(rf"\b{r}\b", t)]
    return hits[0] if len(hits) == 1 else "unparsed"


@torch.inference_mode()
def cmd_judge(data: Path, who: str) -> None:
    from transformers import AutoModelForImageTextToText, AutoProcessor

    mid, rev = JUDGES[who]
    proc = AutoProcessor.from_pretrained(mid, revision=rev)
    model = AutoModelForImageTextToText.from_pretrained(
        mid, revision=rev, dtype=torch.bfloat16).to("cuda").eval()
    rows = []
    for r in read_csv(mdir(data) / "key.csv"):
        img = Image.open(mdir(data) / "blind" / f"{r['id']}.jpg").convert("RGB")
        msgs = [{"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": RATING_DEFINITION + (ASK_1 if ROUND == 1 else ASK_2)}]}]
        inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                       return_dict=True, return_tensors="pt").to("cuda")
        if "pixel_values" in inp:
            inp["pixel_values"] = inp["pixel_values"].to(torch.bfloat16)
        out = model.generate(**inp, max_new_tokens=8 if ROUND == 1 else 96, do_sample=False)
        text = proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        rows.append([r["id"], parse_rating(text), " ".join(text.split())[:200]])
    write_csv(mdir(data) / "blind" / f"annot_{who}.csv", ["id", "rating", "raw"], rows)
    print(f"{who}:", Counter(x[1] for x in rows))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def cmd_decide(data: Path, b: str) -> None:
    key = read_csv(mdir(data) / "key.csv")
    ann = {w: {r["id"]: r["rating"].strip() for r in read_csv(mdir(data) / "blind" /
                                                               f"annot_{w}.csv")}
           for w in ("qwen", b, "sonnet")}
    bad = {w: [r["id"] for r in key if a.get(r["id"]) not in RATINGS] for w, a in ann.items()}
    if any(bad.values()):
        raise SystemExit(f"missing or unparsed ratings: {bad}")
    ctrl = [r for r in key if r.get("control") == "True"]
    key = [r for r in key if r.get("control") != "True"]
    valid = list(ann)
    if ctrl:
        valid = []
        for w, a in ann.items():
            caught = sum(a[r["id"]] != "good" for r in ctrl)
            ok = caught >= CTRL_PASS
            print(f"  {w:<8} controls rated partial or bad: {caught}/{len(ctrl)}  "
                  f"{'valid' if ok else 'NOT VALID'}")
            valid += [w] if ok else []
    if not valid:
        print("no valid judge: gate undecided, P3 not testable")
        return
    rows, good = [], 0
    for r in key:
        rs = [ann[w][r["id"]] for w in valid]
        if len(valid) == 3:
            top, n = Counter(rs).most_common(1)[0]
            vote = top if n >= 2 else "no_consensus"
        elif len(valid) == 2:
            vote = rs[0] if rs[0] == rs[1] else "no_consensus"
        else:
            vote = rs[0]
        good += vote == "good"
        rows.append([r["id"], vote, *[ann[w][r["id"]] for w in ann], r["label"],
                     r["institution"], r["file"]])
    write_csv(mdir(data) / "votes.csv",
              ["id", "vote", *[f"by_{w}" for w in ann], "label", "institution", "file"], rows)
    lo, hi = wilson(good, len(key))
    print(f"valid judges: {valid}" + ("  (single-judge evidence)" if len(valid) == 1 else ""))
    print(f"votes: {dict(Counter(x[1] for x in rows))}")
    for w in ann:
        agree = sum(ann[w][x[0]] == x[1] for x in rows) / len(rows)
        print(f"  {w:<8} {dict(Counter(ann[w][r['id']] for r in key))}  "
              f"agrees with vote {agree:.2f}")
    print(f"rated good: {good}/{len(key)} = {good / len(key):.3f} (Wilson 95% CI {lo:.3f} to "
          f"{hi:.3f}), gate {GATE}: {'PASS' if good / len(key) >= GATE else 'FAIL'}")
    by = {}
    for x in rows:
        by.setdefault(x[-2], Counter())[x[1]] += 1
    print("per museum:", {k: dict(v) for k, v in by.items()})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["sample", "judge", "decide"])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--model", default="qwen", choices=list(JUDGES))
    ap.add_argument("--b", default="pixtral", choices=["pixtral", "internvl"])
    ap.add_argument("--round", type=int, default=1, choices=[1, 2])
    a = ap.parse_args()
    global ROUND
    ROUND = a.round
    data = Path(a.data_dir)
    if a.command == "sample":
        cmd_sample(data)
    elif a.command == "judge":
        cmd_judge(data, a.model)
    else:
        cmd_decide(data, a.b)


if __name__ == "__main__":
    main()
