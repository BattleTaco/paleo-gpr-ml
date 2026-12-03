"""Sort downloaded photos into specimen photos and everything else, zero-shot with SigLIP 2.

    python -m src.vision.filter_photo_type --data-dir data/raw/specimen_photos/gbif_pilot

Why: in the 60-photo GBIF test, about one photo in six was not a fossil. NHMUK attaches scans of
its handwritten register pages to specimen records, and Field Museum and Yale have label cards
and scale-bar-only shots. The URLs are opaque, so a filename filter cannot catch them. A model
that matches images to text descriptions can.

Each photo gets a score for each photo type (the best of a few prompts per type). The type with
the highest score wins. Output, in <data-dir>/_filter/:
- photo_type.csv     file, label, institution, predicted type, per-type scores, keep
- grid_<type>.jpg    up to 48 photos of each type, so I can check the sorting by eye

Nothing is deleted. Later steps read `keep` from photo_type.csv.
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

SIGLIP_ID = "google/siglip2-so400m-patch14-384"
KEEP_TYPE = "specimen"
# A specimen photographed next to its label scores close on both. A label card alone scores far
# higher on label. In the 60-photo test the gap was 0.03 to 0.05 for the first and 0.10 to 0.15
# for the second, so I keep "label" photos whose gap is under this. Recheck on every new source.
LABEL_MARGIN = 0.07

# Several phrasings per type. A photo's score for a type is its best match among them.
PHOTO_TYPES = {
    "specimen": ["a fossil specimen", "a fossil in a rock", "a fossil shell", "a fossil bone",
                 "a fossil tooth", "a fossil leaf imprint", "a fossil insect",
                 "a museum photo of a fossil next to a scale bar"],
    "ledger": ["a handwritten ledger page", "a page from an old catalogue book",
               "a scanned page of handwritten text"],
    "label": ["a museum specimen label card with typed text", "a handwritten paper label",
              "a paper tag with text"],
    "scale_only": ["a ruler on a plain background", "a scale bar and color chart"],
}


def _vec(o) -> torch.Tensor:
    # transformers 5 returns an output object here, older versions a plain tensor
    return o if isinstance(o, torch.Tensor) else o.pooler_output


@torch.inference_mode()
def score(paths: list[Path], model, proc, device: str, bs: int = 32) -> np.ndarray:
    prompts = [f"This is a photo of {p}." for ps in PHOTO_TYPES.values() for p in ps]
    owner = np.array([t for t, ps in PHOTO_TYPES.items() for _ in ps])
    text = proc(text=prompts, padding="max_length", max_length=64,
                return_tensors="pt").to(device)
    with torch.autocast(device, dtype=torch.bfloat16):
        t = _vec(model.get_text_features(**text))
    t = torch.nn.functional.normalize(t.float(), dim=-1)
    out = []
    for i in range(0, len(paths), bs):
        imgs = [Image.open(p).convert("RGB") for p in paths[i:i + bs]]
        batch = proc(images=imgs, return_tensors="pt").to(device)
        with torch.autocast(device, dtype=torch.bfloat16):
            v = _vec(model.get_image_features(**batch))
        v = torch.nn.functional.normalize(v.float(), dim=-1)
        out.append((v @ t.T).cpu().numpy())
    sims = np.concatenate(out)
    # best prompt per type
    return np.stack([sims[:, owner == ty].max(1) for ty in PHOTO_TYPES], axis=1)


def grid(paths: list[Path], dest: Path, n: int = 48, tile: int = 192) -> None:
    cols = 8
    rows = (min(n, len(paths)) + cols - 1) // cols
    g = Image.new("RGB", (cols * tile, max(rows, 1) * tile), "white")
    for i, p in enumerate(paths[:n]):
        im = Image.open(p).convert("RGB")
        im.thumbnail((tile, tile))
        g.paste(im, ((i % cols) * tile, (i // cols) * tile))
        ImageDraw.Draw(g).text(((i % cols) * tile + 3, (i // cols) * tile + 3),
                               p.parent.name[:14], fill=(255, 0, 0))
    g.save(dest, quality=85)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    args = ap.parse_args()
    data = Path(args.data_dir)
    with open(data / "manifest.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    paths = [data / r["file"] for r in rows]

    from transformers import AutoModel, AutoProcessor

    device = "cuda"
    proc = AutoProcessor.from_pretrained(SIGLIP_ID)
    model = AutoModel.from_pretrained(SIGLIP_ID).to(device).eval()
    s = score(paths, model, proc, device)
    types = list(PHOTO_TYPES)
    pred = [types[j] for j in s.argmax(1)]
    i_spec, i_lab = types.index(KEEP_TYPE), types.index("label")
    with_label = [p == "label" and sc[i_lab] - sc[i_spec] < LABEL_MARGIN
                  for p, sc in zip(pred, s)]
    keep = [p == KEEP_TYPE or wl for p, wl in zip(pred, with_label)]

    out = data / "_filter"
    out.mkdir(exist_ok=True)
    with open(out / "photo_type.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "label", "institution", "photo_type", *[f"s_{t}" for t in types],
                    "with_label", "keep"])
        for r, p, sc, wl, k in zip(rows, pred, s, with_label, keep):
            w.writerow([r["file"], r["label"], r["institution"], p,
                        *[round(float(x), 4) for x in sc], wl, k])

    rng = random.Random(0)
    for t in types:
        ps = [pa for pa, p in zip(paths, pred) if p == t]
        rng.shuffle(ps)
        if ps:
            grid(ps, out / f"grid_{t}.jpg")
    print(f"{len(rows)} photos")
    for t in types:
        k = pred.count(t)
        print(f"  {t:<11} {k:>5}  ({100 * k / len(rows):.1f}%)")
    by_inst: dict[str, list[int]] = {}
    for r, p in zip(rows, keep):
        by_inst.setdefault(r["institution"], [0, 0])[not p] += 1
    print(f"kept {sum(keep)} (of which {sum(with_label)} specimen-with-label), "
          f"dropped {len(keep) - sum(keep)}")
    print("dropped per museum: " + ", ".join(
        f"{i} {d}/{k + d}" for i, (k, d) in sorted(by_inst.items(), key=lambda x: -x[1][1])))
    print(f"photo_type.csv and grids in {out}")


if __name__ == "__main__":
    main()
