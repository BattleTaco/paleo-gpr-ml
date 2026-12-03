"""DINOv2 embeddings for specimen photos, plus a first look at what they encode.

    python -m src.vision.embed_specimens --data-dir data/raw/specimen_photos/gbif_pilot

Embeds two views of every photo:
- full:   the photo as it is
- cutout: the SAM 2 cutout on white (needs segment_specimens.py first), so background,
          trays, labels and scale bars are gone

Then a leave-one-out k-nearest-neighbour probe (cosine, k=10) on each view:
- class accuracy:            can neighbours tell the fossil class?
- museum accuracy:           can neighbours tell which museum took the photo?
- cross-museum class acc.:   class accuracy when neighbours from the same museum are banned

The last one is the shortcut check. If class accuracy drops a lot once same-museum neighbours
are banned, the embedding is partly recognizing photo style, not fossils. That is the same kind
of confound I worry about in the GPR work (synthetic looks different from real), so I want a
number on it before training anything.

This is exploratory, not a result. No held-out split, no tuning, nothing to report yet.
Saves <data-dir>/_emb/embeddings_<view>.npz (files, labels, institutions, vectors).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image

DINO_ID = "facebook/dinov2-large"


@torch.inference_mode()
def embed(paths: list[Path], model, proc, device: str, bs: int = 64) -> np.ndarray:
    out = []
    for i in range(0, len(paths), bs):
        imgs = [Image.open(p).convert("RGB") for p in paths[i:i + bs]]
        batch = proc(images=imgs, return_tensors="pt").to(device)
        with torch.autocast(device, dtype=torch.bfloat16):
            v = model(**batch).pooler_output
        out.append(torch.nn.functional.normalize(v.float(), dim=-1).cpu())
    return torch.cat(out).numpy()


def knn_probe(x: np.ndarray, y: np.ndarray, group: np.ndarray | None = None, k: int = 10) -> float:
    """Leave-one-out kNN accuracy. If group is given, same-group neighbours are excluded."""
    t = torch.from_numpy(x).cuda()
    sim = t @ t.T
    sim.fill_diagonal_(-2)
    if group is not None:
        g = torch.from_numpy(np.unique(group, return_inverse=True)[1]).cuda()
        sim[g[:, None] == g[None, :]] = -2
    idx = sim.topk(k, dim=1).indices.cpu().numpy()
    valid = (sim.topk(k, dim=1).values.cpu().numpy() > -2)
    correct = 0
    for i in range(len(y)):
        nb = y[idx[i][valid[i]]]
        if len(nb) == 0:
            continue
        vals, counts = np.unique(nb, return_counts=True)
        correct += vals[counts.argmax()] == y[i]
    return correct / len(y)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    args = ap.parse_args()
    data = Path(args.data_dir)
    with open(data / "manifest.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    labels = np.array([r["label"] for r in rows])
    insts = np.array([r["institution"] for r in rows])

    from transformers import AutoImageProcessor, AutoModel

    device = "cuda"
    proc = AutoImageProcessor.from_pretrained(DINO_ID)
    model = AutoModel.from_pretrained(DINO_ID).to(device).eval()

    views = {"full": [data / r["file"] for r in rows]}
    cut = [data / "_seg" / "cutouts" / r["file"] for r in rows]
    if all(p.exists() for p in cut):
        views["cutout"] = cut
    else:
        print("no cutouts yet, run segment_specimens.py first for the cutout view")

    (data / "_emb").mkdir(exist_ok=True)
    print(f"{len(rows)} photos, {len(set(labels))} classes, {len(set(insts))} museums")
    print(f"{'view':<8}{'class acc':>11}{'museum acc':>12}{'cross-museum class acc':>24}")
    for name, paths in views.items():
        x = embed(paths, model, proc, device)
        np.savez_compressed(data / "_emb" / f"embeddings_{name}.npz", x=x, labels=labels,
                            institutions=insts, files=np.array([r["file"] for r in rows]))
        print(f"{name:<8}{knn_probe(x, labels):>11.3f}{knn_probe(x, insts):>12.3f}"
              f"{knn_probe(x, labels, group=insts):>24.3f}", flush=True)
    chance = max(np.unique(labels, return_counts=True)[1]) / len(labels)
    print(f"majority-class baseline: {chance:.3f}")


if __name__ == "__main__":
    main()
