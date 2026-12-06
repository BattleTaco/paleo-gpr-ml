"""Frozen embeddings of the experiment 04 probe set, one file per backbone (milestone 5).

    python -m src.vision.embed_specimens embed --data-dir D --backbone dinov2
    python -m src.vision.embed_specimens embed --data-dir D --backbone siglip2
    python -m src.vision.embed_specimens check --data-dir D

The probe set is every row of _groups/groups.csv with use = True. Only the full view: the mask
gate failed twice, so P3 and the cutout view are off (experiment 04, section 10).

Backbones (experiment 04, section 5), revisions pinned:
- dinov2:  facebook/dinov2-large, pooler output, 1024-d
- siglip2: google/siglip2-so400m-patch14-384, image features, 1152-d

Vectors are L2-normalised and saved in groups.csv order to
<data-dir>/_emb/<backbone>_full_probe.npz with x, files, labels, institutions, groups.
No probe runs here. The probes and P1, P2, P4 are milestone 6.

`check` makes sure each file is complete, finite, unit length and in probe-set order, compares
the DINOv2 vectors with the ones cached for the specimen groups in milestone 3, and prints a
SHA-256 of each vector array for the freeze record.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image

BACKBONES = {
    "dinov2": ("facebook/dinov2-large", "47b73ee"),
    "siglip2": ("google/siglip2-so400m-patch14-384", "e8e4872"),
}
DINO_ID = BACKBONES["dinov2"][0]


def _image_vec(model, batch) -> torch.Tensor:
    if "siglip" in model.config.model_type:
        o = model.get_image_features(**batch)
        # transformers 5 returns an output object here, older versions a plain tensor
        return o if isinstance(o, torch.Tensor) else o.pooler_output
    return model(**batch).pooler_output


@torch.inference_mode()
def embed(paths: list[Path], model, proc, device: str, bs: int = 64) -> np.ndarray:
    out = []
    for i in range(0, len(paths), bs):
        imgs = [Image.open(p).convert("RGB") for p in paths[i:i + bs]]
        batch = proc(images=imgs, return_tensors="pt").to(device)
        with torch.autocast(device, dtype=torch.bfloat16):
            v = _image_vec(model, batch)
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


def probe_rows(data: Path) -> list[dict]:
    with open(data / "_groups" / "groups.csv", encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if r["use"] == "True"]


def out_path(data: Path, backbone: str) -> Path:
    return data / "_emb" / f"{backbone}_full_probe.npz"


def cmd_embed(data: Path, backbone: str) -> None:
    from transformers import AutoImageProcessor, AutoModel

    mid, rev = BACKBONES[backbone]
    rows = probe_rows(data)
    proc = AutoImageProcessor.from_pretrained(mid, revision=rev)
    model = AutoModel.from_pretrained(mid, revision=rev).to("cuda").eval()
    x = embed([data / r["file"] for r in rows], model, proc, "cuda")
    dest = out_path(data, backbone)
    dest.parent.mkdir(exist_ok=True)
    np.savez_compressed(dest, x=x, files=np.array([r["file"] for r in rows]),
                        labels=np.array([r["label"] for r in rows]),
                        institutions=np.array([r["institution"] for r in rows]),
                        groups=np.array([r["group"] for r in rows]))
    print(f"{backbone}: {x.shape} -> {dest}")


def cmd_check(data: Path) -> None:
    rows = probe_rows(data)
    files = np.array([r["file"] for r in rows])
    for backbone in BACKBONES:
        z = np.load(out_path(data, backbone), allow_pickle=False)
        x = z["x"]
        norms = np.linalg.norm(x, axis=1)
        assert np.array_equal(z["files"], files), f"{backbone}: files not in probe-set order"
        assert np.isfinite(x).all(), f"{backbone}: non-finite values"
        assert np.allclose(norms, 1, atol=1e-3), f"{backbone}: not unit length"
        # identical vectors are only allowed inside one specimen group (no split can part them)
        _, inv = np.unique(x.round(5), axis=0, return_inverse=True)
        seen: dict[int, set] = {}
        for k, g in zip(inv.ravel(), z["groups"]):
            seen.setdefault(int(k), set()).add(g)
        assert all(len(g) == 1 for g in seen.values()), f"{backbone}: repeat across groups"
        n_rep = len(x) - len(seen)
        sha = hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
        print(f"{backbone:<8} {x.shape}  finite, unit length, probe order, "
              f"{n_rep} repeat(s) within a group  sha256 {sha}")
    old = np.load(data / "_emb" / "dinov2_full_kept.npz", allow_pickle=False)
    pos = {f: i for i, f in enumerate(old["files"])}
    new = np.load(out_path(data, "dinov2"), allow_pickle=False)["x"]
    cos = np.array([new[i] @ old["x"][pos[f]] for i, f in enumerate(files)])
    print(f"dinov2 vs milestone 3 cache: cosine min {cos.min():.4f}, median {np.median(cos):.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["embed", "check"])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--backbone", choices=list(BACKBONES), default="dinov2")
    a = ap.parse_args()
    data = Path(a.data_dir)
    if a.command == "embed":
        cmd_embed(data, a.backbone)
    else:
        cmd_check(data)


if __name__ == "__main__":
    main()
