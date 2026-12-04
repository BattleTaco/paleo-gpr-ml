"""Experiment 05: embed the probe set in three views (full, center, ring), both backbones.

    python -m src.vision.blank_views preview --data-dir D
    python -m src.vision.blank_views embed   --data-dir D --backbone dinov2
    python -m src.vision.blank_views embed   --data-dir D --backbone siglip2
    python -m src.vision.blank_views check   --data-dir D

Views (experiment 05, section 1), applied on the original pixels before resizing:
- full:   the photo as is
- center: outer band (15% of width left and right, 15% of height top and bottom) set to grey 128
- ring:   the central 70% x 70% set to grey 128, only the band left

Both backbones see the whole frame squashed to a square, no crop: DINOv2 at 224 x 224 with
do_center_crop off, SigLIP 2 at its standard 384 x 384. Writes _emb/exp05_<backbone>_<view>.npz
with the same fields and order as embed_specimens.py. No probe runs here.
"""
from __future__ import annotations

import argparse
import hashlib
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.vision.embed_specimens import BACKBONES, _image_vec, probe_rows

VIEWS = ["full", "center", "ring"]
BAND, GREY = 0.15, (128, 128, 128)
PREVIEW_SEED, PREVIEW_PER_MUSEUM = 5, 3


def band_box(w: int, h: int, frac: float = BAND) -> tuple[int, int, int, int]:
    """Central box (left, top, right, bottom) that stays in the center view."""
    dx, dy = round(w * frac), round(h * frac)
    return dx, dy, w - dx, h - dy


def blank(img: Image.Image, view: str, frac: float = BAND) -> Image.Image:
    if view == "full":
        return img
    left, t, r, b = band_box(img.width, img.height, frac)
    if view == "center":
        out = Image.new("RGB", img.size, GREY)
        out.paste(img.crop((left, t, r, b)), (left, t))
        return out
    if view == "ring":
        out = img.copy()
        out.paste(Image.new("RGB", (r - left, b - t), GREY), (left, t))
        return out
    raise ValueError(view)


def load_processor(backbone: str):
    from transformers import AutoImageProcessor

    mid, rev = BACKBONES[backbone]
    if backbone == "dinov2":
        return AutoImageProcessor.from_pretrained(mid, revision=rev, do_center_crop=False,
                                                  size={"height": 224, "width": 224})
    return AutoImageProcessor.from_pretrained(mid, revision=rev)


def out_path(data: Path, backbone: str, view: str) -> Path:
    return data / "_emb" / f"exp05_{backbone}_{view}.npz"


def _load(p: Path) -> Image.Image:
    return Image.open(p).convert("RGB")


@torch.inference_mode()
def cmd_embed(data: Path, backbone: str, bs: int = 64) -> None:
    from transformers import AutoModel

    mid, rev = BACKBONES[backbone]
    rows = probe_rows(data)
    paths = [data / r["file"] for r in rows]
    proc = load_processor(backbone)
    model = AutoModel.from_pretrained(mid, revision=rev).to("cuda").eval()
    xs: dict[str, list] = {v: [] for v in VIEWS}
    with ThreadPoolExecutor(8) as pool:
        for i in range(0, len(paths), bs):
            imgs = list(pool.map(_load, paths[i:i + bs]))
            for v in VIEWS:
                batch = proc(images=[blank(im, v) for im in imgs], return_tensors="pt").to("cuda")
                if i == 0 and v == "full":
                    print(f"{backbone}: model input {tuple(batch['pixel_values'].shape[-2:])}")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    vec = _image_vec(model, batch)
                xs[v].append(torch.nn.functional.normalize(vec.float(), dim=-1).cpu())
            if i % (bs * 10) == 0:
                print(f"  {i}/{len(paths)}", flush=True)
    for v in VIEWS:
        x = torch.cat(xs[v]).numpy()
        dest = out_path(data, backbone, v)
        dest.parent.mkdir(exist_ok=True)
        np.savez_compressed(dest, x=x, files=np.array([r["file"] for r in rows]),
                            labels=np.array([r["label"] for r in rows]),
                            institutions=np.array([r["institution"] for r in rows]),
                            groups=np.array([r["group"] for r in rows]))
        print(f"{backbone} {v}: {x.shape} -> {dest}")


def cmd_check(data: Path) -> None:
    files = np.array([r["file"] for r in probe_rows(data)])
    for backbone in BACKBONES:
        for v in VIEWS:
            z = np.load(out_path(data, backbone, v), allow_pickle=False)
            x = z["x"]
            assert np.array_equal(z["files"], files), f"{backbone} {v}: not in probe-set order"
            assert np.isfinite(x).all(), f"{backbone} {v}: non-finite values"
            assert np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-3), f"{backbone} {v}: norm"
            sha = hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
            print(f"{backbone:<8} {v:<7} {x.shape}  ok  sha256 {sha}")


def cmd_preview(data: Path) -> None:
    rows = sorted(probe_rows(data), key=lambda r: r["file"])
    by: dict[str, list] = {}
    for r in rows:
        by.setdefault(r["institution"], []).append(r)
    rng = random.Random(PREVIEW_SEED)
    out = data / "_emb" / "exp05_preview"
    out.mkdir(parents=True, exist_ok=True)
    for m, rs in sorted(by.items()):
        for r in rng.sample(rs, PREVIEW_PER_MUSEUM):
            img = _load(data / r["file"])
            h = 360
            w = max(1, round(img.width * h / img.height))
            canvas = Image.new("RGB", (3 * w + 40, h), "white")
            for k, v in enumerate(VIEWS):
                canvas.paste(blank(img, v).resize((w, h)), (k * (w + 20), 0))
            canvas.save(out / f"{m}_{Path(r['file']).stem}.jpg", quality=85)
    print(f"previews in {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["preview", "embed", "check"])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--backbone", choices=list(BACKBONES), default="dinov2")
    a = ap.parse_args()
    data = Path(a.data_dir)
    if a.command == "preview":
        cmd_preview(data)
    elif a.command == "embed":
        cmd_embed(data, a.backbone)
    else:
        cmd_check(data)


if __name__ == "__main__":
    main()
