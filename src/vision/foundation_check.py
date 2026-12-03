"""Sanity check for the specimen-photo foundation models on the 5090.

I use this to confirm SAM 2 (segmentation) and DINOv2 (image embeddings) load and run on the GPU
before pointing them at real specimen photos. It needs no data: by default it runs on a sample
image that ships with scikit-image.

    python -m src.vision.foundation_check
    python -m src.vision.foundation_check --image data/raw/specimen_photos/some_photo.jpg

Outputs go to results/logs/foundation_check/ (gitignored).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

SAM_ID = "facebook/sam2.1-hiera-large"
DINO_ID = "facebook/dinov2-large"
OUT_DIR = Path("results/logs/foundation_check")


def load_image(path: str | None) -> Image.Image:
    if path:
        return Image.open(path).convert("RGB")
    from skimage import data

    return Image.fromarray(data.coffee())


def check_sam(image: Image.Image, device: str) -> dict:
    from transformers import Sam2Model, Sam2Processor

    processor = Sam2Processor.from_pretrained(SAM_ID)
    model = Sam2Model.from_pretrained(SAM_ID).to(device).eval()

    # One positive click in the middle of the frame. For specimen photos the specimen is
    # usually centered, so this is also roughly how I'd prompt it for a first pass.
    w, h = image.size
    inputs = processor(images=image, input_points=[[[[w // 2, h // 2]]]], input_labels=[[[1]]],
                       return_tensors="pt").to(device)
    with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16):
        model(**inputs)  # warm-up, the first call pays for CUDA kernel setup
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model(**inputs)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    masks = processor.post_process_masks(out.pred_masks.float().cpu(), inputs["original_sizes"])[0]
    scores = out.iou_scores.float().cpu().squeeze()
    best = int(scores.argmax())
    mask = masks[0, best].numpy().astype(bool)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    overlay = np.array(image).copy()
    overlay[mask] = (0.5 * overlay[mask] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
    Image.fromarray(overlay).save(OUT_DIR / "sam2_overlay.png")
    return {"sam_seconds": round(dt, 3), "mask_fraction": round(float(mask.mean()), 3),
            "best_iou_score": round(float(scores[best]), 3)}


def check_dino(image: Image.Image, device: str) -> dict:
    from transformers import AutoImageProcessor, AutoModel

    processor = AutoImageProcessor.from_pretrained(DINO_ID)
    model = AutoModel.from_pretrained(DINO_ID).to(device).eval()
    batch = processor(images=[image] * 32, return_tensors="pt").to(device)
    with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16):
        model(**batch)  # warm-up
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        emb = model(**batch).pooler_output
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return {"dino_embedding_dim": int(emb.shape[-1]), "dino_images_per_second": round(32 / dt, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=None, help="optional photo to test on")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA not available, wrong torch wheel?"
    device = "cuda"
    print(f"torch {torch.__version__} on {torch.cuda.get_device_name(0)} "
          f"cc={torch.cuda.get_device_capability(0)}")
    image = load_image(args.image)
    torch.cuda.reset_peak_memory_stats()
    results = {**check_sam(image, device), **check_dino(image, device)}
    results["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    for k, v in results.items():
        print(f"{k:>24}: {v}")
    print(f"mask overlay saved to {OUT_DIR / 'sam2_overlay.png'}")


if __name__ == "__main__":
    main()
