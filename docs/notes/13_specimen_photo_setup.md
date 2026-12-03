# Specimen photo pipeline: environment and foundation models

**Date**: 2026-12-03
**Purpose**: Get the 5090 ready to work on fossil specimen photos with pretrained foundation
models, before any photos are in the repo.

## Why I'm doing this

The GPR transfer study is still the spine of the project (note 09). Specimen photos are a
separate track. I want a way to segment, measure, search and eventually identify specimens from
ordinary photos, and the cheapest strong starting point in 2026 is pretrained models, not training
from scratch.

The plan, in order:

1. **Segment** each specimen out of its background with SAM 2. Clean cut-outs make everything
   after this better, and outlines give me measurements when there is a scale bar.
2. **Embed** every specimen with DINOv2 and use the embeddings for similarity search, clustering,
   and catching duplicates or mislabeled photos.
3. **Identify** with a small classifier on top of the embeddings once I have labels, or with my
   existing YOLO setup when there are several specimens per photo.
4. Later, and only if it earns its place: synthetic renders (Blender) for rare classes, and
   verifiable-reward fine-tuning of a vision-language model.

The early ResNet18 fossil-image numbers (99.5%, train-val gap of exactly 0.0) are still unaudited
and still look like a leak. Nothing here builds on them. When photos arrive the split is by
specimen, not by file, for the same reason I split the GPR data by original image ID.

## What I set up

- **Env location**: `.venv/` in the repo root (gitignored), Python 3.13.6. I did not reuse the
  conda env from note 07 because that one lives on the Mac.
- **PyTorch**: `2.14.1+cu130` from the stable index:

  ```
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
  ```

  This changes the runbook (note 12). Back in June the 5090 needed the nightly cu128 build. Stable
  wheels now ship sm_120 kernels, so nightly is no longer needed. Verified
  `torch.cuda.get_device_capability(0) == (12, 0)` and a bf16 matmul on the GPU.
- **Project deps**: `pip install -r requirements-cuda.txt` then `pip install -e . --no-deps`, same
  as the runbook.
- **New deps**: `transformers` (5.25.1), `accelerate`, `huggingface_hub`. I added them to
  `requirements-cuda.txt`. Both models load through transformers, so I don't need the separate
  SAM 2 repo or its build step.
- **Weights** (Hugging Face cache, `~/.cache/huggingface/hub`, about 2 GB total):
  - `facebook/sam2.1-hiera-large` (segmentation, 857 MB)
  - `facebook/dinov2-large` (embeddings, 1024-dim, 1.2 GB)

## Check script

`src/vision/foundation_check.py` loads both models and runs them on a sample image from
scikit-image, so it needs no data:

```
python -m src.vision.foundation_check
python -m src.vision.foundation_check --image path/to/photo.jpg
```

Result on the 5090 (bf16, after a warm-up call):

| check | result |
|---|---|
| SAM 2, one click prompt | 0.036 s per image, predicted IoU 0.93 |
| DINOv2-large embeddings | ~690 images/s at batch 32 |
| peak VRAM | 1.6 GB |

The mask overlay lands in `results/logs/foundation_check/sam2_overlay.png`. On the test image one
center click segmented the whole cup body cleanly. Full test suite still passes in the new env
(34/34).

## Things that bit me

- The first SAM 2 call took 15.7 s because of CUDA kernel setup. I added a warm-up call so the
  timing means something.
- Transformers warns that the checkpoint type is `sam2_video` while I load `Sam2Model`. The image
  model is a subset of the video model, and the mask quality was fine, so I'm ignoring it for now.
- Hugging Face warns about symlinks on Windows. Harmless, the cache just uses more disk. Set
  `HF_HUB_DISABLE_SYMLINKS_WARNING=1` to silence it.

## Where the photos go

`data/raw/specimen_photos/`. `data/raw/` is gitignored, so photos stay local and never hit GitHub.

## Next

1. Copy the photos into `data/raw/specimen_photos/` and do an inventory (count, formats,
   resolution, whether folder names already act as labels, scale bars, specimens per photo).
2. Run SAM 2 over everything and eyeball a sample of the masks before trusting them.
3. DINOv2 embeddings, nearest-neighbor search, and a cluster plot as the first look at structure.
