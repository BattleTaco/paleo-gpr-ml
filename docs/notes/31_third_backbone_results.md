# Experiment 13: a third backbone family gets the same verdicts

**Date**: 2026-12-07
**Pre-registration**: `docs/experiments/experiment_13_third_backbone.md` (commit b466de0, before any
image was embedded)
**Code**: `src/vision/third_backbone.py` (b29c279), `tests/test_third_backbone.py`
**Result**: `results/experiment_13/result.json`, per-experiment outputs under `results/experiment_13/`
**Feeds**: paper B, the "Two backbones" limitation and the robustness paragraph.

---

## Short version

- **T1 supported.** ConvNeXt-Large, a convolutional network trained with ImageNet labels, gives the
  same verdict as DINOv2 and SigLIP 2 on all eight registered verdicts. No flips, nothing
  inconclusive that wasn't already.
- T0, the guard, passes: ConvNeXt's cutouts still carry the genus (Q_C 0.90), so 10 M1 and M2 are
  judged.
- The three reported-only verdicts match too: 07 M2 inconclusive, 10b O1 refuted, 10b O3 supported,
  the same as on both earlier backbones.

## What ran

`timm/convnext_large.fb_in22k_ft_in1k` at `dc2e53f`, pooled 1536-d features, timm's own eval
transform, bf16, L2-normalised. Same images, views, pools, folds, seeds, bootstrap and bars as the
original experiments, with the analysis functions imported unchanged from `fc5bd33`.

Code checks: embedding 32 photos twice gave identical vectors (max difference 0). Every written file
has the same files, ids and order as the DINOv2 file next to it, finite, unit length, 1536 columns.
The verdict comparison has a unit test that flags a flip. All passed before the analysis ran.

## Verdicts

| Verdict | Claim | ConvNeXt | DINOv2 | SigLIP 2 |
|---|---|---|---|---|
| 04 P1 | museum in the embedding, within a class | supported | supported | supported |
| 04 P2 | class probe pays for it on an unseen museum | supported | supported | supported |
| 07 M1 | museum readable inside one genus | supported | supported | supported |
| 07 M3 | the class gap at genus level | supported | supported | supported |
| 10 M1 | the setup carries most of the signal | refuted | refuted | refuted |
| 10 M2 | the setup alone carries it | supported | supported | supported |
| 10b O2 | gross shape carries most of the outline's signal | supported | supported | supported |
| 11 S1 | the signal isn't the species mix | supported | supported | supported |

## Numbers next to the other two

| Number | ConvNeXt | DINOv2 | SigLIP 2 |
|---|---|---|---|
| 04 gap G | 0.36 [0.33, 0.37] | 0.29 [0.26, 0.30] | 0.32 [0.29, 0.33] |
| 10 R_C, cutout share kept | 0.88 [0.83, 0.93] | 0.86 [0.79, 0.93] | 0.83 [0.78, 0.88] |
| 10 R_B | 0.94 [0.86, 1.00] | 1.09 | 1.00 |
| 10 Q_C | 0.90 | 0.90 | 0.87 |

The supervised CNN loses a little more on an unseen museum than either of the other two (G 0.36),
and keeps a little more of the museum signal in a cutout. So if anything a label-trained model is
at least as exposed to the shortcut, which fits the threat I wrote down: ImageNet labels never name
a museum, so it had no reason to learn the museum on purpose, and it did anyway.

## What changes in the paper

The limitation "Two backbones. A third family would make 'not one model's quirk' firmer" can go.
Paper B now rests on three families: self-supervised (DINOv2), trained against text (SigLIP 2) and
trained with class labels (ConvNeXt), and every verdict a reader would quote is the same on all
three.
