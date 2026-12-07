# Experiment 10 results: cutting out the fossil doesn't remove the museum

**Date**: 2026-12-05
**Pre-registration**: `docs/experiments/experiment_10_cutout_probe.md` (written after 09b's
hand-check failed, before any view existed; the pool size was logged before any probe ran)
**Code**: `src/vision/cutout_probe.py`, figures `src/vision/plot_setup_swap.py`, output in
`results/experiment_10/`, logs `results/logs/exp10_*.log`
**Figure**: `results/figures/exp10_cutout_retained.png`

## Question

Experiment 04 wanted to ask this and its masks failed twice. If you keep only the fossil, or only
the setup around it, how much of the within-genus museum signal is left? This time:

- every image was edited only with its own mask;
- every museum's photos got the same edit;
- each probe was trained and scored on one kind of image.

## Result

1115 single-view photos in 19 genus cells, masks from the pool that passed K0b (0.96).

| | DINOv2 | SigLIP 2 |
|---|---|---|
| Museum signal, full photo (P1n) | 0.78 | 0.94 |
| D0, genus kept by the cutout (bar 0.80) | 0.90 [0.86, 0.95], pass | 0.87 [0.82, 0.92], pass |
| R_C, museum kept by the cutout | **0.86** [0.79, 0.93] | **0.83** [0.78, 0.88] |
| R_B, museum kept by the background alone | **1.09** [1.02, 1.16] | **1.00** [0.98, 1.02] |

- **D0 passes.** A cutout still shows the fossil.
- **M1 is refuted on both backbones.** Cutting out the fossil keeps 83 to 86% of the museum
  signal, not half or less.
- **M2 is supported on both.** The setup alone keeps all of it.
- **M3 is supported.** Both backbones give the same verdicts.

Section 4 allowed this combination: the museum can be read from the fossil and from the setup,
each on its own.

## How this fits with 09b

These are different questions, and the two results don't clash.

- **09b** asked what a probe trained on full photos *relies on* when fossil and background
  disagree. It mostly followed the background, though the hand-check means that can't be taken
  at face value.
- **Experiment 10** asks what is *available*. A probe that only ever sees cutouts finds the
  museum in them almost as well.

The signal is redundant. It sits in the setup, and enough of it sits on the fossil side that
removing the setup barely helps.

## What survives in the cutout (exploratory)

- **Not framing, not camera colour.** Cropping the cutout to its box (0.86 and 0.78) or
  white-balancing it (0.84 and 0.80) barely changes what it keeps. Both were registered in
  section 5.
- **Much of it is the outline.** I added this after the result, because both C and B show the
  fossil's outline and section 7 didn't list it.
  - The mask alone, as a black shape on white, keeps 0.78 and 0.72 of the museum signal.
  - Cropped, with no position or size in the frame, it keeps 0.72 and 0.65.
  - Mask shapes differ by museum: NHMUK masks are the most ragged, FMNH the smoothest. LACM
    fossils fill about 10% of the frame where the others fill about 30%.
- **Not one museum pair.** Leaving out the 4 cells that hold both FMNH and YPM moves every ratio
  by under 0.05.

**What I can't separate:** the outline differs between museums either because museums hold
differently prepared, broken or matrix-bound material (collection content), or because SAM cuts
each museum's photos differently (the setup leaking into the mask). Both are likely. So M1's
refutation stands, but "the fossil's own appearance carries the museum" is not shown. What
is shown is narrower and still useful: **cutting out the background doesn't remove the museum
signal.**

## What this means for the shortcut question

Background removal is the obvious fix for a museum shortcut, and here it doesn't work. On frozen
embeddings, a probe still names the museum from the cutout almost as well as from the photo. A
model that has to generalise across collections needs something other than cleaner cutouts: for
example the embedding-level erasure tried in experiment 06, or training across museums inside
each genus.

## Limits

- **19 genus cells**, under the 20 that experiment 07's script calls well powered. I logged this
  before any probe ran, and the CIs reflect it. Only 4 classes feed the D0 guard.
- **Single-view photos only.**
- **One mask method (SAM 2.1 with a Grounding DINO box).** The outline result could change with
  another segmenter.
- **The outline analysis was added after the result.** It is reported as exploratory and
  changes how M1 can be read, not what the rule decided.

## What next

- **Which outline cause is it?** Score masks from a second segmenter, or smooth and fill the
  masks to remove SAM's raggedness, and see whether the outline's museum signal drops. That
  needs its own pre-registration.
- **Paper:** M1 refuted with D0 passing, plus M2 supported, is a candidate paper result. The
  claim would be "background removal doesn't remove the museum signal", with the outline caveat
  stated next to it.

## `research-integrity-check`

| # | Item | Verdict | Evidence |
|---|---|---|---|
| 1 | Pre-registered | PASS | Rules fixed in experiment 10 sections 2 and 4 before any view existed. The pool size and the outline views are logged in section 9 with dates and reasons |
| 2 | Controlled | PASS, narrowed | Views differ only in pixels, and every museum gets the same edit. The outline is a channel I didn't control, so the claim is limited to "cutting out the background doesn't remove the signal" |
| 3 | Leak-free | PASS | Folds over specimen groups inside each genus cell (experiment 07's code, unchanged); each view is trained and scored on its own |
| 4 | Uncertainty | PASS | 5 fold seeds; bootstrap over genera, 10,000 resamples; 19 cells stated as a limit; no "proves" |
| 5 | Physics-grounded | N-A | No synthetic GPR data |
| 6 | Scoped | PASS | Frozen embeddings, single-view museum photos, two backbones; nothing about field photos |
| 7 | Reproducible | PASS | `.venv`, seeds in code, every view and embedding hashed in section 9, 82 tests pass (`tests/test_cutout_probe.py`) |
| 8 | Logged | PASS | Pre-registration section 9, this note, logs `exp10_*.log` |
| 9 | Honest about negatives | PASS | M1 is reported as refuted, and the exploratory outline result that weakens the fossil reading is reported with it |
| 10 | Voice | PASS | No em dashes or "--" in the note, the pre-registration or the code |

All items pass. Experiment 03's T1 and F1 to F6 are the GPR figures, so this result has no slot
there. It belongs in the museum-photo part of the paper, with `exp10_cutout_retained.png` as its
figure and the outline caveat next to it.

**Correction, 2026-12-07.** The SigLIP 2 R_B upper bound was printed as 1.03; result.json has
1.0245, which rounds to 1.02. Found in the pre-submission review. No verdict changes.
