# Experiment 04 results: museum identity in fossil photo embeddings

**Date**: 2026-12-03
**Pre-registration**: `docs/experiments/experiment_04_photo_shortcut.md` (decisions, amendments and
every number below are in its section 10 log)
**Code**: `src/vision/shortcut_probe.py`, output in `results/experiment_04/`

## Question

If a frozen foundation model looks at museum photos of fossils, does it pick up the fossil or the
museum that took the photo? This is the photo-side twin of the GPR question: there the shift is
simulated versus real, here it is one museum versus another.

## Data

GBIF pilot, CC0 specimen photos, 15 macrofossil classes. After the photo filter, specimen
grouping and removing exact copies: 3407 photos in 3392 specimen groups from 6 museums (YPM 1021,
MNHNL 719, USNM 609, FMNH 467, NHMUK 422, LACM 169). Embeddings frozen and hashed before any
probe. Probe: logistic regression on frozen embeddings, kNN as a check.

## Results

Balanced accuracy over 15 classes, 95% bootstrap CI over specimen groups.

| | DINOv2-large | SigLIP 2 |
|---|---|---|
| A_in (museums mixed) | 0.758 [0.744, 0.772] | 0.765 [0.752, 0.778] |
| A_out (test museum unseen) | 0.472 [0.457, 0.502] | 0.444 [0.432, 0.472] |
| **G = A_in - A_out** | **0.286 [0.258, 0.299]** | **0.321 [0.294, 0.333]** |
| G, kNN check | 0.304 | 0.403 |
| **P1**: museum within a class, excess over chance | **0.568 [0.555, 0.580]** | **0.666 [0.657, 0.674]** |

Chance is 0.067. Predicting class from museum alone gets 0.145, so the class mix per museum
explains little of A_in.

| Hypothesis | Bar | Verdict |
|---|---|---|
| P1 museum style is in the embedding | excess >= 0.20, CI above 0 | supported, both backbones |
| P2 the class probe leans on it | G >= 0.05, CI above 0 | supported, both backbones |
| P3 background is a cause | cutout shrinks G | not testable: the mask gate failed twice |
| P4 not one model's quirk | G > 0 on both | supported |

The museum can be told apart within every single class, at 0.40 or more above chance on both
models. Class accuracy falls from about 0.76 to about 0.45 when the test museum is one the probe
has never seen. FMNH is the hardest museum to transfer to (0.35 and 0.31). The gap is largest for
crinoids and echinoids on both models, and among the smallest for cephalopods.

## What this does not show

The tempting headline is "the model learns the museum background". I can't claim that.

Within one class, two museums can hold quite different fossils: other genera, other formations,
other preservation. That alone would make the museum predictable inside a class and make
cross-museum accuracy drop, with no photo style involved at all. My baseline only covers how many
photos of each class a museum has, not what is inside a class. The test that was meant to split
the two was P3 (cut the fossil out and see if the gap shrinks), and it is off because I couldn't
get masks good enough to trust.

So what I can say is narrower and still useful: frozen embeddings of museum fossil photos carry
strong museum identity, and a classifier trained on them loses about 0.3 balanced accuracy on a
museum it hasn't seen, across these six museums and this mix of taxa. I haven't measured how
far that carries to other collections or to my own photos; it is a reason to check before
trusting these models there, not a prediction of the size of the drop. Why it happens is still
open.

SigLIP 2 shows more of everything (P1 and G). Its standard preprocessing keeps the photo edges,
where rulers and labels sit, while DINOv2's center crop throws them away. I logged that before
running anything, and it fits, but I haven't tested it.

One technical note: the bootstrap intervals for A_out and G are lopsided, because a class with
few photos in a museum can drop out of a resample. None of the verdicts is close to its bar, so
it does not change anything here.

## Next, if I take this further

1. Split photo setup from collection content without masks: compare museums on the same genera
   only (GBIF gives full taxonomy for every photo), or blank out the image border at a fixed
   width, which removes most rulers and labels without SAM. Either needs its own pre-registration.
2. Test the crop idea directly: run SigLIP 2 with a center crop, or DINOv2 without one.
3. Section 8 of the pre-registration: my own photos as a descriptive anchor, once they exist.
