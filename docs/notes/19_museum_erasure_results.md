# Experiment 06 results: erasing the museum directions doesn't help transfer

**Date**: 2026-12-04
**Pre-registration**: `docs/experiments/experiment_06_museum_erasure.md` (code checks, result and
the exploratory check are in its section 8 log)
**Code**: `src/vision/museum_erasure.py`, output in `results/experiment_06/`, logs
`results/logs/exp06_erasure.log`. The exploratory kNN check is
`python -m src.vision.museum_erasure --data-dir ... --explore-knn`, output in
`results/experiment_06/explore_knn_museum.json`

## Question

Experiments 04 and 05 kept finding the museum in the embedding and couldn't take it out of the
pixels. Here I took it out of the embedding: erase the linear directions along which museum
varies inside a class, and see whether the class probe then does better on a museum it never saw.

## What I did

Same frozen experiment 04 vectors (hashes checked), same probe, folds and bootstrap. LEACE,
written in numpy, fit on within-class residuals against the (class, museum) one-hot, so it
targets museum-within-class directions. It does not guarantee that class-mean differences
survive: where they overlap a museum direction, they go too. Refit on the
training photos in every fold; the held-out museum never touches it. Control: the same number of
random directions erased, five draws. Rank of the eraser: 51 to 57 per held-out museum, 62 to 66
per A_in fold, out of 1024 (DINOv2) and 1152 (SigLIP 2) dimensions.

## Results

Class balanced accuracy, 95% CI over specimen groups. Chance 0.067 (A_in), 0.071 (A_out).

| | DINOv2 raw | erased | random | SigLIP 2 raw | erased | random |
|---|---|---|---|---|---|---|
| A_in | 0.758 | 0.739 | 0.750 | 0.765 | 0.732 | 0.753 |
| A_out | 0.472 | 0.454 | 0.466 | 0.444 | 0.436 | 0.437 |
| G | 0.286 | 0.285 | 0.284 | 0.321 | 0.296 | 0.316 |

| Claim | DINOv2 | SigLIP 2 |
|---|---|---|
| L1, linear museum probe after erasure | 0.000, supported (see below) | 0.000, supported (see below) |
| L2, A_out gain from erasure | -0.019 [-0.032, -0.005], refuted | -0.008 [-0.025, 0.007], refuted |
| L2, erased minus random | -0.012 [-0.023, -0.002] | -0.001 [-0.015, 0.014] |
| L3, same sign on both | supported: both gains are negative | |

## What it means

1. **Erasure did not help on an unseen museum.** On DINOv2 it made things slightly worse, by
   more than erasing random directions did. On SigLIP 2 it changed nothing. In both cases it cost
   accuracy inside the training museums (A_in down 0.019 and 0.033). SigLIP 2's G shrank by 0.025,
   but only because A_in fell; that is the same pattern as experiment 05 and is not a smaller
   shortcut.
2. **The directions where museum varies inside a class carry class information that transfers.**
   Taking them out costs DINOv2 more than taking out as many random directions. That fits the
   museums holding different kinds of fossil within a class (genera, preservation, localities),
   which would be real content and not setup. It is consistent with that reading, not proof of
   it; a genus-matched test is still the way to check.
3. **L1's zero is mechanical, so I don't lean on it.** LEACE makes each museum's mean equal within
   a class on the data it was fit to. A balanced linear probe trained on that data then has nothing
   to fit and predicts one museum for everything, which is exactly chance. So L1 shows the eraser
   did what LEACE promises, nothing more.
4. **The museum is still readable after erasure, just not linearly.** An exploratory check I added
   after seeing L1 (kNN instead of logistic regression, one fold seed, not part of any decision):
   museum within class, excess over chance, goes from 0.462 to 0.307 on DINOv2 and from 0.623 to
   0.298 on SigLIP 2. Linear erasure removed about a third to a half of what kNN can find, and the
   rest sits in the neighbourhood structure. The kNN class probe's A_out did not rise either
   (0.442 to 0.427 and 0.396 to 0.403).
5. **No class gains much, and the losses are uneven.** Per-class recall on unseen museums, erased
   minus raw: on DINOv2 Merostomata drops most (-0.152; 125 of its 198 photos are YPM, so the
   museum and the class overlap heavily there), and only four classes gain at all, by
   0.034 at most. On SigLIP 2 Gastropoda (-0.111), Trilobita (-0.083) and Elasmobranchii (-0.081)
   drop most, while Echinoidea (+0.070), Cephalopoda and Anthozoa (+0.057) gain. The classes
   don't line up across the two backbones, so I read these as noise around a small average
   change, not as a class-specific effect. Exploratory, in
   `results/experiment_06/<backbone>.json` under `per_class_recall_out`.

## Limits

- Linear erasure only. A nonlinear eraser could remove more museum signal, but it would also be
  much easier to let class leak into it, and the result here (erasure removes some class signal
  that transfers) makes me expect the same trade-off.
- The concept is museum within class, fit on five museums at a time. The sixth museum's own style
  can sit in directions the other five never needed.
- One dataset, 3407 photos, 6 museums. Small for a 50 to 60 dimensional eraser per fold, though
  the random control shows the rank alone isn't what hurt.

## Where this leaves the shortcut question

Three tries at removing the museum (masks, edge blanking, linear erasure) and none raised A_out.
The masks were untestable; the other two were tested and didn't help. Nothing here rules out
background as a cause. What it does say is that the gap doesn't come from a museum signal that
can be cut out cleanly without losing class information. The directions that separate museums
also carry class information that partly carries over, which points at content differing between
collections as at least part of the story.

The test that would separate setup from content is the genus-matched one (experiment 05 section 7):
a targeted download of genera that several museums hold, enough for 20 specimen groups per museum
per genus. That's a new data freeze and its own pre-registration.

`research-integrity-check`: pre-registered with code checks logged before the run; frozen inputs
checked by hash; eraser refit inside every fold; paired CIs over 10,000 resamples; random-rank
control; L1's mechanical zero and the after-the-fact kNN check both stated as such; negative
result reported as the finding. No figure or paper table yet.
