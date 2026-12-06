# Experiment 10c results: a box-free segmenter sees the same elongation, except where there's no fossil to see

**Date**: 2026-12-05
**Pre-registration**: `docs/experiments/experiment_10c_elongation_probe.md` (written before
BiRefNet ran on anything)
**Code**: `src/vision/elongation_probe.py`, figure `src/vision/plot_setup_swap.py`, output in
`results/experiment_10c/`, logs `results/logs/exp10c_*.log`
**Figure**: `results/figures/exp10c_elongation.png`

## Question

Experiment 10b left one number standing: how elongated the SAM mask is names the museum. SAM's
masks came from a Grounding DINO box, and the box decides where the mask stops. If BiRefNet,
which gets no box and no prompt, measures the same elongation, does the museum signal survive?

## Result

1115 photos, 19 genus cells. The probe gets one number per photo.

| | Value | Verdict |
|---|---|---|
| R0: BiRefNet finds the fossil (non-empty >= 0.90, median IoU >= 0.50) | 0.950, 0.986 | pass |
| E1: SAM elongation names the museum (P1n >= 0.10, CI above 0) | 0.231 [0.159, 0.302] | supported |
| E2: BiRefNet elongation keeps it (K_R >= 0.80, lower bound > 0.50) | 0.721 [0.376, 1.153] | **inconclusive** |

- **E1 supported.** One number per photo, with no image model at all, names the museum at P1n
  0.23. That confirms 10b's exploratory finding without a backbone in the way.
- **E2 inconclusive.** The point estimate is between the bars and the CI runs from 0.38 to 1.15,
  so the rule decides nothing.
- **Yet the two segmenters agree closely.** Median IoU 0.986, Spearman 0.90 between the two
  elongations, and per-museum medians within 0.05 of each other.

## Why E2 came out wide (exploratory, added after the result)

Of the 56 photos where BiRefNet found nothing, **54 are YPM**. Looking at them, they are
close-ups of a rock surface with no distinct object in frame. SAM's "fossil" there is an
arbitrary patch of rock; BiRefNet sees no foreground, or a different patch. The registered rule
gives those photos an elongation of 0, all in one museum, which scrambles the probe in the cells
that hold them.

- Leaving those 56 photos out (1059 photos, 16 cells): **K_R 1.00 [0.78, 1.26]**. BiRefNet's
  elongation names the museum exactly as well as SAM's.
- That number was computed after the result and can't replace the registered verdict, which
  stays inconclusive.

## A mask problem K0b missed

About 11% of YPM's photos in this pool (54 of 508) are rock close-ups where SAM's mask isn't a
fossil outline. K0b's 50-mask sample rated 48 good and didn't catch them. I checked whether they
drove the earlier results: dropping the same 56 photos moves experiment 10's R_C and R_B, the
outline's share and 10b's K_H by under 0.05 on both backbones. So experiments 10 and 10b stand,
but this pool carries a small set of meaningless masks that any later mask-based test should
screen out first.

## What it means

- On photos where there is a fossil to outline, a segmenter that never saw SAM's box gets the
  same elongation, and (exploratory) the same museum signal from it. That points away from "the
  box decides where the mask stops" and toward the material: how long and complete the fossils
  are, and how much matrix stays on them, differs between museums inside a genus.
- The registered test didn't decide it, so I'd state it as a lean, not a finding.

For the paper, experiment 10's claim stays as it was. Background removal doesn't remove the
museum signal. The outline caveat can now say the shape signal is gross elongation, which two
unrelated segmenters agree on where the fossil is visible.

## Limits

- **E2 is inconclusive** under the rule. The clean number is post hoc.
- **The empty-mask rule was set before the run** (e = 0, photo kept). It was meant to stop R
  being scored on a filtered pool; it didn't foresee the empties sitting in one museum.
- **BiRefNet sees the same photo as SAM**, so a slab that stands out from the backdrop is kept by
  both. Section 4 of the pre-registration counts that as specimen, as stored.
- **19 genus cells**, 16 without the rock close-ups.

## What next

- **Screen the rock close-ups** out of the pool for any later mask-based work: BiRefNet empty, or
  SAM and BiRefNet disagreeing, flags them. That would be a pool change for a new experiment,
  not a rerun of this one.
- **A cleaner test of the material reading** would use specimen dimensions from catalogue
  records, which don't depend on any mask.

## `research-integrity-check`

| # | Item | Verdict | Evidence |
|---|---|---|---|
| 1 | Pre-registered | PASS | Rules fixed in 10c section 4 before BiRefNet ran; empty-mask handling logged before the run; the drop-out analysis is labelled as added after the result |
| 2 | Controlled | PASS, narrowed | Same pool, same probe, only the segmenter changes. Shared photo stated as a limit |
| 3 | Leak-free | PASS | Experiment 07's group folds inside each genus cell, unchanged |
| 4 | Uncertainty | PASS | Bootstrap over genus cells, 10,000 resamples; the inconclusive verdict is reported as such; the post hoc 1.00 is not used to claim support |
| 5 | Physics-grounded | N-A | No synthetic GPR data |
| 6 | Scoped | PASS | Single-view museum photos, one number per photo |
| 7 | Reproducible | PASS | BiRefNet pinned at `e2bf8e4` with weight and code hashes, `elong.csv` hashed, 93 tests pass |
| 8 | Logged | PASS | Pre-registration section 9, this note, logs `exp10c_*.log` |
| 9 | Honest about negatives | PASS | E2 inconclusive stays the verdict; the mask problem K0b missed is reported, with its effect on 10 and 10b checked |
| 10 | Voice | PASS | No em dashes or "--" |

All items pass. It belongs with experiments 10 and 10b in the museum-photo part of the paper, as
support for the outline caveat; `exp10c_elongation.png` is a supplementary figure.
