# Experiment 09 results: the mask gate failed, and it caught a design flaw

**Date**: 2026-12-04
**Pre-registration**: `docs/experiments/experiment_09_background_swap.md` (segmentation freeze, K0
result and the judge's notes are in its section 9 log)
**Code**: `src/vision/background_swap.py`, `src/vision/segment_specimens.py` (as frozen in
experiment 04), output in `results/experiment_09/`, logs `results/logs/exp09_segment.log`,
`exp09_k0.log`

## Question

Inside a genus, put one museum's fossil on another museum's background and see whether the museum
probe follows the fossil or the setup. Two controls (each fossil on a background from its own
museum) carry the same cut-and-paste. Before any composite is scored, the masks have to pass a gate.

## Result

SAM 2 segmented all 3757 analysis photos; 3108 have a usable mask. **K0: Sonnet rated 34 of 50
masks good, 0.68 against a bar of 0.70.** It caught all 10 inverted-mask controls, so the judge is
valid and the masks fall short. W1 to W3 are not decided. No composite was embedded or scored.

## Why it matters more than a near miss (exploratory)

12 of the 15 partial masks are photos with several specimens or several views, where SAM took one
of them. For the swap that is a real problem, not just a worse mask. The background photo keeps
its other specimens after the swap, so "B's background" still shows B's fossils, and the probe can
read the museum off them. That bias pushes the result toward "the background carries it", the
opposite direction from the leak I planned for. I didn't see it when I wrote the pre-registration;
the gate did.

## What next

A rerun (experiment 09b) needs single-specimen, single-view photos only. Experiment 08b gives a
way to pick them without new labels: "views" is the one attribute that passed the annotator gate
(kappa 0.66, consensus matches the reference on 96%). 09b would restrict the quadruples to photos
with consensus views = one, take a fresh K0 sample from that pool, and keep everything else of 09.
It has to be its own pre-registration, written now with this result known.

## Limits

- One judge (Sonnet). In experiment 04 it was the only one that passed the control check, and it
  passed again here, but it is still one AI opinion.
- 0.68 against 0.70 is close. The outcome isn't close in what it means: most failures are a single
  kind that biases the test, so passing by two masks would have hidden a flaw.

`research-integrity-check`: pre-registered before segmentation; code checks logged first; the
gate decided as written, no rounding, no rerun of the judge; nothing scored; the flaw reported as
mine. No paper result.
