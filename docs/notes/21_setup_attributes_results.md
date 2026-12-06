# Experiment 08 results: the setup labels didn't pass the gate

**Date**: 2026-12-04
**Pre-registration**: `docs/experiments/experiment_08_setup_attributes.md` (freeze record, reference
amendment, gate result and the exploratory per-annotator check are in its section 9 log)
**Code**: `src/vision/setup_attributes.py`, `src/vision/setup_probe.py` (not run on real data),
output in `results/experiment_08/`, logs `results/logs/exp08_annotate.log`, `exp08_gate.log`,
`exp08_gate_explore.log`

## Question

Experiment 07 showed the museum is just as readable inside one genus. That points at photo setup
or content below genus. Here I tried to name the setup: six attributes (background, scale bar,
colour chart, label in frame, how much of the frame the fossil fills, one view or several),
labelled blind on all 3757 analysis photos, then asked how much of the museum signal they carry.

## What I did

Two AI annotators on anonymised copies: Qwen3-VL-8B (A) and a zero-shot PE + SigLIP v1 ensemble
(B). Consensus where they agree, "unknown" where they don't. A gate (G0) before any probe: per
attribute, kappa(A, B) of at least 0.60 and consensus matching a blind reference on at least 85%
of a 200-photo sample. Fewer than 3 passing attributes stops the experiment.

The reference was Claude Sonnet, blind, two independent passes over the 200 with a third pass
on the 55 photos where they differed, majority wins. I set that up before any label existed and
logged it. The reference is consistent with itself: pass 1 and 2 kappa 0.71 (background) to
1.00 (scale).

## Result

| Attribute | kappa(A, B) | Consensus vs reference | Verdict |
|---|---|---|---|
| background | 0.20 | 0.88 (n 97) | drop |
| scale | 0.40 | 1.00 (n 171) | drop |
| colour_chart | 0.01 | 1.00 (n 34) | drop |
| label | 0.25 | 0.71 (n 131) | drop |
| fill | 0.19 | 0.60 (n 130) | drop |
| views | 0.45 | 1.00 (n 139) | drop |

**No attribute passes. S1 to S5 are not decided and the experiment is a measurement failure**, as
the pre-registration says it should be reported. The probe never ran.

## Why it failed (exploratory)

Each annotator alone against the reference, agreement and kappa:

| Attribute | Qwen | Ensemble B |
|---|---|---|
| background | 0.70 / 0.43 | 0.57 / 0.31 |
| scale | 0.995 / 0.96 | 0.86 / 0.23 |
| colour_chart | 0.96 / 0.76 | 0.21 / 0.02 |
| label | 0.67 / 0.39 | 0.61 / 0.24 |
| fill | 0.56 / 0.26 | 0.57 / 0.27 |
| views | 0.96 / 0.92 | 0.74 / 0.50 |

1. **The zero-shot ensemble is the weak link.** It is worse than Qwen on five of six attributes
   and close to useless on colour chart (it says yes on most photos). Text prompts for "a fossil
   next to a ruler" don't pick out a small scale bar in a large frame. In experiment 04 the same
   kind of annotator worked for coarse photo type; it doesn't work for small objects in the frame.
2. **Qwen and the reference agree well on scale, colour chart and views**, three attributes, which
   is exactly the gate's minimum. On label and fill Qwen disagrees with the reference too: it
   overcalls labels and calls most fossils small when the reference calls them large. So even a
   better second annotator would likely leave label and fill out.
3. **Background is hard for everyone.** The reference's own two passes split on 33 of 200, mostly
   mid-grey (light or dark) and black sand or cloth (dark or natural). The definition is loose at
   those edges.

These are post hoc and decide nothing. They do say what a rerun would need.

## Limits

- The reference is an AI, not me. Its self-agreement is high, but a pass-to-pass kappa isn't
  accuracy. A hand check of a few dozen photos would say whether it, or Qwen, is off on label
  and fill.
- The background split shows the definitions had soft edges I didn't see when I wrote them.

## What next

A rerun has to be its own pre-registration (experiment 08b), written now with the per-annotator
numbers above known, and saying so. The obvious change is a stronger second annotator in place of
the zero-shot ensemble: another VLM from a different family, or Claude on all 3757 photos. Tighter
wording for background (mid-grey and dark textures) and fill would help. With what I've seen,
scale, colour chart and views are the realistic set, so S1 to S5 would rest on three attributes.

`research-integrity-check`: pre-registered with the gate fixed before any label; the reference
amendment logged before any reference label existed; labels hashed; the failure reported as the
pre-registration says, with the probe not run; the per-annotator check labelled exploratory and
used for nothing. No result to feed a paper figure.
