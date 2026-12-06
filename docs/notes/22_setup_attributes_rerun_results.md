# Experiment 08b results: a second VLM doesn't rescue the setup labels

**Date**: 2026-12-04
**Pre-registration**: `docs/experiments/experiment_08b_setup_attributes_rerun.md` (written after
experiment 08 failed its gate, with what I already knew stated in section 0)
**Code**: `src/vision/setup_attributes.py` (`pixtral`, `gate --b pixtral`), output in
`results/experiment_08b/`, logs `results/logs/exp08b_pixtral.log`, `exp08b_gate.log`,
`exp08b_gate_explore.log`

## Question

Experiment 08 failed its annotator gate, and the zero-shot ensemble looked like the reason. Here
I swapped only that annotator for Pixtral-12B, a VLM from a different family than Qwen, and kept
everything else frozen: definitions, Qwen's labels, the Sonnet reference, the bars.

## Result

| Attribute | kappa(Qwen, Pixtral) | Consensus vs reference | Verdict |
|---|---|---|---|
| background | 0.42 | 0.75 | drop |
| scale | 0.38 | 0.99 | drop |
| colour_chart | 0.599 | 0.96 | drop (by 0.001) |
| label | 0.34 | 0.98 | drop |
| fill | 0.60 (0.597) | 0.56 | drop |
| views | 0.66 | 0.96 | pass |

**Only views passes. S1 to S5 are not decided.** Colour chart misses the kappa bar by 0.001. I
keep it dropped, but the outcome doesn't depend on it: two attributes are still under the three
the gate needs. As the pre-registration fixed, I'm not trying a third annotator.

Pixtral agrees with Qwen much better than the ensemble did (kappa up on five of six attributes),
so the 08 diagnosis was right as far as it went. It wasn't enough.

## Why (exploratory)

Each VLM alone against the reference, agreement:

| Attribute | Qwen | Pixtral |
|---|---|---|
| background | 0.70 | 0.63 |
| scale | 0.995 | 0.83 |
| colour_chart | 0.96 | 0.91 |
| label | 0.67 | 0.90 |
| fill | 0.56 | 0.53 |
| views | 0.96 | 0.82 |

1. **The two VLMs fail in different places.** Qwen reads scale bars almost perfectly and
   overcalls labels; Pixtral reads labels well and misses scale bars. Agreement between them is
   capped by whichever is worse on each attribute, so a two-annotator kappa gate is hard to pass
   even when each annotator is good at something.
2. **Fill is a definition problem, not an annotator problem.** Both VLMs call most fossils
   "small" and the reference calls most "large". "About a quarter of the frame" is read
   differently by different models. Nobody agrees on it, and I'd drop it from any rerun.
3. **Background stays hard** for the same reasons as in 08 (mid-grey, black sand and cloth).

## What this means for the shortcut question

Nothing new about museums: the probe never ran. What it shows is a measurement limit. Off-the-
shelf AI annotators can't label these six setup attributes reliably enough to carry a
pre-registered test, even with two VLMs and a three-pass reference. Two experiments in a row
stopped at the gate, which is the gate doing its job.

## Limits

- The reference is Claude, not a person. On fill in particular I can't tell from these numbers
  whether the reference or the VLMs are closer to how I'd call it.
- Colour chart sits on the bar. Another prompt wording might tip it over, but trying wordings
  until it passes is exactly what section 2 rules out.

## What next

The pre-registration says the next step after a second failure is hand labels or a different
test. The cheapest honest version: I hand-label the 200 reference photos for scale, colour chart,
label and views (the four attributes where at least one VLM matches the reference well), which
says whether the reference is right and which VLM to trust per attribute. A test built on that
would be a new pre-registration (experiment 09). The other route skips attributes altogether:
show what the probe uses within a genus directly, for example by swapping backgrounds between
museums' photos and seeing whether the predicted museum follows the background.

`research-integrity-check`: pre-registered before Pixtral ran, with prior knowledge stated; the
labels of 08 untouched (hash checked); the 0.001 miss kept as a miss and shown not to change the
outcome; the "one rerun only" rule kept; the per-annotator table labelled exploratory. No paper
result.
