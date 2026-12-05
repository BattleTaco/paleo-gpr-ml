# Experiment 09b results: the probe follows the background, but the swaps look edited

**Date**: 2026-12-05
**Pre-registration**: `docs/experiments/experiment_09b_background_swap_single_view.md` (written
after 09 failed its mask gate, with what I already knew stated in section 0)
**Code**: `src/vision/background_swap.py --exp 09b`, figures `src/vision/plot_setup_swap.py`,
output in `results/experiment_09b/`, logs `results/logs/exp09b_*.log`
**Figures**: `results/figures/exp09b_swap_shares.png`, `exp09b_example_quadruple.png`,
`exp09_mask_gate.png`, `exp08_annotator_gate.png`, `exp08_annotators_vs_reference.png`

## Question

Same as 09: inside one genus, cut museum A's fossil out and paste it onto museum B's background,
then ask the museum probe which museum it sees. This time only photos that 08b labels as one
fossil in one view, which removes the flaw 09's gate caught.

## Result

The mask gate passed this time: Sonnet rated 48 of 50 masks good (0.96, bar 0.80) and caught all
10 inverted controls. 1424 quadruples over 42 genera.

| | DINOv2 | SigLIP 2 |
|---|---|---|
| K1, control accuracy (bar 0.70) | 0.88, pass | 0.98, pass |
| Background share | **0.61** [0.51, 0.71], supported | **0.86** [0.81, 0.91], supported |
| Fossil share | 0.38 [0.28, 0.48], inconclusive | 0.13 [0.09, 0.18], refuted |

95% CIs, bootstrap over genera.

- **W1 (the background carries the museum) is supported on both backbones.**
- **W2 (the fossil carries it) is not supported on either.**
- **W3 is refuted as written.** It asks for the same verdicts on both backbones. They agree on
  W1 and differ on W2: DINOv2 comes out inconclusive and SigLIP 2 refuted.

In plain terms: put a YPM fossil on an FMNH background and SigLIP 2 calls it FMNH 84% of the
time. DINOv2 does the same somewhat more than half the time.

## What else the numbers show (exploratory)

- **The split is clean.** The two shares sum to 0.99 on both backbones, and a swap is almost
  never read as a third museum (2% and 1%). The museum signal behaves like fossil plus background,
  not like something that only exists when the two go together.
- **One pair carries part of DINOv2's result.** FMNH and YPM make up 512 of the 1424 quadruples
  and have the highest background share (0.88 DINOv2, 0.98 SigLIP 2).
  - Without that pair, DINOv2 splits about evenly: background 0.45 [0.34, 0.55], fossil 0.54
    [0.43, 0.65].
  - SigLIP 2 still follows the background without it (0.79 [0.73, 0.84]).
  - So "the background carries it" holds firmly for SigLIP 2. For DINOv2 it holds mainly for
    FMNH against YPM.
- **What the background holds.** The first quadruple in file order (Heliolites, not picked for
  its outcome) shows a YPM background with the catalog number printed in a black band under the
  fossil. Part of the "setup" is literally the museum's name.

## The hand-check failed (added the same day)

Before 09b goes into the paper, the rules (pre-registration section 6b) asked whether the swapped
composites look plausible. The set was 30 S, 30 controls and 20 untouched photos, shuffled,
rated blind by Sonnet:

| | natural | subtle | obvious |
|---|---|---|---|
| untouched photos | 20 | 0 | 0 |
| controls (CA, CB) | 7 | 8 | 15 |
| S (swaps) | 3 | 4 | 23 |

- **H0 passes.** Sonnet called every untouched photo natural.
- **H1 fails.** 77% of swaps look obviously edited, against a bar of 30%.
- **H2 fails.** Swaps look obviously edited 27 points more often than controls, against a bar
  of 15.

The common sign in both arms is the inpainting: radial smears where the removed fossil was.
What only S shows comes from mixing two museums' photos. The donor fossil is at a different
resolution (blurry next to a sharp ruler), or a rock is pasted onto a different rock or mount.

So S isn't like-for-like with its controls. Some of what moves S toward B's museum could be the
probe reacting to a visibly mismatched image, not to B's setup. The W1 to W3 verdicts stand as
logged, but by the rules I set, 09b stays out of the paper.

## What this means for the shortcut question

It points the same way as everything since experiment 04, but it is not a clean answer. Inside a
genus, the museum signal that a frozen backbone carries sits mostly in the setup around the
fossil, not in the fossil itself. For SigLIP 2 that is true across museum pairs. For DINOv2 it is
true on balance but leans on one pair.

If it holds up, it matters for any model trained on museum photos of fossils: a probe that
reads 0.93 to 0.98 balanced accuracy for the museum would be mostly reading backdrops, scale bars,
labels and framing. The hand-check says this swap can't establish that yet.

## Direction of the remaining biases

- A mask that leaks some of photo a's own background drags the swap toward A, which lowers the
  background share. W1 is therefore conservative.
- The inpainting ghost of B's fossil is the same in S and in CB, so it can't make S look more
  like B than CB does.

## Limits

- **Single-view photos only** (2034 of 3108 usable). Multi-specimen trays may behave
  differently.
- **One fold seed and one quadruple seed.** Uncertainty comes from the genus bootstrap.
- **Pasted fossils are pasted.** K1 shows the pasting keeps the museum readable when fossil and
  background match, so it doesn't erase the signal. Still, a probe trained on originals is being
  scored on edited images.
- **The K0b judge is one AI (Sonnet).** It passed its control check here and in 04 and 09.
- **W3 failed as written.** I report the background result as holding on both backbones, which
  is what W1 says. I don't claim the fossil-share result generalises across backbones.

## What next

- I'm not fixing the compositing and rerunning: 09b was the one rerun this route allowed.
- The better test needs no pasting. Train the museum probe on fossil-only crops (the K0b-quality
  masks, background set to one flat colour in every photo), and compare its accuracy with the
  probe on full photos.
  - If the accuracy falls a long way, the setup carried the signal.
  - Every image goes through the same edit, so this mismatch can't happen.
- It needs its own pre-registration.

`research-integrity-check`:
- Pre-registered with 09's failure and the views-by-rating look stated.
- Bar raised, not lowered, because of that look.
- Fresh K0 sample with no overlap with 09's.
- Composites and embeddings frozen by hash before scoring.
- All three W verdicts reported as the rules give them, W3's failure included.
- The hand-check was added after the result, before its sample was drawn. It failed, and the
  failure is reported as deciding.
- The FMNH and YPM dependence reported as exploratory.

Not a paper result: the hand-check failed.
