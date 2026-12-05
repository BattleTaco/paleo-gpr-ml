# Experiment 09b, Background Swap on Single-View Photos (pre-registered)

**Date**: 2026-12-05
**Status**: Pre-registration. Written after experiment 09 stopped at its mask gate, before any
09b sample is drawn and before any composite of 09b exists.
**Rule I hold myself to**: thresholds and analysis below are fixed now. Any change made after
seeing results is logged in section 9 with a date and reason, and reported with the results.

## 0. What I already know

Experiment 09 (note 23) asked whether the museum probe follows the fossil or the setup by pasting
one museum's fossil onto another museum's background inside a genus. It stopped at K0: Sonnet
rated 34 of 50 masks good (0.68, bar 0.70) and caught 10 of 10 inverted controls. 12 of the 15
partial masks were photos with several specimens or views, where SAM took only one. In a swap
that leaves museum B's other fossils in "B's background", which biases the test toward the
background. Nothing was composited, embedded or scored under 09.

Looked at after 09 failed, and stated here because it shapes this design: of the 50 K0 masks of
09, the 36 on photos that experiment 08b labels views = one were rated good 33 times (0.92); the
13 on views = several or unknown were rated good once. So I expect a single-view pool to pass a
0.70 gate easily, which would make that gate say little. Section 2 raises the bar to 0.80 (the
experiment 04 bar) and section 3 keeps every photo that 09's judge saw out of the new sample.

No museum prediction on any composite has been seen. The probe, the composite rules and W1 to W3
are those of experiment 09, unchanged.

---

## 1. What changes from experiment 09

Only the photo pool and the mask gate. Everything in 09 sections 1, 2 (W1 to W3, K1), 4, 5 and 7
holds as written, with 09's code (`src/vision/background_swap.py`) and constants.

**Pool.** A photo is in the 09b pool if it is usable under 09 section 3 (`mask_ok`, mask 2% to
60% of the frame) **and** its experiment 08b consensus label is views = one
(`_setup/attributes_08b.csv`, frozen, SHA-256 `408623ef...04d163`). Views is the one attribute
that passed the 08b annotator gate (kappa 0.66, consensus matches the reference on 96%). Photos
labelled several or unknown are out. Quadruples are drawn only from this pool (09 section 1
sampling, quadruple seed 9).

**Outputs** go to `<data>/_swap_09b/` and `results/experiment_09b/`; nothing of 09 is reused
except the masks themselves (`_seg/`, frozen by SHA in 09 section 9).

## 2. Decision rules

| ID | Claim | Supported if | Refuted if |
|----|-------|--------------|------------|
| **K0b** | Gate: the masks are good enough | Sonnet rates >= **80%** of 50 sampled masks good, and catches >= 8 of 10 inverted-mask controls | either missed: W1 to W3 not decided, and I stop the swap route |
| **K1** | as 09: mean of P(A \| CA) and P(B \| CB) >= 0.70 on both backbones | | below: W1 to W3 not decided |
| **W1, W2, W3** | as 09 section 2, same bars (0.50, CI lower bound 0.20), same genus bootstrap (10,000, seed 2026) | | |

**Why 0.80.** 09 set 0.70 and argued that a leaky mask only works against W1. That argument
still holds, but section 0 says I already expect about 0.9 on this pool, so 0.70 would be a gate
I know I pass. 0.80 is the bar experiment 04 used and sits below the expected value by a margin
a 50-mask sample can miss by chance (binomial sd about 0.04 at 0.9). If it fails, the reason is
the masks, not the bar.

**One rerun only.** If K0b or K1 fails, there is no 09c on this route. The next step would be a
different test, written up as such.

## 3. Mask gate K0b

- 50 masks from the 09b pool at random (seed 119) plus 10 controls (seed 129, other 09b-pool
  photos) whose mask is inverted, shuffled (seed 248), shown blind in 09's format and wording.
- Every photo that was in 09's K0 sample (60 photos, `_swap/maskcheck/key.csv`) is excluded from
  both draws.
- Judge: Claude Sonnet, one blind pass, the same instructions as 09. The judge isn't told about
  the pool or the bar.

## 4. Exploratory, labelled, not part of any decision

Everything in 09 section 5; the shares per museum pair; and one picture per museum pair of an S,
CA and CB composite, to show what the probe saw.

## 5. Code checks before the real run

09's six checks still pass (`tests/test_background_swap.py`), plus: the 09b pool contains only
usable views = one photos, and the K0b draw contains no photo of 09's K0 sample.

## 6. Threats to validity

| Objection | Answer |
|---|---|
| "The views filter is an AI label" | It passed its gate in 08b; any multi-specimen photo that slips through shows up in K0b, which is judged on what the image shows |
| "Single-view photos are a different population" | They are 2034 of 3108 usable photos and every museum keeps at least 72. The claim is scoped to single-view photos and I'll say so |
| "You looked at 09's K0 by views" | Stated in section 0, and the bar was raised because of it |
| "Second try at the same question" | Logged as a rerun with the failure stated; one rerun only (section 2) |

## 6b. Composite hand-check (added 2026-12-05, after the W1 to W3 result, before the sample)

Added after the result, so it can't change W1 to W3. It decides only whether 09b goes into the
paper. The one composite set I have looked at is the example quadruple in note 24 (the first in
file order); it is left out of the draw.

**Worry.** In S, the pasted fossil comes from another museum's photo, so its lighting and colour
may not match the background. If S looks edited and the controls don't, the shares don't compare
like with like.

**Sample.** 30 quadruples at random from `quads.csv` (seed 309, the example quadruple excluded).
From each: its S, plus one control picked at random (CA or CB, seed 319). Add 20 untouched
photos from the 09b pool that weren't in any K0 sample and aren't in a drawn quadruple (seed 329).
That makes 80 images. All are resized to the composites' longest side (1024) and saved as JPEG
quality 92, so file handling doesn't give any of them away. They are shuffled (seed 339) and
named h000 to h079.

**Question, per image.** "Has this photo been digitally edited, for example an object cut out
and pasted in, or a region painted over? Write one short sentence on what you notice, then rate:
natural (no sign of editing), subtle (something looks slightly off, but you'd miss it at a
glance), or obvious (clearly edited)."

**Judges.**
- **Sonnet**, one blind pass. It decides the rules below.
- **Me**, blind, on a local rating page. I'm reported next to Sonnet as a second rater. If we
  disagree on a rule's verdict, I report both and the stricter one holds.

| ID | Rule | Passes if |
|----|------|-----------|
| **H0** | The judge is valid | <= 2 of the 20 untouched photos rated obvious |
| **H1** | S composites are plausible | <= 30% of the 30 S rated obvious |
| **H2** | S isn't more visibly edited than the controls | obvious share of S minus obvious share of controls <= 0.15 |

If H0 fails, the check is undecided. If H1 or H2 fails, 09b stays out of the paper and the
reason goes in note 24.

## 7. Milestones

1. [x] Code checks pass.
2. [x] K0b decided (passes, 0.96).
3. [x] Composites built and embedded; K1 decided (passes on both backbones).
4. [x] W1 to W3 decided, results note 24, `research-integrity-check`.

## 8. Freeze record and amendment log

| Date | What | Why |
|---|---|---|
| 2026-12-05 | Pre-registration written | After 09 failed K0, before any 09b sample or composite |
| 2026-12-05 | **Code checks done** (section 5). `background_swap.py` gets an `--exp 09b` switch that changes only the pool (usable and views = one), the K0 seeds (119, 129, shuffle 248), the K0 bar (0.80) and the output folder; 09 stays the default. 09's six checks pass, plus two: the 09b pool keeps only usable views = one photos and drops 09's K0 photos, and the K0 rule fails at 0.78 and passes at 0.80. 77 tests pass. With the switch off, the refactored code redraws 09's K0 sample exactly (key compared row by row) | Before any 09b sample |
| 2026-12-05 | **K0b sample drawn** (`results/logs/exp09b_maskgate.log`): pool 2034 photos, 42 of them were in 09's K0 sample and are left out, 1992 drawable; 50 + 10 inverted, none shared with 09. `key.csv` SHA-256 `db65ace524c542841ad346ea9eeb9bc61d15aeec107fdf751302ac68b55e0eab`. Sonnet judging blind with 09's prompt word for word, only the folder changed. Composite building started in parallel (it doesn't use the gate); nothing is embedded before K0b is decided | Before any composite is scored |
| 2026-12-05 | **K0b result: PASSES.** Sonnet rated 48 of 50 masks good (0.96, bar 0.80), 1 partial (a faint fossil in rock, only part of the slab taken), 1 bad (background and ruler taken, slab missed), and caught 10 of 10 inverted controls. `annot_sonnet.csv` SHA-256 `667ce790a78a464d4d9b28f512870d6bf7cfb1b33f51d82695fef3cc207bc1ab`, copies and `k0.json` in `results/experiment_09b/`, `results/logs/exp09b_k0.log`. None of the 50 is a multi-specimen photo, which is what 09 failed on | Gate decided before any composite is embedded |
| 2026-12-05 | **Composites built and embedded**, before any probe scored them (`results/logs/exp09b_compose.log`, `exp09b_embed.log`): 1424 quadruples, 4272 composites. `quads.csv` SHA-256 `706093fdc9ef2bbf59fed013dfa47702cb10c91bbb203366e1dd67d5504fdbc5` | Frozen before analysis |
| 2026-12-05 | **Result** (`results/logs/exp09b_analyse.log`, `results/experiment_09b/`), 1424 quadruples over 42 genera. **K1 passes**: control accuracy 0.884 (DINOv2), 0.978 (SigLIP 2). **W1 supported on both**: background share 0.608 [0.512, 0.708] (DINOv2), 0.859 [0.811, 0.906] (SigLIP 2). **W2 not supported**: fossil share 0.379 [0.277, 0.480], inconclusive (DINOv2); 0.135 [0.089, 0.183], refuted (SigLIP 2). **W3 refuted** as written: W1 gets the same verdict on both backbones, W2 doesn't. Embeddings SHA-256 `emb_dinov2.npz` `6adb1e08...a7c8014f`, `emb_siglip2.npz` `d9879cee...b5aa06` | Pre-registered decision |
| 2026-12-05 | **Exploratory** (`results/logs/exp09b_explore.log`): the two shares sum to 0.99 on both backbones, and the swap is almost never read as a third museum (2% and 1%), so the signal splits cleanly into fossil and background. One museum pair, FMNH and YPM, is 512 of the 1424 quadruples and has the highest background share (0.88 DINOv2, 0.98 SigLIP 2). Without it, DINOv2 gives background 0.445 [0.343, 0.550] and fossil 0.540 [0.426, 0.650]; SigLIP 2 gives 0.786 [0.727, 0.842] and 0.206 [0.151, 0.267]. So DINOv2's W1 leans on that pair; SigLIP 2's doesn't. The first quadruple in file order (figure `exp09b_example_quadruple.png`) shows a YPM background with the catalog number printed in a black band under the fossil | Says how far the W1 result reaches |
| 2026-12-05 | **Hand-check added** (section 6b), after the W1 to W3 result, before its sample was drawn. It doesn't touch W1 to W3. It decides only whether 09b goes into the paper. Code `src/vision/swap_handcheck.py`, checks in `tests/test_swap_handcheck.py` (the example quadruple and every photo in a quadruple or a K0 sample is kept out of the draw; H0, H1 and H2 at their edges), 79 tests pass | A reviewer's first question about pasted fossils |
| 2026-12-05 | **Hand-check sample built** (`results/logs/exp09b_handcheck.log`): 30 S, 14 CA, 16 CB, 20 untouched, shuffled as h000 to h079. `key.csv` SHA-256 `5d62d06272c35b60bf960c91cc592100834c6a11cf2554484b002358d749420b`. Sonnet judging blind. My rating page serves only the blind images (not the key) | Before any rating |
| 2026-12-05 | **Hand-check result (Sonnet): H0 passes, H1 and H2 FAIL, so 09b stays out of the paper.** Untouched photos: 20 natural, 0 obvious. S: 23 of 30 obvious (0.77, bar 0.30). Controls: 15 of 30 obvious (0.50), so S is 0.27 more often obvious than the controls (bar 0.15). `annot_sonnet.csv` SHA-256 `b1b72fc4411061fad413228a6504fd89cb83f7f30c84186e1cef909f175c4683`, copy and `handcheck_sonnet.json` in `results/experiment_09b/`. My own ratings can't change this, since the stricter verdict holds | Pre-registered decision |
| 2026-12-05 | **Why, from Sonnet's notes** (exploratory): in both arms, the most common sign is the Telea inpainting, which leaves radial smears and halos where the removed fossil was. The things only S shows are a donor fossil at a different resolution, blurry or pixelated next to a sharp ruler and caption (h033, h043, h057), and a rock pasted onto a different rock or mount (h010, h056, h058, h071). Both come from mixing two museums' photos, which is what S does. So S isn't like-for-like with the controls, and W1 to W3 can't be read as clean. The W1 to W3 verdicts stand as logged, but they don't go into the paper | Says what a better pipeline would have to fix |
