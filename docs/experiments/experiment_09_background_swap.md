# Experiment 09, Background Swap: Does the Museum Probe Follow the Fossil or the Setup? (pre-registered)

**Date**: 2026-12-04
**Status**: Pre-registration. Written before any experiment 07 photo has been segmented and before
any composite exists.
**Rule I hold myself to**: thresholds and analysis below are fixed now. Any change made after
seeing results is logged in section 9 with a date and reason, and reported with the results.

What I already know: experiments 04 to 08 (notes 16 to 22). Inside one genus the museum is read at
balanced accuracy 0.93 (DINOv2) and 0.98 (SigLIP 2). Experiments 08 and 08b tried to name the
setup with AI labels and stopped at the annotator gate both times. In experiment 04 the SAM masks
failed their gate twice; Claude Sonnet, the only judge that passed the control check there, rated
38 of 50 pilot masks good (0.76).

---

## 0. Purpose

Labels didn't work, so this test asks the probe directly. Inside a genus, cut the fossil out of a
photo from museum A and put it on the background of a photo from museum B (the B fossil removed,
B's backdrop, scale bar, label and framing kept). If the probe now says B, the setup carries the
museum. If it still says A, the fossil does. Two controls put each fossil on a background from its
own museum, so whatever the cutting and pasting does to the photo is in both arms.

---

## 1. Design

**Quadruple.** Inside one genus cell, two museums A and B, four photos from four different
specimen groups: a and a' from A, b and b' from B. Three composites:

- **S** (swap): fossil of a on the background of b.
- **CA** (control A): fossil of a on the background of a'.
- **CB** (control B): fossil of b' on the background of b.

S shares its fossil with CA and its background with CB. Every composite goes through the same
steps: the background photo's own fossil is removed and inpainted, the pasted fossil is scaled to
the size of the fossil it replaces and centred where that fossil was.

**Shares.** With P(M | X) the share of composites of kind X that the probe assigns to museum M,
averaged over quadruples:

- **Background share** = (P(B | S) - P(B | CA)) / (P(B | CB) - P(B | CA)). 1 if the swap reads
  like B's own photos, 0 if it reads like A's.
- **Fossil share** = (P(A | S) - P(A | CB)) / (P(A | CA) - P(A | CB)). 1 if the swap reads like
  A's own photos, 0 if it reads like B's.

If the museum signal adds up from fossil and background, the two shares sum to about 1. Both are
ratios of means over all quadruples, not means of ratios.

**Probe.** For each genus cell (experiment 07 eligibility), 5-fold StratifiedGroupKFold over
specimen groups, fold seed 0, logistic regression (C = 1, balanced) on the **original** photo
embeddings of the training folds, predicting the museum among the cell's museums. Composites are
built only from photos in the held-out fold and scored by that fold's probe, so no photo in a
composite was seen in training.

**Sampling.** Per genus cell, fold and ordered museum pair (A, B): 4 quadruples drawn at random
(seed 9) from held-out photos with usable masks (section 3), four different specimen groups. If a
fold has too few photos for a pair, that fold gives fewer.

---

## 2. Hypotheses and pre-registered decision rules

CI: 95% percentile bootstrap over **genera** (whole genus cells resampled with replacement, since
quadruples inside a genus share photos and probes), 10,000 resamples, seed 2026.

| ID | Claim | Supported if | Refuted if |
|----|-------|--------------|------------|
| **K0** | Gate: the masks are good enough | Sonnet rates >= **70%** of 50 sampled masks good, and catches >= 8 of 10 inverted-mask controls | either missed: W1 to W3 not decided |
| **K1** | Gate: composites keep the museum | mean of P(A \| CA) and P(B \| CB) >= **0.70** on both backbones | below: W1 to W3 not decided (the pipeline itself destroys the signal) |
| **W1** | The background carries the museum | background share >= **0.50**, CI lower bound > 0.20 | < 0.20 or CI includes 0 |
| **W2** | The fossil carries the museum | fossil share >= **0.50**, CI lower bound > 0.20 | < 0.20 or CI includes 0 |
| **W3** | Not one model's quirk | W1 and W2 get the same verdicts on both backbones | they differ |

Between the bars is inconclusive, reported with the numbers. W1 and W2 can both be supported (both
carry it) or both refuted (the signal is in how the two go together, or the pipeline breaks it).

**Direction of the mask bias.** A mask that leaks some of photo a's own background around the
fossil drags S toward A. That lowers the background share and raises the fossil share. So a
supported W1 is conservative, and a supported W2 is an upper bound on what the fossil carries. I'll
say so with the result.

**Why these bars.** 0.50 is "at least half the way"; 0.20 is "a minor part". K1's 0.70 asks that
an untouched pairing (fossil and background from the same museum) is still read correctly most of
the time; the originals sit at 0.93 and 0.98. K0's 70% is lower than experiment 04's 80%, and I
know Sonnet rated pilot masks at 0.76. The reason is the bias above: in experiment 04 a leaky mask
was the confound itself (the cutout view would still show setup), here it only pushes against W1.
I'm writing this down so it doesn't look like a bar set to clear a known number.

---

## 3. Masks

- Segmentation: `src/vision/segment_specimens.py` as frozen in experiment 04 (Grounding DINO box
  prompt, SAM 2.1 hiera-large, same fallbacks and `mask_ok`), run on the experiment 07 analysis
  photos only, output in `<data>/_seg/`.
- A photo is usable if `mask_ok` is True and its mask covers between 2% and 60% of the frame (over
  60% there is little background to swap).
- **K0**: 50 usable masks at random (seed 19) plus 10 controls (seed 29, other photos) whose mask
  is inverted, shuffled, shown blind as photo and green overlay side by side, exactly the round 2
  format and wording of experiment 04 (`mask_judges.py`, one sentence then good, partial or bad).
  Judge: Claude Sonnet, one blind pass. Qwen and Pixtral aren't used: in experiment 04 Qwen failed
  the control check and Pixtral passed it without seeing the masks.

## 4. Composites and embeddings

- Work at the longest side 1024 px.
- Remove the background photo's fossil: its mask dilated by 2% of the longest side, OpenCV Telea
  inpainting, radius 5.
- Paste: the donor fossil (mask bounding box, mask edge blurred with sigma 1.5 px for a soft edge)
  scaled so its bounding-box area equals the removed fossil's, aspect kept, centred on the removed
  mask's centroid, clipped to the frame.
- Embed every composite with the two frozen backbones (`embed_specimens.embed`, same revisions).

## 5. Exploratory, labelled, not part of W1 to W3

Shares per museum pair and per class; the shares' sum; the same with the inverted reading (fossil
of b on background of a); P(B | S) on photos where the background shows a scale bar per Qwen
(experiment 08 labels, used only descriptively).

## 6. Code checks before the real run

On synthetic data, recorded in section 9 before any real composite is scored:

1. A probe that reads only the background gives background share 1 and fossil share 0; one that
   reads only the fossil gives 0 and 1.
2. Pasting a fossil back onto its own inpainted photo at its own box gives back nearly the same
   photo (mean absolute pixel difference under 5 on 0 to 255, synthetic image).
3. Inpainting removes a disc from a plain backdrop (mean difference from the clean backdrop under 5).
4. The genus bootstrap of a constant gives a CI of exactly that constant.

## 7. Threats to validity

| Objection | Answer |
|---|---|
| "Pasted fossils look pasted" | CA and CB are pasted the same way, so the shares compare like with like; K1 checks the pasting doesn't erase the museum |
| "Masks leak background" | Gate K0, and the bias only works against W1 (section 2) |
| "The fossil's size is part of the setup" | It is scaled to the replaced fossil, so framing goes with the background; the fossil's own look goes with the fossil |
| "Inpainting leaves a ghost of B's fossil" | Same inpainting in CB, so a ghost can't make S look more like B than CB does |
| "One fold seed" | Each composite is scored by a probe that never saw its photos; uncertainty comes from the genus bootstrap |

## 8. Milestones

1. [x] Code checks pass.
2. [x] Segmentation run; K0 decided (failed).
3. [ ] Composites built and embedded; K1 decided (not reached: K0 failed).
4. [x] W1 to W3 not decided (K0 failed), results note 23, `research-integrity-check`.

## 9. Freeze record and amendment log

| Date | What | Why |
|---|---|---|
| 2026-12-04 | Pre-registration written | Before any segmentation or composite |
| 2026-12-04 | **Code checks done** (section 6), `tests/test_background_swap.py`, synthetic data: (1) a background-only probe gives background share 1 and fossil share 0, a fossil-only probe 0 and 1, control accuracy 1 in both; (2) a disc pasted back on its own inpainted photo differs from the original by under 5 on average; (3) inpainting removes a disc from a plain 230 backdrop to under 5 mean difference; (4) the genus bootstrap of constant indicators gives a CI equal to the point value (to 1e-12, floating point, where section 6 says "exactly"). Two more checks added beyond section 6: quadruples come from the held-out fold with four different specimen groups and both museum orders, and the K0 rule passes 36 of 50 good with 10 of 10 controls and fails at 7 of 10 controls. 75 tests pass. `src/vision/background_swap.py`. Segmentation of the 3757 analysis photos started before the checks finished; it only writes masks and doesn't touch the analysis | Before any composite exists |
| 2026-12-04 | **Segmentation done** (`results/logs/exp09_segment.log`), 3757 photos: prompts box 3470, box_low 190, contrast 82, click 15; `mask_ok` 3725. Usable (mask_ok and 2% to 60% of the frame): 3108 (YPM 1265 of 1765, FMNH 972 of 1019, USNM 428 of 454, NHMUK 240 of 279, MNHNL 127 of 160, LACM 76 of 80). `segmentation.csv` SHA-256 `084638254449e433dc6250390bf53fbb514347b1b62458e21854baff3cc5b5d4`. Fix: `usable` read a column called `area_frac`; the file calls it `mask_fraction`. Same quantity, name only. K0 images built (50 + 10 inverted, `_swap/maskcheck/`), Sonnet judging blind | Before any composite |
| 2026-12-04 | **K0 result: FAILED, W1 to W3 not decided.** Sonnet rated 34 of 50 masks good (0.68, bar 0.70), 15 partial, 1 bad, and caught 10 of 10 inverted controls, so the judge is valid and the masks miss the bar. `annot_sonnet.csv` SHA-256 `6be95e8dc3a504acb8ad7198faa0094b4d6800884fae876c2a21aca5a60f3658`, copy and `k0.json` in `results/experiment_09/`, `results/logs/exp09_k0.log`. Composites were being built in the background while the judge ran (building doesn't use the gate); none was embedded or scored and none will be under this pre-registration | Pre-registered stop |
| 2026-12-04 | **Why, from the judge's notes** (exploratory): 12 of the 15 partials are photos with more than one specimen or view where SAM took one (for example "covers only one of six shells"); 2 take in a mount or box; 1 is ragged. This is worse than a near miss: in those photos the background photo keeps its other specimens after the swap, so the "background" still shows B's fossils. That bias pushes toward W1, the opposite of the leak section 2 describes, and the pre-registration didn't see it. The gate did its job | Says what a rerun has to change |
| 2026-12-04 | Composite build stopped part way (after K0 failed), no `quads.csv` written, nothing embedded | Nothing under this pre-registration may be scored; a rerun draws its own quadruples |
