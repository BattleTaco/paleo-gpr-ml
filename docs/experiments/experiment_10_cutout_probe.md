# Experiment 10, Cutout Probe: How Much of the Museum Signal Survives Without the Setup? (pre-registered)

**Date**: 2026-12-05
**Status**: Pre-registration. Written before any cutout or background-only image exists for this
experiment and before any probe in it has run.
**Rule I hold myself to**: thresholds and analysis below are fixed now. Any change made after
seeing results is logged in section 9 with a date and reason, and reported with the results.

## 0. What I already know

Experiments 04 to 09b (notes 16 to 24):

- Inside one genus, the museum is read from frozen embeddings at balanced accuracy 0.93 (DINOv2)
  and 0.98 (SigLIP 2) (experiment 07).
- **Experiment 04's cutout test (P3) never ran.** Its masks failed their gate twice.
- **Experiment 05:** blanking the photo's outer band didn't remove the museum.
- **Experiments 08 and 08b** couldn't label the setup reliably.
- **Experiment 09b** pasted fossils onto other museums' backgrounds. The probe followed the
  background (share 0.61 DINOv2, 0.86 SigLIP 2). But a blind hand-check found the swaps more
  visibly edited than their controls (0.77 against 0.50 rated obvious). The cause was mixing two
  photos: the donor fossil had a different resolution or sat on a different rock. So that result
  stays out of the paper.

This experiment is P3 from experiment 04, done the way 09b's failure says it has to be done.

1. **No photo is mixed with another.** Every image is edited only with its own mask.
2. **Every museum's photos get the same edit,** so an edit can't stand out in one museum's
   photos more than in another's.
3. **The probe is trained and tested on the same kind of image.** It is never scored on a kind
   of edited image it hasn't seen.

The masks are the ones that passed K0b in 09b: Sonnet rated 48 of 50 good, on the same pool of
photos used here. No new mask gate is run (section 3).

Nothing in this design has been run. The 09b result is the reason it exists, and its numbers
didn't set any bar here.

---

## 1. Views

Every photo in the pool (section 3) is made into three images. Each goes through the same resize
(longest side 1024) and JPEG save (quality 92), so file handling is the same in all three.

| View | What it is |
|---|---|
| **F**, full | the photo itself |
| **C**, cutout | experiment 04's definition: SAM mask applied, every pixel outside it set to white (255, 255, 255), no crop |
| **B**, background only | the complement: the mask, dilated by 2% of the longest side (as in 09), set to white; everything else kept |

C keeps the fossil (and the slab carrying it when it sits in rock). B keeps backdrop, scale bar,
label, colour chart and framing. Each view is embedded with both frozen backbones (DINOv2-large
`47b73ee`, SigLIP 2 so400m `e8e4872`, `embed_specimens.embed`).

## 2. Probe and measures

**Museum probe**, per view and backbone, exactly experiment 07's:
- per genus cell, logistic regression (C = 1, balanced classes) predicting the museum;
- StratifiedGroupKFold over specimen groups, with 07's fold seeds;
- trained and scored **inside one view**.

For each cell, the normalised museum accuracy is P1n = (balanced accuracy - 1/k) / (1 - 1/k),
where k is the number of museums in the cell. These are averaged over cells, each genus cell
counting once.

**Retained shares**, ratios of the cell means:

- **R_C** = P1n(C) / P1n(F): how much of the museum signal survives with only the fossil left.
- **R_B** = P1n(B) / P1n(F): how much survives with only the setup left.

**Guard, genus probe.** Per class, a logistic regression predicts the genus (same folds and
probe). Its chance-normalised balanced accuracy is averaged over classes:
**Q_C** = genus(C) / genus(F). It checks that a cutout still shows the fossil.

CI: 95% percentile bootstrap over **genera**, 10,000 resamples, seed 2026. For Q_C the bootstrap
resamples photos' specimen groups within class, as in experiment 07.

## 3. Pool and masks

- Pool: experiment 09b's: usable SAM masks (`mask_ok`, 2% to 60% of the frame) with 08b
  consensus views = one; 2034 photos. Then 07's eligibility (`genus_probe.eligible`) is applied
  to this pool, which drops cells that no longer have enough photos per museum.
- Masks: `_seg/` as frozen in 09 (SHA-256 of `segmentation.csv` in 09 section 9).
- No new mask gate. K0b sampled this same pool and passed at 0.96. The direction of the
  remaining mask error is in section 7.

## 4. Hypotheses and decision rules

| ID | Claim | Supported if | Refuted if |
|----|-------|--------------|------------|
| **D0** | Guard: cutouts still show the fossil | Q_C >= **0.80** on both backbones | below on either: M1 to M3 not decided (the cutout destroys too much) |
| **M1** | The setup carries most of the museum signal | R_C <= **0.50**, CI upper bound < 0.80 | R_C >= 0.80 |
| **M2** | The setup alone carries it | R_B >= **0.80**, CI lower bound > 0.50 | R_B < 0.50 |
| **M3** | Not one model's quirk | M1 and M2 get the same verdicts on both backbones | they differ |

Results between the bars are inconclusive and reported with their numbers. M1 refuted and M2
supported can both hold: then the museum is in the fossil and in the setup, each on its own.

**Why these bars.** M1's 0.50 means the museum signal is at least halved. M2's 0.80 means the
setup alone keeps most of it, and 0.50 means it loses half. D0's 0.80 says a cutout keeps most
of what makes a genus recognisable; experiment 04's A_out guard asked the same.

**One run.** If D0 fails, there's no retry with other masks or fills on this question. I'd
report it as not testable with these masks.

## 5. Exploratory, labelled, not part of M1 to M3

- **Cropped cutout:** C cropped to the mask's bounding box plus 5%, padded to square with white.
  This removes the fossil's size and position in the frame, which are part of framing.
- **Colour-normalised cutout:** C with per-image grey-world white balance, to see how much of
  what survives is camera colour.
- **Per museum and per museum pair,** and every measure without the FMNH and YPM pair, which
  dominated 09b.
- **Plain balanced accuracies** next to the normalised ones.

## 6. Code checks before the real run

On synthetic data, recorded in section 9 before any real view is embedded:

1. A cutout keeps every masked pixel unchanged and sets every other pixel to white. Background
   only does the opposite with the dilated mask.
2. F, C and B of one photo have the same size and go through the same save.
3. A synthetic museum signal placed only in the backdrop gives R_C near 0 and R_B near 1. Placed
   only in the object, it gives R_C near 1 and R_B near 0.
4. The genus bootstrap of a constant gives a CI equal to that constant (to 1e-12).

## 7. Threats to validity

| Objection | Answer |
|---|---|
| "The edit itself is visible" | It is, in every museum's photos alike, and the probe is trained on edited images of the same kind. Unlike 09b, no photo is mixed with another |
| "Masks leak backdrop around the fossil" | A leaked ring keeps some setup in C, which raises R_C. So a supported M1 is conservative |
| "White fill looks like NHMUK's backdrop" | Every museum's cutouts get the same white, so the fill can't tell museums apart. Grey would match USNM; no flat colour is neutral to every museum |
| "C still has lighting, camera colour and resolution" | True, and experiment 04 already said so. What survives in C is an upper bound on what the fossil itself carries; section 5's colour-normalised view estimates part of it |
| "Museums hold different species inside a genus" | Also in C. That is collection content, and it sits on the fossil side of R_C, which again makes a supported M1 conservative |
| "Single-view photos only" | Stated as the scope; trays aren't covered |

## 8. Milestones

1. [x] Code checks pass.
2. [x] Views built and embedded, hashes frozen.
3. [x] D0 decided (passes).
4. [x] M1 to M3 decided, results note 25, figures, `research-integrity-check`.

## 9. Freeze record and amendment log

| Date | What | Why |
|---|---|---|
| 2026-12-05 | Pre-registration written | After 09b's hand-check failed, before any view of this experiment exists |
| 2026-12-05 | **Code checks done** (section 6), `tests/test_cutout_probe.py`, synthetic data. (1) A cutout keeps the masked pixels and whitens the rest; background only whitens the dilated mask and keeps everything outside it. (2) F, C and B keep the photo's size; all views go through one save function. (3) With the museum signal only in the backdrop, R_C < 0.2 and R_B > 0.8, and the genus guard passes. With it only in the object, R_C > 0.8 and R_B < 0.2. (4) The genus bootstrap of a constant ratio gives that constant (to 1e-12). 82 tests pass. Code `src/vision/cutout_probe.py`, reusing experiment 07's `eligible`, `museum_cells` and `museum_preds` unchanged | Before any view exists |
| 2026-12-05 | **Pool size, seen before any view exists**: after 07's eligibility on the 09b pool, 1115 photos in 19 genus cells (18 with 2 museums, 1 with 3; YPM 508, USNM 287, FMNH 107, NHMUK 87, LACM 72, MNHNL 54). Only 4 classes have 2 or more genera for the D0 guard. 09b's 42 genera came from quadruples, which didn't need 07's 20-groups-per-museum rule; this probe does. Experiment 07's script calls fewer than 20 genera underpowered, but this pre-registration set no minimum, and I'm not adding one now. The rules stay as written; the small number of genera will show in the CIs, and I'll state it with the result | Stated before results so it can't be read as an excuse after |
| 2026-12-05 | **Views built and embedded**, before any probe ran (`results/logs/exp10_build.log`, `exp10_embed.log`): 1115 photos x 5 views (F, C, B, plus the exploratory Ccrop and Cgw), both backbones. SHA-256: `files.csv` `982f4706...0f208675`, `emb_dinov2.npz` `1e095bd3...23d1679c`, `emb_siglip2.npz` `7a7f9d7c...0f34` | Frozen before analysis |
| 2026-12-05 | **Result** (`results/logs/exp10_analyse.log`, `results/experiment_10/`), 1115 photos, 19 genus cells. **D0 passes**: Q_C 0.903 [0.855, 0.951] (DINOv2), 0.874 [0.824, 0.923] (SigLIP 2). P1n full / cutout / background: 0.777 / 0.664 / 0.849 (DINOv2), 0.943 / 0.785 / 0.945 (SigLIP 2). **M1 refuted on both**: R_C 0.855 [0.787, 0.926] and 0.832 [0.782, 0.881]. **M2 supported on both**: R_B 1.093 [1.024, 1.159] and 1.002 [0.983, 1.025]. **M3 supported**: same verdicts on both backbones. As section 4 allows, the museum can be read from the cutout and from the background, each on its own | Pre-registered decision |
| 2026-12-05 | **Exploratory, section 5** (`results/logs/exp10_explore.log`): cropping the cutout or white-balancing it barely changes R_C. Ccrop 0.855 [0.786, 0.926] and 0.784 [0.737, 0.830]; Cgw 0.841 [0.769, 0.913] and 0.802 [0.752, 0.852]. So neither framing kept in C nor camera colour explains what survives in the cutouts | As registered |
| 2026-12-05 | **Exploratory, added after the result** (`results/logs/exp10_explore_silhouette.log`, `exp10_explore_maskshape.log`). Both C and B show the fossil's outline (the cutout's edge, the white hole), which section 7 didn't list. The mask alone, as a black shape on white, keeps R 0.776 [0.697, 0.851] (DINOv2) and 0.718 [0.644, 0.793] (SigLIP 2). Cropped to its box, so no position or size in the frame, it still keeps 0.719 [0.610, 0.829] and 0.650 [0.597, 0.709]. Without the 4 cells that hold both FMNH and YPM, every ratio moves by under 0.05. Mask shape differs by museum (median perimeter^2 / 4 pi area: NHMUK 2.7, LACM 1.9, YPM 1.4, USNM 1.3, FMNH 1.1; LACM fossils fill a median 10% of the frame, the others 28 to 38%). So a large part of what M1's cutouts keep is available from the outline alone. This test can't tell whether the outline differs because museums hold differently prepared material or because SAM cuts each museum's photos differently. M1's verdict stands as written, but "the fossil's own appearance carries the museum" is not shown | Changes how M1 can be read, so it is reported with it |
