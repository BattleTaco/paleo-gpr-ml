# Experiment 10c, Elongation Probe: Does a Box-Free Segmenter See the Same Museum Elongation? (pre-registered)

**Date**: 2026-12-05
**Status**: Pre-registration. Written before BiRefNet has been run on any photo (it has not been
loaded at all) and before any elongation value in this experiment exists.
**Rule I hold myself to**: thresholds and analysis below are fixed now. Any change made after
seeing results is logged in section 9 with a date and reason, and reported with the results.

## 0. What I already know

From experiment 10b (note 26), on 1115 single-view photos in 19 genus cells:

- The SAM silhouette's museum signal survives smoothing (O1 refuted) and sits in gross shape
  (O2 supported).
- Exploratory: a moment ellipse turned horizontal, which after cropping is one number per photo
  (how elongated the shape is), keeps 0.68 (DINOv2) and 0.80 (SigLIP 2) of the silhouette's
  signal.
- GrabCut started from SAM's box and redrew SAM's outline (median IoU 0.97), so it couldn't say
  whether elongation is the specimens' or the mask's.

The open question: does the museum's elongation difference belong to the material, or to where
SAM's mask stops (for example the whole slab in one museum's photos, only the fossil in
another's)? SAM's prompt box came from Grounding DINO, and that box sets the extent.

This experiment measures elongation with a segmenter that gets **no box and no prompt**:
BiRefNet (`ZhengPeng7/BiRefNet`, commit `e2bf8e4`, MIT), a salient-object model that
separates foreground from background on the whole photo.

---

## 1. Masks and elongation

- **S**: the SAM 2.1 mask, as frozen in 09 (`_seg/`).
- **R**: BiRefNet on the full photo (longest side 1024, as `load_pair` gives it), resized to
  1024 x 1024 for the model and back, foreground = probability >= 0.5. BiRefNet also picks up
  labels, rulers and colour charts, so one connected component is kept (8-connectivity): the
  one that overlaps S the most. S only chooses **which** blob; the blob's extent is BiRefNet's.
  If no component overlaps S, R is empty and the photo counts as a failure in R0.
- **Elongation** of a mask: e = log(sqrt(lambda_1 / lambda_2)), where lambda_1 >= lambda_2 are the
  eigenvalues of the covariance of its pixel coordinates. 0 for a disc or square, larger for
  longer shapes. It doesn't depend on position, size or orientation.

## 2. Probe and measures

The probe is fed **one number per photo**, not an embedding, so no backbone is involved.

- **Museum probe**: experiment 07's per genus cell (`cell_p1n` from experiment 10), unchanged,
  fed the single feature e: logistic regression (C = 1, balanced classes), StratifiedGroupKFold
  over specimen groups, 07's fold seeds.
- **P1n_S** and **P1n_R**: mean over genus cells of the normalised museum accuracy from e(S) and
  from e(R).
- **K_R** = P1n_R / P1n_S, ratio of cell means, 95% percentile bootstrap over genus cells, 10,000
  resamples, seed 2026 (`ratio_boot`).
- **P1n_S CI**: same bootstrap of the cell mean of P1n_S.
- **Agreement**: per photo IoU(R, S); median over the pool. Spearman correlation of e(S) and
  e(R) over photos.

## 3. Pool

Experiment 10's pool, unchanged: 1115 photos in 19 genus cells, rows and order of
`_cutout/files.csv`.

## 4. Hypotheses and decision rules

| ID | Claim | Supported if | Refuted if |
|----|-------|--------------|------------|
| **R0** | Guard: BiRefNet finds the fossil | R non-empty in >= **90%** of photos and median IoU(R, S) >= **0.50** | either fails: E2 not decided |
| **E1** | SAM elongation alone names the museum (10b's exploratory finding, model-free) | P1n_S >= **0.10** with CI lower bound > 0 | CI lower bound <= 0 |
| **E2** | A box-free segmenter's elongation names it as well | K_R >= **0.80**, CI lower bound > 0.50 | K_R < 0.50 |

Results between the bars are inconclusive and reported with their numbers. E2 is decided only if
R0 passes and E1 is supported; otherwise the ratio has no meaningful denominator.

**How each outcome reads, written now:**

- **E2 supported:** a model that never saw SAM's box finds the same museum difference in
  elongation. That leans toward the material: how long and complete the fossils are, and how
  much matrix stays on them. It doesn't fully prove it, because BiRefNet still decides what's
  salient from the same photo, so a slab that stands out on one museum's backdrop is kept.
  But a slab kept because it stands out is part of the specimen as the museum stores it.
- **E2 refuted:** the elongation difference is mostly where SAM's box-prompted mask stops.
  That leans toward the setup and segmentation, and the outline caveat on experiment 10 gets
  stronger.

**Why these bars.** K_R uses the same 0.50 and 0.80 scale as experiments 10 and 10b. E1's 0.10
says a single number has to carry a real museum signal before a ratio of it means anything.
R0's 0.50 IoU is lower than 10b's 0.70 because BiRefNet isn't steered to the same object, and a
box-free model that keeps the slab where SAM kept only the fossil is the very difference this
experiment looks for; 0.50 still rules out outlining something else.

**One run.** No retry with other thresholds, components or segmenters on this question.

## 5. Exploratory, labelled, not part of R0, E1 and E2

- Per museum: median e(S), e(R) and IoU(R, S).
- The embedded view: R's ellipse turned horizontal and cropped (10b's Erot built from R), both
  backbones, as a share of 10b's S Erot.
- Area fraction of R and S, per museum, to see whether one museum's R keeps more slab.

## 6. Code checks before the real run

On synthetic data, recorded in section 9 before BiRefNet sees a real photo:

1. Elongation is 0 (to 0.02) for a disc, matches log(a / b) (to 0.02) for an ellipse with
   semi-axes a and b, and doesn't change with rotation or scale.
2. Component choice keeps the blob that overlaps S most, drops other blobs, and gives an empty
   mask when nothing overlaps.
3. The probe on one feature, with museum signal only in e, gives P1n well above 0; with no
   signal, near 0.
4. BiRefNet on a synthetic dark ellipse on a plain light backdrop returns that ellipse
   (IoU > 0.90). This is the first time the model runs.

## 7. Threats to validity

| Objection | Answer |
|---|---|
| "S picks the component" | It picks which blob, not the blob's shape. A wrong pick shows up as low IoU in R0 |
| "BiRefNet sees the same photo" | True. Section 4 says what E2 supported can and can't mean |
| "BiRefNet was trained on everyday objects, not fossils" | R0 checks it finds the fossil; section 5 reports where it fails by museum |
| "One feature is a weak probe" | That's the point: if one number names the museum, the claim is narrow and easy to check |
| "19 cells" | Same pool as 10 and 10b; the CIs carry it |

## 8. Milestones

1. [x] Code checks pass.
2. [x] Masks built, elongations and hashes frozen.
3. [x] R0 and E1 decided (pass, supported).
4. [x] E2 decided (inconclusive), results note 27, figure, `research-integrity-check`.

## 9. Freeze record and amendment log

| Date | What | Why |
|---|---|---|
| 2026-12-05 | Pre-registration written. BiRefNet downloaded at commit `e2bf8e4` (`model.safetensors` SHA-256 `9ab37426...56a154`, `birefnet.py` `208771ae...bfe5ef`); `kornia` 0.9.2, `kornia_rs` 0.2.0 and `einops` 0.8.2 installed, nothing else changed. I read `birefnet.py` before any run: no network or shell calls; the backbone's own weight loading is off (`bb_pretrained: false`) | Before BiRefNet has run on anything |
| 2026-12-05 | **Code checks 1 to 3 done** (`tests/test_elongation_probe.py`, synthetic data): elongation is 0 for a disc and log(3) for a 3:1 ellipse at any angle and scale (to 0.02); component choice keeps the blob overlapping S and returns empty when none does; the one-feature probe finds a planted museum signal (P1n > 0.5) and none when there is none (|P1n| < 0.2); an R0 failure leaves E2 not decided. 93 tests pass. Code `src/vision/elongation_probe.py`. One detail the text didn't fix, set now: a photo with an empty R stays in the probe with e(R) = 0 (a disc), so E2 isn't scored on a filtered pool; empties already count against R0. Check 4 (BiRefNet on a synthetic ellipse) not run yet: running the model's own code needs Michael's OK | Before BiRefNet has run on anything |
| 2026-12-05 | **Code check 4 done** after Michael approved running BiRefNet's code: on a synthetic dark ellipse on a light backdrop (768 x 1024), BiRefNet returns it at IoU 0.9998 (bar 0.90). Peak GPU memory 1.7 GB, so it runs beside the gprMax A10 training | Before any real photo |
| 2026-12-05 | **Masks built** (`results/logs/exp10c_build.log`): 1115 BiRefNet masks and both elongations, before any probe ran or any summary was printed. SHA-256 `elong.csv` `5c324e89...87ee014` | Frozen before analysis |
| 2026-12-05 | **Result** (`results/logs/exp10c_analyse.log`, `results/experiment_10c/result.json` `f844a397...917a9b`), 1115 photos, 19 genus cells. **R0 passes**: R non-empty in 0.950 of photos, median IoU(R, S) 0.986. **E1 supported**: P1n_S 0.231 [0.159, 0.302]. **E2 inconclusive**: P1n_R 0.167, K_R 0.721 [0.376, 1.153]. Spearman e(S) vs e(R) 0.904; per-museum median elongations from S and R differ by at most 0.05 | Pre-registered decision |
| 2026-12-05 | **Exploratory, added after the result** (`results/logs/exp10c_explore_empties.log`, `exp10c_explore_exp10_without_empties.log`). Of the 56 empty R masks, 54 are YPM. Looking at 6 of them: they are close-ups of a rock surface with no distinct object in frame; SAM's mask there is an arbitrary patch of rock, and BiRefNet finds no foreground or a different patch. Under the registered rule those photos get e(R) = 0, all in one museum. Dropping them (both e(S) and e(R), 1059 photos, 16 cells left) gives K_R 1.000 [0.775, 1.256]. The same photos dropped from experiment 10 and 10b move R_C, R_B, SilCrop's share and K_H by under 0.05 on both backbones, so they didn't drive those results. E2's verdict stays inconclusive as written; the drop-out number can't replace it | Explains the inconclusive E2 and finds a mask problem K0b's 50-mask sample missed |
| 2026-12-06 | **Mask screen, post hoc** (`src/vision/mask_screen.py`, `_elong/screen.csv` `4656b1b1...681b089`, `results/logs/screen_*.log`, `results/experiment_10c/explore_screen_sensitivity.json` `5937039e...c2951`). Two flags for later mask-based work: **rock_closeup** (no BiRefNet foreground overlapping SAM): 56 photos, 54 YPM. **masks_disagree** (both found something, IoU < 0.5, R0's bar): 95, 71 YPM. A look at 24 of the 95: mostly one segmenter took the slab and the other the fossil; a few times BiRefNet took a scale cube or a ruler. Either mask can be the wrong one, so this flag says the outline isn't well defined, not that SAM failed. Rerunning experiment 10's R_C, R_B and 10b's K_Sm, K_H with flagged photos dropped: the unflagged run reproduces the registered numbers; without both flags (964 photos, 13 cells) R_C 0.89 and 0.89, R_B 1.10 and 1.01, K_Sm 0.93 and 0.95, K_H 0.88 and 0.88. Every value stays on the same side of the 0.50 and 0.80 bars; the largest move is DINOv2 K_Sm without rock close-ups only, 0.85 | Pre-submission screen; no registered verdict changes |
