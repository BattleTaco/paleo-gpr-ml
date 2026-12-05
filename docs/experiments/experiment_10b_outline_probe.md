# Experiment 10b, Outline Probe: Is the Museum in the Fossil's Shape or in How SAM Cuts It? (pre-registered)

**Date**: 2026-12-05
**Status**: Pre-registration. Written before any view in this experiment exists (no smoothed,
hull, ellipse or second-segmenter mask has been made) and before any probe in it has run.
**Rule I hold myself to**: thresholds and analysis below are fixed now. Any change made after
seeing results is logged in section 9 with a date and reason, and reported with the results.

## 0. What I already know

From experiment 10 (note 25), on 1115 single-view photos in 19 genus cells:

- A cutout keeps 0.86 (DINOv2) and 0.83 (SigLIP 2) of the full photo's museum signal (M1
  refuted).
- Added after that result, as exploratory: the SAM mask alone, as a black shape on white, keeps
  0.78 and 0.72. Cropped to its box, so no position or size in the frame (SilCrop), it keeps
  0.72 and 0.65. In P1n terms SilCrop is about 0.56 (DINOv2) and 0.61 (SigLIP 2).
- Mask shape differs by museum. Median perimeter^2 / 4 pi area: NHMUK 2.7, LACM 1.9, YPM 1.4,
  USNM 1.3, FMNH 1.1.

Experiment 10 couldn't say why the outline carries the museum. Two causes fit:

1. **Collection content.** Museums hold differently prepared, broken or matrix-bound material,
   so the fossils really have different shapes.
2. **The setup leaking into the mask.** SAM cuts each museum's photos differently, because the
   backdrop, lighting and contrast differ. Then the outline is a record of the setup, not of the
   fossil.

This experiment takes the SilCrop view apart. It is the follow-up listed in note 25 under "What
next". Its bars were set from the questions below, not from the numbers above, which only show
there is a signal to take apart.

---

## 1. Views

Every view is a black shape on white (0 inside, 255 outside, 3 channels), cropped to the shape's
bounding box plus 5% and padded to square with white, exactly as SilCrop in experiment 10
(`crop_square`). Then the same JPEG save (quality 92). Cropping takes position and size in the
frame out of every view, so all of them ask only about shape.

| View | Mask | What it keeps |
|---|---|---|
| **S**, SAM silhouette | SAM 2.1 mask as frozen in 09 (`_seg/`) | the reference: experiment 10's SilCrop, rebuilt |
| **Sm**, smoothed | S blurred with a Gaussian, sigma 3% of the mask's longest bounding-box side, thresholded at 0.5, holes filled | the outline without fine edge detail (raggedness, small notches, holes) |
| **H**, hull | convex hull of S | gross shape only: extent, aspect, orientation, convex outline |
| **G**, GrabCut | OpenCV GrabCut on the 1024 px photo, initialised with S's bounding box plus 5%, 5 iterations, foreground = definite or probable foreground | a second segmenter's outline of the same object |

**Why GrabCut.** It runs locally with no download, it's deterministic, and it works on pixel
colour statistics rather than a learned model, so it doesn't share SAM's training. It does share
two things with S, stated now: the starting box comes from S, and both methods see the same
photo, so a backdrop that changes where the edge appears can move both.

Each view is embedded with both frozen backbones (DINOv2-large `47b73ee`, SigLIP 2 so400m
`e8e4872`, `embed_specimens.embed`).

## 2. Probe and measures

**Museum probe**, per view and backbone, exactly experiment 10's (`cell_p1n`, which is
experiment 07's): per genus cell, logistic regression, StratifiedGroupKFold over specimen groups,
07's fold seeds, trained and scored inside one view. P1n is averaged over genus cells.

**Shares of the silhouette signal**, ratios of cell means against S:

- **K_Sm** = P1n(Sm) / P1n(S)
- **K_H** = P1n(H) / P1n(S)
- **K_G** = P1n(G) / P1n(S)

CI: 95% percentile bootstrap over genus cells, 10,000 resamples, seed 2026 (`ratio_boot`).

**Agreement guard.** Per photo, IoU between the G and S masks at 1024 px. Its median over the
pool is **IoU_G**.

## 3. Pool

Experiment 10's pool, unchanged: 1115 photos in 19 genus cells, same rows and order as
`_cutout/files.csv` (SHA in experiment 10 section 9). No new mask gate for S, which passed K0b.
G has no mask gate of its own beyond the agreement guard; a hand rating would take another
Sonnet round on a second set of masks, and the guard asks the narrower question this test needs:
did GrabCut outline the same object.

## 4. Hypotheses and decision rules

| ID | Claim | Supported if | Refuted if |
|----|-------|--------------|------------|
| **G0** | Guard: GrabCut outlines the same object | IoU_G >= **0.70** | below: O3 not decided |
| **O1** | Fine edge detail carries most of the outline's museum signal | K_Sm <= **0.50**, CI upper bound < 0.80 | K_Sm >= 0.80 |
| **O2** | Gross shape alone carries most of it | K_H >= **0.80**, CI lower bound > 0.50 | K_H < 0.50 |
| **O3** | The outline signal isn't specific to SAM | K_G >= **0.80**, CI lower bound > 0.50 | K_G < 0.50 |
| **O4** | Not one model's quirk | O1 to O3 get the same verdicts on both backbones | they differ |

Results between the bars are inconclusive and reported with their numbers.

**How each outcome reads, written now:**

- **O3 refuted:** another segmenter's outline of the same object doesn't carry the museum, so
  experiment 10's outline signal is mostly how SAM cuts each museum's photos. That leans toward
  cause 2.
- **O3 supported:** two unrelated methods give outlines that both carry the museum. That fits
  cause 1, but doesn't prove it: both see the same photo, and GrabCut starts from S's box.
- **O1 supported:** the signal is in fine edge detail. Raggedness at that scale is where
  backdrop texture, JPEG noise and SAM's edge behaviour act, so this leans toward cause 2.
- **O1 refuted and O2 supported:** the signal survives smoothing and sits in gross shape.
  Elongation, breakage and how much matrix is left are properties of the material, so this
  leans toward cause 1. Orientation is not: how a museum lays a fossil down for the photo is
  setup, and H keeps it (section 5 checks it).

No single outcome here settles the cause. The claim I'd take from it is which way the evidence
leans, stated as that.

**Why these bars.** Same scale as experiment 10: 0.50 means the signal is at least halved,
0.80 means most of it is kept. G0's 0.70 IoU is the usual "same object, different edge" level
for single-object masks; below it GrabCut is outlining something else, often including the slab
or label.

**One run.** No retry with other sigmas, iterations or segmenters on this question. If G0 fails,
I report O3 as not testable with GrabCut.

## 5. Exploratory, labelled, not part of O1 to O4

- **Ellipse (E):** the moment-matched ellipse of S (same centroid and second moments), cropped
  the same way. Keeps elongation and orientation only.
- **Orientation removed:** H and E rotated so their major axis is horizontal before cropping, to
  see how much of what they keep is how the fossil was laid down.
- **GrabCut raggedness per museum,** the same perimeter^2 / 4 pi area measure as experiment 10,
  next to SAM's.
- **IoU_G per museum,** to see whether GrabCut and SAM disagree more in some museums' photos.

## 6. Code checks before the real run

On synthetic data, recorded in section 9 before any real view is built:

1. Smoothing leaves a clean disc almost unchanged (IoU > 0.97) and makes a jagged disc much
   smoother (perimeter^2 / 4 pi area drops by more than half its excess over 1).
2. The hull of an L shape is convex and contains it; the moment ellipse of a drawn ellipse
   matches it (IoU > 0.95).
3. GrabCut on a synthetic photo (a textured object on a plain backdrop, box from the true mask
   plus 5%) recovers the object with IoU > 0.90.
4. Every view is square, black on white, and goes through the one save function.
5. The ratio bootstrap of a constant gives that constant (experiment 10's test, still passing).

## 7. Threats to validity

| Objection | Answer |
|---|---|
| "GrabCut starts from SAM's box" | True. The box gives extent, which H also keeps; it doesn't give the outline. Stated as shared in section 1 |
| "Both segmenters see the same photo" | True, and it's why O3 supported can't prove cause 1 (section 4) |
| "Smoothing at 3% is arbitrary" | It is one fixed scale, chosen now. Section 4 reads O1 at that scale only |
| "Holes are filled in Sm, so Sm drops two things at once" | Yes. Sm asks whether fine detail as a whole matters, not which part of it |
| "Orientation is setup, not specimen" | H keeps it. Section 5's rotated views estimate how much it matters; it's flagged in section 4 |
| "19 cells is few" | Same pool as experiment 10, stated there as under 07's 20-genus mark. The CIs carry it |

## 8. Milestones

1. [x] Code checks pass.
2. [x] Views built and embedded, hashes frozen.
3. [x] G0 decided (passes).
4. [x] O1 to O4 decided, results note 26, figure, `research-integrity-check`.

## 9. Freeze record and amendment log

| Date | What | Why |
|---|---|---|
| 2026-12-05 | Pre-registration written | After experiment 10's outline result, before any view of this experiment exists |
| 2026-12-05 | **Code checks done** (section 6), `tests/test_outline_probe.py`, synthetic data. (1) Smoothing keeps a clean disc (IoU > 0.97) and removes more than half of a jagged disc's excess raggedness. (2) The hull of an L shape is convex and contains it; the moment ellipse of a drawn ellipse matches it (IoU > 0.95). (3) GrabCut recovers a textured disc on a plain backdrop (IoU > 0.90). (4) Views are square, black on white, one save function. (5) Experiment 10's constant-ratio test still passes. Also verdict bars at their boundaries. 87 tests pass. Code `src/vision/outline_probe.py`, reusing experiment 10's `pool_rows`, `crop_square`, `cell_p1n` and `ratio_boot` unchanged. Two details the text didn't fix, set now: GrabCut is seeded (`cv2.setRNGSeed(0)`) so it's deterministic, and if GrabCut returns no foreground the G view is a blank white square (counted, and the photo stays in, so G isn't scored on a filtered pool) | Before any view exists |
| 2026-12-05 | **Build crashed, fixed, rerun from scratch.** The first build stopped after 80 photos: OpenCV GrabCut raises an error when the box plus 5% reaches every edge of the frame, because nothing is left outside it to model the background. Fix: a box touching the frame edge is pulled in by 1 px, so the outer pixel ring is always background; if GrabCut still errors, the G view is blank, as already set above. New test for a frame-filling box; 6 outline tests pass. The 80 partial views were deleted unseen (no IoU or embedding was computed from them) | A crash, not a result; no number from this experiment existed yet |
| 2026-12-05 | **Views built and embedded**, before any probe ran (`results/logs/exp10b_build.log`, `exp10b_embed.log`): 1115 photos x 7 views (S, Sm, H, G, plus the exploratory E, Hrot, Erot), both backbones. The build printed the guard number: median IoU(G, S) 0.971, so G0 will pass; 12 G views are blank (GrabCut found no foreground). Seen now and worth saying before the probe: an IoU that high means GrabCut, started from S's box, mostly redraws S's outline, so O3 is a weaker test of SAM independence than section 1 hoped. The rule stays; the result will say this next to O3. SHA-256: `files.csv` `86a4626e...1044fd25`, `emb_dinov2.npz` `0f7e951b...a26e01`, `emb_siglip2.npz` `50c26ac4...27655e` | Frozen before analysis |
| 2026-12-05 | **Result** (`results/logs/exp10b_analyse.log`, `results/experiment_10b/result.json` `721d5293...a722e`), 1115 photos, 19 genus cells. **G0 passes**: median IoU 0.971. P1n S / Sm / H / G: 0.559 / 0.518 / 0.482 / 0.553 (DINOv2), 0.613 / 0.588 / 0.517 / 0.613 (SigLIP 2). **O1 refuted on both**: K_Sm 0.928 [0.810, 1.066] and 0.958 [0.890, 1.024]. **O2 supported on both**: K_H 0.863 [0.754, 1.001] and 0.843 [0.777, 0.909]. **O3 supported on both**: K_G 0.989 [0.904, 1.103] and 0.999 [0.930, 1.073], read with the caveat logged above. **O4 supported** | Pre-registered decision |
| 2026-12-05 | **Exploratory, section 5** (`results/logs/exp10b_explore.log`, `explore.json` `c229d72c...d9bc5`). Ellipse E keeps 0.747 [0.619, 0.886] and 0.843 [0.754, 0.935]. With the major axis turned horizontal, Hrot keeps 0.781 [0.664, 0.909] and 0.808 [0.744, 0.877], Erot 0.676 [0.532, 0.857] and 0.805 [0.715, 0.898]. Erot is one number per photo (elongation), so most of the outline's museum signal is how elongated the shape is, not how it's oriented. Per museum, IoU(G, S) runs 0.93 (NHMUK) to 0.98 (USNM); GrabCut is much less ragged than SAM on NHMUK (2.40 against 3.28) and close to it elsewhere. The raggedness numbers differ from experiment 10's because this uses skimage's perimeter, not the earlier contour length; the museum order is the same at the top (NHMUK most ragged) | As registered |
