# Experiment 10b results: the outline's museum signal is gross shape, mostly elongation

**Date**: 2026-12-05
**Pre-registration**: `docs/experiments/experiment_10b_outline_probe.md` (written after
experiment 10's outline result, before any view here existed)
**Code**: `src/vision/outline_probe.py`, figure `src/vision/plot_setup_swap.py`, output in
`results/experiment_10b/`, logs `results/logs/exp10b_*.log`
**Figure**: `results/figures/exp10b_outline_retained.png`

## Question

Experiment 10 found that the SAM mask alone, cropped, still names the museum (about 0.56 and
0.61 P1n). Is that the fossils' real shapes (collection content), or the way SAM cuts each
museum's photos (the setup leaking into the mask)? I took the silhouette apart into versions
that keep less and less of it, plus a second segmenter's outline, and asked how much signal
each keeps.

## Result

Same pool as experiment 10: 1115 single-view photos, 19 genus cells. Shares are relative to the
SAM silhouette S.

| | DINOv2 | SigLIP 2 | Verdict |
|---|---|---|---|
| G0, GrabCut outlines the same object (IoU bar 0.70) | 0.971 | | pass |
| K_Sm, smoothed, no fine edge detail | **0.93** [0.81, 1.07] | **0.96** [0.89, 1.02] | O1 refuted |
| K_H, convex hull | **0.86** [0.75, 1.00] | **0.84** [0.78, 0.91] | O2 supported |
| K_G, GrabCut outline | **0.99** [0.90, 1.10] | **1.00** [0.93, 1.07] | O3 supported, weak (below) |
| Same verdicts on both backbones | | | O4 supported |

- **O1 refuted.** Smoothing away raggedness, notches and holes barely touches the signal. SAM's
  ragged edges on NHMUK photos are real, but they aren't what names the museum.
- **O2 supported.** The convex hull, which keeps only extent, aspect and orientation, keeps
  84 to 86% of it.
- **O3 supported, but it tests less than I hoped.** GrabCut agreed with SAM at a median IoU of
  0.97. Started from SAM's box, it mostly redraws SAM's outline. I logged this at build time,
  before any probe ran. So O3 says that redrawing the edge with a different method doesn't
  remove the signal, not that the signal is independent of SAM.

## Most of it is elongation (exploratory, registered in section 5)

- The moment ellipse (centroid and second moments, nothing else) keeps 0.75 and 0.84.
- Turned so its major axis is horizontal, the ellipse still keeps 0.68 and 0.80. After cropping,
  that view is a single number per photo: how elongated the shape is. One number carries most of
  the outline's museum signal.
- Turning the hull the same way keeps 0.78 and 0.81, so orientation, how a museum lays the
  fossil down, adds a little but isn't the main part.

## What it means

Going in, the pre-registration said O1 refuted with O2 supported leans toward collection content,
because elongation, breakage and how much matrix is left are properties of the material. That's
where this lands. But the lean is limited:

- **Elongation of the mask is also what SAM decides to include.** If SAM takes the whole slab in
  one museum's photos and only the fossil in another's, elongation differs for reasons of setup.
  GrabCut can't rule that out, because it started from SAM's box and the box sets the aspect.
- So the honest reading is: the outline's museum signal is a gross-shape property, mostly
  elongation, and isn't fine edge noise. Whether that elongation belongs to the specimens or to
  where the mask stops is still open.

For the paper this doesn't change experiment 10's claim. Background removal doesn't remove the
museum signal, and part of what survives is the shape of what got cut out. 10b narrows that
part to gross shape.

## Limits

- **GrabCut isn't independent of SAM here**, for the reason above. It's the main limit and it
  is why O3 can't carry the question.
- **19 genus cells**, the same pool and the same limit as experiment 10.
- **One smoothing scale** (sigma 3% of the box), fixed in advance.
- **The ellipse and rotation results are exploratory.**

## What next

- **A segmenter that doesn't start from SAM's box** (a box-free salient-object model, or
  thresholding on the backdrop alone) would test the elongation channel properly. That needs a
  download and a new pre-registration.
- **Measure elongation where it can't come from a mask:** catalogue records with specimen
  dimensions, where museums publish them. If elongation differs by museum there too, it's the
  material.

## `research-integrity-check`

| # | Item | Verdict | Evidence |
|---|---|---|---|
| 1 | Pre-registered | PASS | Rules fixed in 10b sections 2 and 4 before any view existed. The build crash fix and the G0 caveat are logged in section 9 before any probe ran |
| 2 | Controlled | PASS, narrowed | Views differ only in how the mask is simplified; all cropped the same way. GrabCut shares SAM's box, so O3 is reported as a weak test |
| 3 | Leak-free | PASS | Experiment 07's folds over specimen groups inside each genus cell, unchanged; each view trained and scored on its own |
| 4 | Uncertainty | PASS | 5 fold seeds; bootstrap over genus cells, 10,000 resamples; 19 cells stated; claims phrased as "leans" |
| 5 | Physics-grounded | N-A | No synthetic GPR data |
| 6 | Scoped | PASS | Frozen embeddings, single-view museum photos, SAM masks; nothing about field photos |
| 7 | Reproducible | PASS | `.venv`, GrabCut seeded, views and embeddings hashed in section 9, 88 tests pass (`tests/test_outline_probe.py`) |
| 8 | Logged | PASS | Pre-registration section 9, this note, logs `exp10b_*.log` |
| 9 | Honest about negatives | PASS | O3's weakness is stated next to its verdict, and the cause stays open |
| 10 | Voice | PASS | No em dashes or "--" in the note, the pre-registration or the code |

All items pass. Like experiment 10 it has no slot among experiment 03's T1 and F1 to F6. It
belongs in the museum-photo part of the paper as a caveat on experiment 10's result, with
`exp10b_outline_retained.png` as a supplementary figure.
