# Draft: museum specimen photos (experiments 04 to 12)

**Status**: first draft of the photo part of the paper, 2026-12-06. Every number here comes from
a pre-registered experiment and its results note; the note is named next to each claim. Nothing
new was run for this draft.

**Figures and tables used**: T-photo (below), `results/figures/museum_photo_summary.png`
(F-photo), `results/figures/exp10_cutout_retained.png` and `exp10b_outline_retained.png` as
supporting.

---

## Why this is in a GPR paper

The radar study asks whether a detector learns the target or the setting it was trained in.
Real fossil GPR is too scarce to ask that at scale, so I asked the same question of a data set
that is large and real: openly licensed fossil photos that museums publish to GBIF. The "setting" there is
the museum that photographed the specimen. If frozen vision models learn the museum as readily
as the fossil, that's a warning for any fossil model trained on one institution's data, and it
gives the radar result a real-data companion.

## Data and method

- **Photos.** Fossil specimen photos from GBIF (records CC0; photos CC0 from FMNH, USNM and
  YPM, CC BY 4.0 from LACM, MNHNL and NHMUK), filtered to photos of specimens (register
  scans and label cards dropped by a SigLIP 2 filter checked by AI consensus). Experiment 04:
  3407 photos, 15 classes, 6 museums (FMNH, LACM, MNHNL, NHMUK, USNM, YPM). Experiments 07 to
  12 use a genus-level download: 4926 photos, 47 genera with two or more museums (note 20).
- **Embeddings.** Frozen DINOv2-large and SigLIP 2 so400m. No fine-tuning anywhere.
- **Probe.** Logistic regression, C = 1, balanced classes, StratifiedGroupKFold over specimen
  groups (photos of one specimen never straddle a fold), 5 fold seeds.
- **Museum signal.** Balanced accuracy of a museum probe inside a cell, normalised to P1n =
  (BA - 1/k) / (1 - 1/k) for k museums, so 0 is chance and 1 is perfect.
- **Ratios.** Each control is reported as the share of the museum signal it keeps: P1n under
  the control over P1n without it, on the same cells. 95% percentile bootstrap over cells
  (genera), 10,000 resamples. The same bars throughout: >= 0.80 with a lower bound above 0.50
  means the control keeps the signal, < 0.50 means it removes most of it, between is
  inconclusive.
- **Pre-registration.** Every experiment was written down before it ran, with its bars and how
  each outcome would read, and every deviation is logged with a date in its section 9.

## Results

### The shortcut exists (04 to 07)

**T-photo, part 1.** Balanced accuracy, or its excess over chance where marked, 95% CI over
specimen groups where the experiment reported one.

| Experiment | Measure | DINOv2 | SigLIP 2 | Note |
|---|---|---|---|---|
| 04 | Class, museums mixed (A_in) | 0.76 [0.74, 0.77] | 0.77 [0.75, 0.78] | 16 |
| 04 | Class, test museum unseen (A_out) | 0.47 [0.46, 0.50] | 0.44 [0.43, 0.47] | 16 |
| 04 | Gap G | 0.29 [0.26, 0.30] | 0.32 [0.29, 0.33] | 16 |
| 05 | Museum from the middle 70% only (excess over chance, P1) | 0.57 [0.55, 0.58] | 0.62 [0.61, 0.63] | 18 |
| 06 | A_out change after erasing museum directions (LEACE) | -0.019 [-0.032, -0.005] | -0.008 [-0.025, 0.007] | 19 |
| 07 | Museum inside one genus (excess over chance, P1, 47 genera) | 0.44 [0.43, 0.44] | 0.49 [0.49, 0.50] | 20 |
| 07 | Same, as balanced accuracy (exploratory, no CI) | 0.93 | 0.98 | 20 |
| 07 | Genus gap G_genus | 0.35 [0.33, 0.36] | 0.41 [0.39, 0.42] | 20 |

A class probe trained on frozen embeddings loses about 0.3 balanced accuracy on a museum it has
never seen (04). The museum is readable without the photo border (05). Erasing its linear
directions doesn't help transfer, and a nearest-neighbour probe still reads the museum after
erasure (06, exploratory). And it's as readable when every photo is the same genus (07). So
the museum signal isn't only the border, can't be removed by a linear projection, and isn't
which genera a museum holds.

### What carries it (10 to 12)

**F-photo** puts every pre-registered ratio from experiments 10 to 12 on one axis.

**T-photo, part 2.** Share of the museum signal kept, 95% CI.

| Experiment | Control | DINOv2 | SigLIP 2 | Verdict | Note |
|---|---|---|---|---|---|
| 10 | Fossil cut out on white / full photo | 0.86 [0.79, 0.93] | 0.83 [0.78, 0.88] | M1 refuted | 25 |
| 10 | Background only / full photo | 1.09 [1.02, 1.16] | 1.00 [0.98, 1.02] | M2 supported | 25 |
| 10b | Smoothed outline / SAM outline | 0.93 [0.81, 1.07] | 0.96 [0.89, 1.02] | O1 refuted | 26 |
| 10b | Convex hull / SAM outline | 0.86 [0.75, 1.00] | 0.84 [0.78, 0.91] | O2 supported | 26 |
| 10c | Box-free elongation / SAM elongation (one feature) | 0.72 [0.38, 1.15] | | E2 inconclusive | 27 |
| 11 | One species / its genus (14 cells) | 0.95 [0.90, 1.00] | 1.00 [0.98, 1.02] | S1 supported | 28 |
| 12 | One species in one state / that species (7 cells) | 1.00 [0.93, 1.07] | 1.01 [1.00, 1.03] | not decided | 29 |

Experiment 10 used 1115 single-view photos in 19 genus cells, with SAM 2 masks that passed a
quality gate (0.96). Cutting the fossil out keeps 83 to 86% of the museum signal, and the
background alone keeps all of it. So the setup names the museum on its own, and so does the
fossil without its setup.

10b asks where in the cutout. A black silhouette of the outline alone keeps 0.65 to 0.78 of the
full photo's museum signal (exploratory, note 25). Smoothing that outline keeps 93 to 96% of
the silhouette's signal, and a convex hull keeps 84 to 86%. It's in gross shape,
and a single number, elongation, carries much of it (exploratory: an ellipse keeps 0.75 and
0.84). 10c checks that this isn't SAM's box prompt drawing the shape: a box-free segmenter
(BiRefNet) gives the same elongation per photo (Spearman 0.90), and the per-genus ratio is
inconclusive only because 54 YPM photos are rock close-ups where neither mask is a fossil.
Without them it's 1.00 [0.78, 1.26], post hoc.

11 and 12 ask whether the fossil part is collection content. Inside one species the museum is
named as well as inside its genus (11), so it isn't the species mix. Inside one species from one
state the numbers say the same (12), but that test had 7 cells against a guard of 8, so it's
not decided.

## What I claim

1. Frozen DINOv2 and SigLIP 2 embeddings of museum fossil photos encode which museum took the
   photo, strongly enough that a class probe loses about 0.3 balanced accuracy on an unseen
   museum.
2. The museum is readable from the setup alone and from the fossil alone. Cutting the
   background out doesn't remove it.
3. In the fossil, much of it is gross shape (10b, pre-registered). Elongation alone carries a
   large part of that (exploratory). A box-free segmenter gives the same elongation per photo
   (Spearman 0.90), though its pre-registered ratio test was inconclusive (10c).
4. It isn't which genera a museum holds (07), and, for FMNH and YPM, not which species (11).

## What I don't claim

- **Why the fossils differ in shape.** Preparation, completeness, how specimens are trimmed and
  which pieces get photographed are all left. Locality finer than a state isn't ruled out;
  formation is too sparsely recorded in GBIF to test.
- **That this holds for every museum pair.** Experiments 11 and 12 are almost all FMNH against
  YPM.
- **That fine-tuned models behave the same.** Everything is frozen embeddings and linear probes.
- **Anything about GPR directly.** This is a companion on real data, not a radar result.

## Left out, and why

| Experiment | Why it isn't in the paper |
|---|---|
| 08, 08b, setup attributes | Annotator gate failed (only "views" passed in 08b), so nothing was decided |
| 09, background swap | Mask gate failed (0.68 against 0.70) |
| 09b, background swap on single views | A blind hand-check found the swapped photos visibly edited (0.77 against 0.50), so the swap isn't clean |

They stay in the repo with their notes (21 to 24), and I'd mention them in one sentence each as
tried and failed gates.

## Open before submission

- ~~Screen the YPM rock close-ups out.~~ Done post hoc (10c section 9): 56 rock close-ups
  (54 YPM) and 95 photos where BiRefNet and SAM disagree (IoU < 0.5, 71 YPM). Dropping both
  (964 photos, 13 cells) keeps every ratio in T-photo part 2 on the same side of its bars:
  cutout 0.89 and 0.89, hull 0.88 and 0.88. One sentence in the text, numbers in a supplement.
- Decide whether 12 gets a sentence or a footnote. Right now it's a sentence with "not
  decided" in it.
- The integrity check for each experiment is in its note. The draft's own check is below; run
  it again once the radar sections sit next to it.

## `research-integrity-check` on this draft (2026-12-06)

| # | Item | Verdict | Evidence |
|---|---|---|---|
| 1 | Pre-registered | PASS | Every row in T-photo is a registered measure or labelled exploratory or post hoc; verdicts are the registered ones, including the failed and inconclusive ones |
| 2 | Controlled | PASS | Each ratio changes one thing on the same photos and cells (view, cell level); the paper says which |
| 3 | Leak-free | PASS | Specimen-group folds in every probe (StratifiedGroupKFold), stated in the method |
| 4 | Uncertainty | PASS | 95% CIs on every registered number in both tables; the one balanced-accuracy row without a CI is marked exploratory. Fixed in this pass: four part 1 rows had no CI |
| 5 | Physics-grounded | N-A | No synthetic GPR data in this section |
| 6 | Scoped | PASS | "What I don't claim" covers cause of shape, museum pairs, fine-tuning and GPR. Fixed in this pass: claim 3 leaned on exploratory numbers without saying so, claim 4 didn't carry the FMNH and YPM scope, and 06 was read as "not linear", which 06 doesn't show |
| 7 | Reproducible | PASS | Every number points to a note; result JSONs are hashed in each pre-registration; figure from `python -m src.vision.plot_setup_swap` |
| 8 | Logged | PASS | Notes 16 to 29, pre-registration section 9 logs |
| 9 | Honest about negatives | PASS | 08, 08b, 09, 09b listed with their failed gates; 10c inconclusive and 12 not decided shown as hollow markers and in the verdict column |
| 10 | Voice | PASS | First person, no em dashes or "--" |

All items pass after the fixes above. This section feeds the paper as T-photo and F-photo.
