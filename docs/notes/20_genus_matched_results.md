# Experiment 07 results: the museum is just as readable inside one genus

**Date**: 2026-12-04
**Pre-registration**: `docs/experiments/experiment_07_genus_matched.md` (freeze record, result and
the exploratory ceiling check are in its section 9 log)
**Code**: `src/data/download_gbif_genus.py`, `src/vision/specimen_groups.py fixed`,
`src/vision/genus_probe.py`, output in `results/experiment_07/`, logs
`results/logs/exp07_download.log`, `exp07_pipeline.log`, `exp07_probe.log` (first run),
`exp07_probe_v2.log` (after the review fix, the numbers reported here), `exp07_explore_normalised.log`

## Question

Inside a class, museums can differ in how they photograph (setup) or in what they hold (content).
Experiments 04 to 06 couldn't separate the two. Here I compared museums on the same genus, which
takes out most of the content difference, and asked whether the museum is still easy to read.

## What I did

A new GBIF download, selected from record counts only: genera that at least two of the six pilot
museums hold with 50 or more CC0 photographed specimens, 40 per museum-genus cell, no overlap
with the pilot. 4926 photos came down (fewer than the 6,200 planned, some image servers stopped
delivering), 4806 after the photo-type filter and exact copies. Same filter, same 0.97 grouping,
same backbones and probe as experiment 04, no retuning. After the eligibility rule (20 specimen
groups per cell, two cells per genus): **47 genera, 97 cells, 3757 photos**. Brachiopods
(Rhynchonellata) are 18 of the 47 genera.

## Results

95% CIs over specimen groups, 10,000 resamples.

| Claim | DINOv2 | SigLIP 2 |
|---|---|---|
| M1, P1_genus | 0.436 [0.428, 0.444], supported | 0.491 [0.487, 0.495], supported |
| M2, P1_class | 0.529 [0.516, 0.541] | 0.589 [0.581, 0.596] |
| M2, P1_class minus P1_genus | 0.093 [0.081, 0.104], inconclusive | 0.098 [0.091, 0.104], inconclusive |
| M3, A_in / A_out (genus label) | 0.587 / 0.241 | 0.557 / 0.149 |
| M3, G_genus | 0.346 [0.332, 0.360], supported | 0.408 [0.394, 0.422], supported |
| M4, same M1 and M3 verdicts | supported | |

Genus chance is 0.021 (47 genera). A_out per held-out museum, DINOv2: FMNH 0.18, MNHNL 0.44,
NHMUK 0.40, USNM 0.32, YPM 0.21; SigLIP 2: FMNH 0.04, MNHNL 0.26, NHMUK 0.22, USNM 0.23,
YPM 0.17. These are the numbers after the review fix logged in section 9 (A_out now trains on
LACM too, and each interval uses its registered strata); no verdict changed.

## What it means

1. **Matching the genus doesn't take the museum away.** With only two museums in most genus
   cells, the probe names the museum at balanced accuracy 0.925 (DINOv2) and 0.981 (SigLIP 2).
   The genus mix isn't what carries the museum signal.
2. **M2's gap of about 0.09 is a ceiling effect, not a drop.** I found this after the run, so it is
   exploratory. P1 is excess over 1/k, and its ceiling is 1 - 1/k: 0.5 for the 44 genus cells with
   two museums, up to 0.8 for class cells with five. Scaled by each cell's ceiling, museum within
   genus and within class come out the same (0.855 vs 0.853 DINOv2, 0.963 vs 0.958 SigLIP 2), and
   so does plain balanced accuracy (0.925 vs 0.915, 0.981 vs 0.976). M2 stays inconclusive as the
   rule decided it, but the honest reading is that matching the genus removed close to nothing.
   This was a flaw in how I wrote M2: P1 can't be compared across cells with different numbers of
   museums. I've noted it for any later P1 comparison.
3. **The genus probe has a large gap on an unseen museum.** It loses 0.35 (DINOv2) and 0.41
   (SigLIP 2). On SigLIP 2, FMNH's held-out genus accuracy is 0.04, barely above chance (0.02).
   On the same photos and held-out museums, a class probe's gap is 0.25 and 0.29 (exploratory,
   point estimates, added after review). So on this data the genus gap is the larger one. I don't
   read that as finer labels causing more shortcut use: the two tasks differ in chance level and
   in how many museums hold each label, and the comparison has no interval. It fits a probe that
   learns "this museum's photos of genus X" when each genus comes from two or three museums, but
   that is a description, not a test.
4. **This is not a brachiopod effect.** Leaving out the 18 brachiopod genera, P1_genus is 0.413
   and 0.479 (vs 0.436 and 0.491 with them), and every class sits between 0.34 and 0.51 on
   DINOv2 and 0.45 and 0.55 on SigLIP 2 (exploratory, per-genus table in the result JSONs).

Taken with experiments 05 and 06: the museum signal inside a class isn't mainly which genera each
museum holds. It survives genus matching almost whole, so it is setup, or content below genus
level (species, preservation, locality, preparation), and it isn't only in the photo edges. Note
19 leaned toward content from the erasure result; this result says genus-level content isn't the
answer, which pushes it back toward setup or finer content.

## Limits

- Same genus is not same specimen. Species, locality, preservation and preparation still differ
  between museums. M1 is an upper bound on setup alone.
- Most genus cells have two museums, so the within-genus task is easier than a five-way one. The
  ceiling check deals with the scoring; it can't make the two tasks equally hard.
- The filter wasn't re-audited on these photos. Kept shares per museum were at most 0.011 below the
  pilot share, or higher, so no museum was flagged.
- 47 genera, 5 held-out museums, YPM is about half the photos. LACM had too few genera to be held
  out.
- The same-photo class gap (point 3) is post hoc too and has no interval.
- The ceiling check is post hoc and the reading of M2 depends on it. It refits nothing and uses the
  saved per-cell numbers, so anyone can rerun it.

## Where this leaves the shortcut question

Four experiments in: the museum is readable from the whole photo, from the center, after linear
erasure (nonlinearly), and now inside a single genus. Removing it hasn't helped transfer, and
matching content at genus level doesn't remove it. The next useful test separates setup from
finer content: the same specimen photographed by two museums (casts, exchanged material) if GBIF
has enough of it, or a check of what the probe looks at within genus (background colour and
scale bars against the fossil itself).

`research-integrity-check`: pre-registered with the selection, manifest, filter counts and
embedding hashes logged before the probe ran; code checks logged first; specimen groups keep
splits leak-free; 10,000-resample CIs; M2 reported as decided, with the ceiling flaw stated as
mine and the check labelled post hoc; written as a negative for the content reading. No figure or
paper table yet.
