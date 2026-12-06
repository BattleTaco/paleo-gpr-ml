# Experiment 11, Species-Matched Probe: Does the Museum Signal Survive Inside One Species? (pre-registered)

**Date**: 2026-12-05
**Status**: Pre-registration. Written before any species-level probe has run. Only the number of
eligible species cells has been counted (section 9).
**Rule I hold myself to**: thresholds and analysis below are fixed now. Any change made after
seeing results is logged in section 9 with a date and reason, and reported with the results.

## 0. What I already know

- Experiment 07: inside one genus, frozen embeddings name the museum at balanced accuracy 0.93
  (DINOv2) and 0.98 (SigLIP 2).
- Experiments 10 to 10c: removing the background doesn't remove it; part of what survives is the
  fossil's gross shape, and the shape difference looks like the material, not the mask.

One explanation is left that none of those tests touch: **inside a genus, museums hold different
species.** A probe that names the museum could just be naming the species mix. The to-do list
calls this "separating setup from content below genus". This experiment holds the species fixed.

## 1. Cells

- Experiment 07's analysis set (`_emb/{backbone}_full_probe.npz`, full photos, every view
  type), with GBIF's `species` field from `manifest.csv`. Photos without a species are left out.
- **Species cell**: a species with at least 2 museums that each have **10 or more specimen
  groups** of it. Experiment 07 used 20; at 20 only 2 species qualify (section 9), so 10 is the
  level at which this test can run at all. The number was set from the cell count, before any
  probe.
- **Parent genus cell**: for each species cell, its genus, with the same museums and the same
  10-group rule, using every photo of that genus and those museums (any species or none).

## 2. Probe and measures

- Experiment 07's museum probe, unchanged (`cell_p1n`): logistic regression, C = 1, balanced
  classes, StratifiedGroupKFold over specimen groups, 07's fold seeds, P1n normalised by the
  number of museums.
- **P1n_sp**: mean over species cells. **P1n_gen**: mean over their parent genus cells (a genus
  holding two species cells is counted once per species cell, so the two means pair up).
- **K_sp** = P1n_sp / P1n_gen. 95% percentile bootstrap, 10,000 resamples, seed 2026, resampling
  **genera** (a genus's species cells move together).
- Both backbones: DINOv2-large `47b73ee`, SigLIP 2 so400m `e8e4872`.

## 3. Hypotheses and decision rules

| ID | Claim | Supported if | Refuted if |
|----|-------|--------------|------------|
| **S0** | Guard: enough cells | >= **10** species cells | fewer: S1 and S2 not decided |
| **S1** | The museum signal isn't the species mix | K_sp >= **0.80**, CI lower bound > 0.50 | K_sp < 0.50 |
| **S2** | Not one model's quirk | S1 gets the same verdict on both backbones | it differs |

Results between the bars are inconclusive and reported with their numbers.

**How each outcome reads, written now:**

- **S1 supported:** inside one species the museum is named about as well as inside the genus,
  so the species mix explains little of it. What remains is setup, preparation, locality and
  preservation, which experiments 10 to 10c already split partly into setup and shape.
- **S1 refuted:** most of the within-genus museum signal goes away once the species is fixed, so
  the species mix is a large part of what experiment 07 measured.

**Why these bars.** Same 0.50 and 0.80 scale as experiments 10 to 10c.

**One run.** No other group minimum, species cleaning or synonym merging on this question.

## 4. Threats to validity

| Objection | Answer |
|---|---|
| "GBIF species names are noisy" | Misidentified photos put some species mix back into a species cell, which pushes P1n_sp up toward P1n_gen. That biases toward S1 supported, so a supported S1 is weaker than it looks, and a refuted S1 is stronger |
| "10 groups is fewer than 07's 20" | Stated in section 1; the CIs carry it |
| "Photos with a species name aren't a random half" | True, and museums that name species may photograph differently. The parent genus cells use all photos, so S1 compares like with a broader set; section 5 reports the genus cells restricted to named photos too |
| "Two species cells in one genus aren't independent" | The bootstrap resamples genera |

## 5. Exploratory, labelled

- Parent genus cells using only photos with a species name.
- Plain balanced accuracies.
- Per species cell values.

## 6. Code checks

1. On synthetic data where the museum signal is carried only by species (each museum holds
   different species), K_sp comes out near 0; where it's carried by museum regardless of
   species, near 1.
2. Cell building gives the species and parent genus cells the rule describes on a small
   hand-made table.

## 7. Milestones

1. [x] Code checks pass.
2. [x] S0 decided (passes).
3. [x] S1 and S2 decided, results note 28, `research-integrity-check`.

## 8. Scope

Full photos only. No cutouts: the 09b single-view pool is too small at species level.

## 9. Freeze record and amendment log

| Date | What | Why |
|---|---|---|
| 2026-12-05 | **Cell count, before any probe**: 4806 photos in 07's analysis set, 2404 with a species name. Species with 2+ museums of 20+ specimen groups: 2. Of 10+: 14. Of 8+: 15. Of 5+: 22. The 10-group minimum in section 1 was set from these counts | Stated before results |
| 2026-12-05 | Pre-registration written | Before any species-level probe |
| 2026-12-05 | **Code checks done** (`tests/test_species_probe.py`, synthetic): cells follow the rule (2 museums of 10+ groups, parent genus cell larger, a museum dropping below 10 removes the cell); with the museum signal carried only by species and an uneven species mix per museum, K_sp < 0.3; carried by museum regardless of species, K_sp > 0.8; the genus bootstrap of a constant ratio is that constant. 96 tests pass. Code `src/vision/species_probe.py`, reusing `cell_p1n` unchanged | Before any probe |
| 2026-12-05 | **Result** (`results/logs/exp11_analyse.log`, `results/experiment_11/result.json` `6cad5ef5...082a4e`). **S0 passes**: 14 species cells in 14 genera. P1n species / parent genus: 0.884 / 0.926 (DINOv2), 0.980 / 0.980 (SigLIP 2). **S1 supported on both**: K_sp 0.955 [0.896, 0.997] and 1.000 [0.980, 1.019]. **S2 supported** | Pre-registered decision |
| 2026-12-05 | **Exploratory** (`results/logs/exp11_explore.log`): parent genus cells from named photos only give K_sp 0.965 [0.916, 0.997] and 0.990 [0.973, 1.000]. 13 of the 14 species cells compare FMNH with YPM, 1 NHMUK with USNM, so the result speaks mostly to that one museum pair. Lowest DINOv2 cell: Isotelus gigas, 0.535 against 0.862 for the genus | Scope of the result |
