# Experiment 12, Locality-Matched Probe: Does the Museum Signal Survive Inside One Species From One State? (pre-registered)

**Date**: 2026-12-06
**Status**: Pre-registration. Written before any locality-level probe has run. Only the locality
fields have been fetched and the eligible cells counted (section 9).
**Rule I hold myself to**: thresholds and analysis below are fixed now. Any change made after
seeing results is logged in section 9 with a date and reason, and reported with the results.

## 0. What I already know

- Experiment 11: inside one species, frozen embeddings name the museum as well as inside the
  genus (K_sp 0.96 DINOv2, 1.00 SigLIP 2). 13 of the 14 species cells compare FMNH with YPM.
- So it isn't the species mix. What's left is the setup (photography) and what each museum's
  specimens of a species look like: preparation, completeness, matrix and preservation. The
  last two follow from where the fossil was collected.

This experiment fixes the place too. If the museum is still named inside one species from one
state, the signal isn't where (at state level) each museum collected; it's preparation,
photography, or locality finer than a state.

## 1. Locality and cells

- **Locality fields**: GBIF occurrence records (metadata only), fetched for every photo in
  experiment 11's parent genus cells (1075 occurrences, `src/vision/gbif_locality.py`, cached
  raw in `_locality/raw/`). No other photos have a locality, so the pool is experiment 11's.
- **Locality key**: country and state, lower case, punctuation removed. A photo missing either
  has no locality and is left out of locality cells. County was the first choice (key also drops
  a trailing "county", "co." or "parish"); it leaves only 2 cells at the fold floor, so state is
  the level, set from the counts before any probe (section 9). Coordinates and formation are too
  patchy across the two museums to use.
- **Locality cell**: one species in one state with at least 2 museums that each have **5 or
  more specimen groups** there. 5 is the floor: the probe's StratifiedGroupKFold has 5 folds.
- **Parent species cell**: for each locality cell, the same species and the same museums at
  every locality (photos with no locality included).

## 2. Probe and measures

- Experiment 07's museum probe, unchanged (`cell_p1n`): logistic regression, C = 1, balanced
  classes, StratifiedGroupKFold over specimen groups, 07's fold seeds, P1n normalised by the
  number of museums.
- **P1n_loc**: mean over locality cells. **P1n_sp**: mean over their parent species cells
  (paired, a species with two locality cells counts once per cell).
- **K_loc** = P1n_loc / P1n_sp. 95% percentile bootstrap, 10,000 resamples, seed 2026,
  resampling **genera**.
- Both backbones: DINOv2-large `47b73ee`, SigLIP 2 so400m `e8e4872`.

## 3. Hypotheses and decision rules

| ID | Claim | Supported if | Refuted if |
|----|-------|--------------|------------|
| **L0** | Guard: enough cells | >= **8** locality cells | fewer: L1 and L2 not decided |
| **L1** | The museum signal isn't where each museum collected | K_loc >= **0.80**, CI lower bound > 0.50 | K_loc < 0.50 |
| **L2** | Not one model's quirk | L1 gets the same verdict on both backbones | it differs |

Results between the bars are inconclusive and reported with their numbers.

**How each outcome reads, written now:**

- **L1 supported:** inside one species from one state the museum is named about as well as
  across the whole species. State-level locality explains little; what's left is preparation,
  photography, or finer locality.
- **L1 refuted:** fixing the place removes most of it, so the within-species museum signal is
  largely where each museum collected.

**Why these bars.** Same 0.50 and 0.80 scale as experiments 10 to 11. L0 is 8, not 10, because
cells will be fewer than in experiment 11; it was written before counting and isn't changed
after (section 9).

**One run.** No other locality level, group minimum or name cleaning on this question.

## 4. Threats to validity

| Objection | Answer |
|---|---|
| "A state is big; two quarries in one state differ" | True. A supported L1 then still allows sub-state locality (formation, quarry, bed). The claim is state level only |
| "Fewer groups per museum than experiment 11" | Stated in section 1; the CIs carry it |
| "Museums record states differently" | The key is normalised; section 9 reports the raw forms that merge |
| "Photos with a locality aren't a random subset" | The parent species cells include photos with no locality, so section 5 also reports them restricted to photos with one |
| "Misread or wrong localities" | Like wrong species names, they put locality mix back into a cell and push K_loc up, toward L1 supported |

## 5. Exploratory, labelled

- Parent species cells using only photos with a state locality.
- Per cell values.

## 6. Code checks

1. The locality key merges "Butler County" and "Butler", and is empty when a field is missing
   (county and state levels).
2. Cell building follows the rule on a small hand-made table.
3. On synthetic data where the museum signal is carried only by locality (each museum collected
   mostly at its own locality), K_loc comes out near 0; where it's carried by museum regardless
   of locality, near 1.

## 7. Milestones

1. [x] Code checks pass.
2. [x] L0 decided (fails, 7 cells against 8).
3. [x] L1 and L2 not decided (L0 failed); numbers in results note 29, `research-integrity-check`.

## 8. Scope

Full photos only, experiment 11's pool, state level.

## 9. Freeze record and amendment log

| Date | What | Why |
|---|---|---|
| 2026-12-06 | **Locality fetch**: GBIF occurrence API, 1075 records (every photo in experiment 11's parent genus cells), 12 MB raw JSON in `_locality/raw/`, fields in `_locality/locality.csv` `d971a780...b74a59` (`results/logs/exp12_fetch.log`). Fill rates: FMNH state 97%, county 72%, no coordinates; YPM state 90%, county 79%, coordinates 96%; formation about 40% and 58%. So only state and county are shared | Before any probe |
| 2026-12-06 | **Cell count, before any probe** (`results/logs/exp12_count.log`). Locality cells with 2 museums of N+ groups: county level, N 10: 0, N 8: 1, N 5: 2, N 3: 7. State level, N 10: 0, N 8: 2, N 5: 7, N 3: 15. All FMNH against YPM. The probe has 5 folds, so N below 5 can't be run. **County can't be tested (2 cells). State is made the level, N = 5.** That gives 7 cells, below the L0 bar of 8 written before counting. I keep L0 at 8 rather than move it to fit, so **L0 fails and L1 and L2 are not decided**. The analysis still runs as written and its numbers are reported as not decided | Counts only; no probe run |
| 2026-12-06 | State names merged by normalisation: "New York?" with "New York", "Wisconsin?" with "Wisconsin". Uncertain localities count as that state | Stated before results |
| 2026-12-06 | Pre-registration written, with the level and N above | Before any locality-level probe |
| 2026-12-06 | **Code checks done** (`tests/test_locality_probe.py`, synthetic): the key merges "Butler County", "Butler" and "Kankakee Co." forms and is empty when a field is missing; cells follow the rule (a museum dropping below N removes a cell, a species with no locality has none); with the museum signal carried only by locality and each museum collecting mostly at its own, K_loc < 0.3; carried by museum regardless of locality, K_loc > 0.8. Code `src/vision/locality_probe.py`, reusing `cell_p1n` and experiment 11's genus bootstrap unchanged | Before any probe |
| 2026-12-06 | **Result** (`results/logs/exp12_analyse.log`, `results/experiment_12/result.json` `346d17e8...83ff1b`). **L0 fails**: 7 state-level cells in 7 genera, all FMNH against YPM (Ohio 4, Indiana 2, New York 1). L1 and L2 not decided. The numbers, reported as not decided: P1n locality / parent species 0.918 / 0.914 (DINOv2), 1.000 / 0.989 (SigLIP 2); K_loc 1.004 [0.934, 1.065] and 1.011 [1.000, 1.034] | Pre-registered guard |
| 2026-12-06 | **Exploratory** (`results/logs/exp12_explore.log`, `explore_located.json` `ff7031cf...15f39a`): parent species cells from photos with a state only give K_loc 1.008 [0.943, 1.062] and 1.011 [1.000, 1.034]. Lowest DINOv2 cell: Orthis subquadrata in Ohio, 0.764 against 0.923 | Labelled exploratory |
