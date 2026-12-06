# Experiment 12 results: same species, same state, still the museum (not decided)

**Date**: 2026-12-06
**Pre-registration**: `docs/experiments/experiment_12_locality_matched_probe.md` (level and group
minimum set from cell counts, before any probe)
**Code**: `src/vision/gbif_locality.py` (fetch), `src/vision/locality_probe.py`, output in
`results/experiment_12/`, logs `results/logs/exp12_*.log`

## Question

Experiment 11 showed the museum is named inside one species. What's left is how each museum's
specimens look and how they're photographed. Part of how they look comes from where they were
collected (matrix, preservation). If I fix the place as well, does the museum signal go?

## What GBIF has

I fetched the occurrence records for all 1075 photos in experiment 11's genus cells (metadata
only, 12 MB). FMNH gives state for 97% and county for 72%, and no coordinates. YPM gives state
for 90%, county for 79%, coordinates for 96%. Formation is there for under 60% of either. So
state and county are the only fields both museums share.

## The guard failed

The probe has 5 folds, so each museum needs 5 specimen groups in a cell. At county level that
leaves 2 cells, so county can't be tested. At state level it leaves 7, one short of the bar of
8 I wrote before counting. I kept the bar where it was. **L0 fails, so L1 and L2 are not
decided.**

## The numbers anyway, not decided

| | DINOv2 | SigLIP 2 |
|---|---|---|
| Museum signal inside one species from one state (P1n) | 0.92 | 1.00 |
| Same species and museums, every state (P1n) | 0.91 | 0.99 |
| K_loc, state / species (bar 0.80) | 1.00 [0.93, 1.07] | 1.01 [1.00, 1.03] |

All 7 cells are FMNH against YPM: 4 in Ohio, 2 in Indiana, 1 in New York. In every one, fixing
the state doesn't lower the museum signal on average. SigLIP 2 names the museum perfectly in
all 7. The lowest DINOv2 cell is *Orthis subquadrata* in Ohio, 0.76 against 0.92. Restricting
the species cells to photos with a state (exploratory) gives the same 1.01 and 1.01.

## How I read it

With 7 cells, one museum pair, and a state as the place, this can't carry a claim. It points
the same way as experiments 07 and 11, though. Inside one genus, one species, and now one
species from one state, two museums' photos stay separable at about the same level. If where
the fossils came from were doing the work, the state cells should have dropped, and they
didn't.

A state is big. Two quarries in Ohio can differ in matrix and preservation, so this doesn't
rule out locality finer than a state. Formation would be the next level down, and the data
doesn't support that test.

## Limits

- **L0 failed.** Nothing here is a supported or refuted hypothesis.
- **7 cells, one museum pair, 3 states.**
- **State level only.** County was infeasible.
- **5 groups per museum**, the fold floor, half of experiment 11's 10.
- **Uncertain localities merged:** "New York?" and "Wisconsin?" count as those states.

## What next

The content questions now have little room left at this level. The two things the photo data
can still separate are setup and the specimen itself. A species-level cutout test would split
them, but the single-view pool is too small there now. I'd stop adding content controls here
and write up 07 to 12 as they stand.

## `research-integrity-check`

| # | Item | Verdict | Evidence |
|---|---|---|---|
| 1 | Pre-registered | PASS | Rules fixed before any probe; the level change and N = 5 are logged with the counts; L0 kept at the bar written before counting, and failed |
| 2 | Controlled | PASS | Same probe, photos and museums; only the cell (species at one state vs every state) changes |
| 3 | Leak-free | PASS | Experiment 07's group folds, unchanged |
| 4 | Uncertainty | PASS | 5 fold seeds, bootstrap over genera, 10,000 resamples; the guard failure and the small N are stated first |
| 5 | Physics-grounded | N-A | No synthetic GPR data |
| 6 | Scoped | PASS | Not decided; state level, FMNH and YPM only, full photos |
| 7 | Reproducible | PASS | Raw GBIF records cached, locality.csv and results hashed, 99 tests pass |
| 8 | Logged | PASS | Pre-registration section 9, this note, logs |
| 9 | Honest about negatives | PASS | The guard failure leads the note; the numbers are labelled not decided |
| 10 | Voice | PASS | No em dashes or "--" |

All items pass. For the paper it's a footnote to experiment 11 at most: "a state-level version
was not decidable (7 cells); its numbers point the same way."
