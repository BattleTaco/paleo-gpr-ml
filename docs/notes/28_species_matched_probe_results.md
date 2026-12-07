# Experiment 11 results: fixing the species doesn't remove the museum

**Date**: 2026-12-05
**Pre-registration**: `docs/experiments/experiment_11_species_matched_probe.md` (written after
counting eligible species cells, before any species-level probe)
**Code**: `src/vision/species_probe.py`, output in `results/experiment_11/`, logs
`results/logs/exp11_*.log`

## Question

Inside one genus, museums hold different species. Is experiment 07's within-genus museum signal
just the species mix? Here the probe works inside one species at a time, and I compare it with the
same genus.

## Result

14 species cells (2 museums of 10+ specimen groups each), each in its own genus. Experiment 07's
20-group rule left only 2, so the minimum is 10, set from the count before any probe.

| | DINOv2 | SigLIP 2 |
|---|---|---|
| Museum signal inside one species (P1n) | 0.88 | 0.98 |
| Same museums, whole genus (P1n) | 0.93 | 0.98 |
| **K_sp**, species / genus (bar 0.80) | **0.95** [0.90, 1.00] | **1.00** [0.98, 1.02] |

- **S0 passes**: 14 cells, bar 10.
- **S1 supported on both backbones.** Fixing the species keeps 96 to 100% of the museum signal.
  The species mix explains almost none of it.
- **S2 supported.** Same verdict on both.
- Using only photos with a species name in the genus cells (exploratory) changes nothing: 0.97
  and 0.99.

## Scope: this is mostly FMNH against YPM

13 of the 14 species cells compare FMNH with YPM, and one compares NHMUK with USNM. These are
Paleozoic brachiopods and trilobites (Orthis, Atrypa, Isotelus and others) that both museums hold
in numbers. So the claim is: for FMNH and YPM, a frozen embedding names the museum inside one
species almost as well as inside the genus. It doesn't speak for every museum pair.

One cell stands out on DINOv2: *Isotelus gigas* drops from 0.86 (genus) to 0.54 (species). SigLIP
2 still names it perfectly. One cell out of 14, on one backbone, so I'm noting it, not reading it.

## Where this leaves the museum signal

The candidates experiments 07 to 11 have now tested:

| Candidate | Test | What's left after it |
|---|---|---|
| Genus mix | 07 (inside one genus) | 0.93 / 0.98 balanced accuracy |
| Background and setup | 10 (cutout) | 83 to 86% |
| Fine mask edges | 10b (smoothing) | 93 to 96% of the outline's share |
| SAM's box deciding the extent | 10c (box-free) | inconclusive; 100% without the rock close-ups (post hoc) |
| Species mix | 11 (inside one species) | 96 to 100% |

What none of these remove: the setup (which carries the signal alone, experiment 10's M2), and
what the fossil itself looks like as each museum holds it (preparation, completeness, matrix,
locality, preservation). The species result narrows "collection content" down: it isn't which
species a museum holds, it's what that museum's specimens of a species look like and how they're
photographed.

## Limits

- **14 cells, 13 of them one museum pair.**
- **10 specimen groups per museum**, half of experiment 07's 20.
- **GBIF species names aren't checked.** Misidentification pushes toward S1 supported
  (pre-registration section 4), so the support is a little weaker than the number.
- **Full photos only**, so this doesn't split setup from specimen. It removes one content
  explanation; it doesn't add a setup one.

## What next

- **Same species, same locality:** if GBIF has locality for both FMNH and YPM specimens of these
  species, fixing the locality too would separate preservation from preparation and photography.
- **Cutouts inside one species** would split setup from specimen at species level, but the
  single-view pool is too small there now.

## `research-integrity-check`

| # | Item | Verdict | Evidence |
|---|---|---|---|
| 1 | Pre-registered | PASS | Rules fixed in section 3 before any probe; the 10-group minimum was set from cell counts, logged with them |
| 2 | Controlled | PASS | Same probe, photos and museums; only the cell (species vs genus) changes |
| 3 | Leak-free | PASS | Experiment 07's group folds, unchanged |
| 4 | Uncertainty | PASS | 5 fold seeds, bootstrap over genera, 10,000 resamples; 14 cells and one dominant museum pair stated |
| 5 | Physics-grounded | N-A | No synthetic GPR data |
| 6 | Scoped | PASS | Claim limited to FMNH and YPM mostly, full photos, frozen embeddings |
| 7 | Reproducible | PASS | Seeds in code, result hashed, 96 tests pass |
| 8 | Logged | PASS | Pre-registration section 9, this note, logs |
| 9 | Honest about negatives | PASS | The bias direction of noisy species names and the Isotelus cell are reported |
| 10 | Voice | PASS | No em dashes or "--" |

All items pass. It belongs in the museum-photo part of the paper, as the test that rules out the
species mix, with its museum-pair scope next to it.

**Correction, 2026-12-07.** The DINOv2 K_sp was printed as 0.96; result.json has 0.9549, which
rounds to 0.95 (the experiment 11 log already says 0.955). Found in the pre-submission review. S1
stays supported: the bar is 0.80.
