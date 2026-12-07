# Integrity record for the paper B draft

Moved out of `paper_b_photos_draft.md` on 2026-12-07 so the draft reads as a submission. Nothing here was changed in the move.

## Provenance and review notes

**Draft 1, 2026-12-06.** Paper B of two (decision in `docs/paper/outline.md`, 1.1). Built from
`museum_photos_section.md`, which passed its integrity check, plus the outline's section 3. Every
number comes from a pre-registered experiment's results note, named next to it. Nothing here is a
new result. Places where I still owe something are marked **[TODO]**.

**Pre-submission review (2026-12-07).** Every T1 and T2 value checked against its result JSON
(experiments 04, 07, 10, 10b, 11, 12). Two were misrounded and are fixed here and in notes 25 and
28: SigLIP 2 background-only upper bound 1.03 to 1.02, and DINOv2 species K_sp 0.96 to 0.95. No
verdict changes.

## Figure and table status (at the move)

| Item | File | Status |
|---|---|---|
| T1 | table in 5.1 | done |
| T2 | table in 5.2 | done |
| F1 | `results/figures/museum_photo_summary.png` | done |
| F2 | `results/figures/exp10_cutout_retained.png`, `exp10b_outline_retained.png` | supporting, done |
| F3 | `results/figures/paperb_f3_same_genus.png`: *Triarthrus*, FMNH and YPM, four specimens each, full photo, cutout and outline | done; selection rule fixed in `src/vision/plot_example_panel.py` before drawing (FMNH and YPM; the genus with the largest smaller-museum count; screen-ok photos; one per specimen group; seed 2026) |
| S1 | Screen sensitivity, `explore_screen_sensitivity.json` | done |

## `research-integrity-check` on this draft (2026-12-06)

| # | Item | Verdict | Evidence |
|---|---|---|---|
| 1 | Pre-registered | PASS | Every row in T1 and T2 is a registered measure or marked exploratory or post hoc; verdicts are the registered ones, failed and inconclusive ones included |
| 2 | Controlled | PASS | Each ratio changes one thing (view, or cell level) on the same photos and cells |
| 3 | Leak-free | PASS | Specimen-group folds in every probe; the duplicate-file issue and its fix are in section 3 |
| 4 | Uncertainty | PASS | 95% CIs on every registered number; the one row without a CI is marked exploratory |
| 5 | Physics-grounded | N-A | No synthetic data |
| 6 | Scoped | PASS | Species claim scoped to FMNH and YPM in the abstract and section 6; cause of shape not claimed; frozen models only |
| 7 | Reproducible | PASS, one item open | Notes, hashed result JSONs and the lock file; code archived (doi:10.5281/zenodo.24914376); GBIF derived dataset registered (doi:10.15468/dd.b7rfce); a paper B release tag is TODO |
| 8 | Logged | PASS | Notes 14 to 29 and each pre-registration's log |
| 9 | Honest about negatives | PASS | Section 5.3 and the verdict column |
| 10 | Voice | PASS | First person, no em dashes or "--" |

Fixed in this pass: the abstract said "nine" experiments (it's thirteen, 04 to 12 with 08b, 09b, 10b
and 10c) and didn't scope the species claim to FMNH and YPM; the 08 attribute list was wrong; M1's
wording now matches its registration. Numbers checked against notes 14, 16, 20, 25 and the section
draft's tables.
