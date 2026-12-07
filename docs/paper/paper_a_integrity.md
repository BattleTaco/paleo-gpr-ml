# Integrity check on the paper A draft (2026-12-06)

Run on `docs/paper/paper_a_radar_draft.md` as merged in 5112052, before any reviewer sees it.
Checklist: `.claude/skills/research-integrity-check`. Every number in the draft was checked against
its source table (T1, T1b, S-P1, the A9 curve CSVs, note 15). The fixes below are in the same
commit as this file.

| item | result | evidence |
|---|---|---|
| Pre-registered | PASS | every protocol change is in S3 with the commit that registered it; P1 is labelled post hoc in the text and in S3 |
| Controlled | PASS | mirror pairs vary only the sign of r; A5 removes sign, A6 changes only labels, A10 only the detector |
| Leak-free | PASS | every reported number is on the A9 geometry folds; section 10 reports the leak and what it changed |
| Uncertainty | PASS | 95% intervals on every estimate; P1 checks the 16-group bootstrap; the column-hit gap is described as "about 0.1, clearly above zero" because one group decides whether it clears 0.10 |
| Physics-grounded | PASS | F6 (gprMax against exact 1D, r 0.961 to 0.990) and the gate history in section 4.2 |
| Scoped | PASS after fix | the abstract said the finding holds "under 3D models of two commercial antennas"; the box slide held for one antenna of two (A7, 2 of 4 cells), so the abstract now says the lens survives and no detector boxes the top echo alone |
| Reproducible | PASS | code, configs and lock file are in the repo, with CI; data and code are archived on Zenodo (section 15) |
| Logged | PASS | note 15, the research log and the experiment_03 amendment log cover every result |
| Honest about negatives | PASS | the polarity hypothesis not holding is the headline; H1d and the A6 label dependence are in the abstract or the limitations |
| Voice | PASS | no em or en dashes; the overclaim scan found only time references ("first folds") and sourced statements |

Fixes made on this pass:

1. **Abstract, antennas** (Scoped, above).
2. **Related work.** "Hyperbola detection ... is well established", resting on one citation, became
   "has been applied ... at least since Pham and Lefèvre (2018)". "Most of that work trains and tests
   on one target class" became "the studies I found", since I hadn't surveyed the field.
3. **Section 9.** "That fits what other simulation-only GPR detectors report" had no citation. It
   now cites Kang et al. (2025): mAP@0.5 of 0.031 for a gprMax-only detector on a real site.
4. **Section 11.** "The learned detector does not show [the step at r = 0]" is true at column hit
   only. At IoU 0.5 it does drop across r = 0, which section 7 traces to box placement. The text
   now says both.
5. **Discussion.** "Locates the target's column 0.81 to 0.93 of the time" misread an AP as a rate.
   It now reads "column-hit AP at r = -0.2 is 0.81 to 0.93".

Closed on 2026-12-07: the data deposit is doi:10.5281/zenodo.24913603 and release v1.0-paper-a is
doi:10.5281/zenodo.24914376. The contact email was added to the author line on 2026-12-07; nothing in the author line is open. The Kang et al. numbers were checked later the same day against arXiv v3 Table 6
(0.031 ± 0.037 and 0.357 ± 0.089, 11 real test images), and the journal DOI was added.

## Draft provenance and review notes (moved from the draft on 2026-12-07, unchanged)

**Draft 1, 2026-12-06.** Built from the plan in `docs/paper/outline.md` (section 2). Every number
here comes from a table or note in this repository, and the source is named next to it. Nothing
in this draft is a new result. Places where I still owe something are marked **[TODO]**.

**Review against the outline and the integrity checklist (2026-12-06).** Every number checked
against T1, T1b, the S table, `transfer_curve_*_a9_geomclust.csv` and note 15 (A7, A8, A9): all
match. Changes in this pass: the abstract now carries the one-group caveat on the column-hit gap
(outline 6.1), section 12 says what the smallest sign-flip p means, the CC BY crop is marked as
changed, an ORCID TODO is added, and every reference has its title. Still open: the
Zenodo DOI and data deposit, and ORCID. (Since closed: data DOI 10.5281/zenodo.24913603, code DOI
10.5281/zenodo.24914376, and ORCID 0009-0009-6923-1062, added 2026-12-06. The two IEEE DOIs were resolved later the same day,
from IEEE Xplore and the Crossref record, and F6 was redrawn from the cached gate runs.)
