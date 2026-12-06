# Experiment 07, Setup or Content: Museums Compared on the Same Genus (pre-registered)

**Date**: 2026-12-04
**Status**: Pre-registration. Written before any photo for this experiment is downloaded. The only
thing I have looked at is GBIF record counts per genus and museum (section 3), which says nothing
about the photos or any embedding.
**Rule I hold myself to**: thresholds and analysis below are fixed now. Any change made after
seeing results is logged in section 9 with a date and reason, and reported with the results.

What I have already seen: experiments 04 to 06 (notes 16, 18, 19). The museum is readable from
the embedding within a class (P1 0.57 and 0.67), the class probe loses about 0.3 on an unseen
museum, and neither blanking the photo edges nor erasing the linear museum directions helped.
Erasure cost some class signal that transfers, which fits museums holding different fossils
within a class. This experiment tests that reading directly.

---

## 0. Purpose

Within a class, two museums can differ in two ways: how they photograph (setup) and what they
hold (content: genera, preservation, localities). Experiments 04 to 06 can't tell these apart.
Here I compare museums on **the same genus**. Matching the genus removes most of the content
difference, though not all of it (section 7). If the museum is still easy to read inside one
genus, setup (or content below genus level) carries it. If matching the genus takes most of the
museum signal away, the genus mix was carrying it.

---

## 1. Hypotheses and pre-registered decision rules

P1-style statistic as in experiment 04: museum predicted inside a group of photos, balanced
accuracy minus 1/k (k = museums in that group), averaged over groups. CI is a 95% percentile
bootstrap over specimen groups, 10,000 resamples, seed 2026.

| ID | Claim | Supported if | Refuted if |
|----|-------|--------------|------------|
| **M1** | The museum is readable inside a single genus | P1_genus >= **0.20**, CI excludes 0 | < 0.10 or CI includes 0 |
| **M2** | Matching the genus removes much of the museum signal | **P1_class - P1_genus >= 0.10**, paired CI excludes 0 | < 0.03 or CI includes 0 |
| **M3** | The class shortcut gap is there at genus level too | G_genus >= **0.05**, CI excludes 0 | < 0.02 or CI includes 0 |
| **M4** | Not one model's quirk | M1 and M3 point the same way on both backbones | they differ |

Between the bars is inconclusive, reported with the numbers. M1 to M3 are decided per backbone.

- **P1_genus**: museum predicted within each eligible genus (section 2), mean over genera.
- **P1_class**: museum predicted within each class, on **the same photos** (the genus-matched set
  pooled by class, so each class holds several genera in each museum's own mix), museums
  eligible per class by the same rule. Same photos and groups as P1_genus, so the difference is
  paired.
- **G_genus**: the experiment 04 gap with genus as the label. A_in is 5-fold cross validation
  over specimen groups; A_out is leave one museum out, scoring only genera also present in
  training. Every eligible genus is in at least two museums, so every held-out museum has
  scorable genera.

**Reading the outcomes.** M1 supported and M2 refuted: the museum is as readable inside one genus
as across a class, so the genus mix isn't what carries it; setup or within-genus content does.
M1 refuted and M2 supported: the museum signal was mostly which genera each museum holds. Both
supported: some of each. M3 says whether a probe for genus also suffers on an unseen museum.

Why these bars: 0.20 and 0.10 are experiment 04's P1 bars; 0.05 and 0.02 are its G bars. M2's
0.10 is half of P1's support bar: I'd call a drop that big a substantial share. Fixed before any
download.

---

## 2. Data

**Selection (from GBIF counts only, checked 2026-12-04).** Same query as the pilot: basis of
record FOSSIL_SPECIMEN, with a still image, licence CC0, the 15 pilot classes. Only the six
museums whose image servers delivered in the pilot (YPM, NHMUK, FMNH, USNM, MNHNL, LACM). A
(class, genus) is selected if at least two of those museums each have at least 50 such records.
That gives **72 genera in 12 classes, 154 museum-genus cells**. The full list is written by the
download script to `configs/gbif_genus_matched.yaml` before any image is fetched.

**Download.** 40 records per museum-genus cell (all of them if fewer), at seeded random offsets,
seed 7, one photo per specimen, same licence check, size cap and JPEG settings as the pilot.
Records already in the pilot manifest (same GBIF id) are skipped, so the two sets don't overlap.
About 6,200 photos, about 2.3 GB, into `data/raw/specimen_photos/gbif_genus/`.

**Same pipeline as the pilot, no retuning**:
1. Photo-type filter (`filter_photo_type.py`) as audited in experiment 04. No new audit: the
   filter is applied as is, and I report the kept share per museum. Limit stated in section 7.
2. Specimen groups at cosine 0.97 on DINOv2 (`specimen_groups.py`), exact copies removed.
3. Full-view embeddings, both backbones, each model's standard preprocessing (experiment 04),
   hashed before any probe.

**Eligibility.** A museum-genus cell counts if it has at least **20 specimen groups** after
filtering and grouping. A genus counts if it has at least 2 eligible cells. A museum is held out
in A_out if it has at least 50 photos across at least 3 eligible genera. If fewer than 20 genera
are eligible, the experiment is reported as underpowered and M1 to M4 are not decided.

---

## 3. What I looked at before writing this

GBIF occurrence counts per class, museum and genus (facet queries, no images). Saved with the
download config. Counts at the 30-record level are shown for context: 131 genera have at least
two of the six museums at 30 or more records. I picked 50 so cells have room to lose photos to
the filter and to grouping and still reach 20 groups.

---

## 4. Backbones and probe

DINOv2-large (`47b73ee`) and SigLIP 2 so400m (`e8e4872`), pooled output, L2-normalised. Logistic
regression (L2, C = 1.0, balanced class weights); kNN (k = 10, cosine) as a secondary check.
Fold seeds 0 to 4. Everything is experiment 04's.

---

## 5. Statistical analysis plan

- Bootstrap strata: museum for A_in and A_out; genus and museum for P1_genus; class and museum
  for P1_class. For the M2 difference, one draw of specimen-group weights within genus and
  museum is used for both statistics (genus and museum strata nest inside class and museum).
- Per-genus and per-museum tables reported, labelled exploratory.
- No pooling over backbones.

### Exploratory, labelled, not part of M1 to M4

- The experiment 06 eraser applied with genus in place of class.
- Museum within genus, split by class: are some groups (plants, brachiopods) more setup-bound?

---

## 6. Code checks before the real run

On synthetic data, recorded in section 9 before the probe sees the real vectors:

1. When the museum signal is planted only in the genus mix, P1_genus is near 0 and M2 is large.
2. When it is planted as a per-museum offset shared by all genera, P1_genus is close to P1_class.
3. The paired M2 CI is exactly zero when P1_class and P1_genus are computed on identical groups.

---

## 7. Threats to validity

| Objection | Answer |
|---|---|
| "Same genus is not same content" | Right: species, preservation and locality still differ. M1 is an upper bound on setup alone. A drop under M2 is a lower bound on what content carries |
| "The filter wasn't audited on these photos" | Same museums, same photo styles, same filter. Kept share per museum reported; a museum whose kept share is far below its pilot share is flagged |
| "Big museums dominate" | Cells are capped at 40 records, and P1 is a mean over genera |
| "Genus IDs on GBIF are sometimes wrong" | Noise lowers both P1s about equally and can't create M2 by itself |
| "Bars picked after experiment 06" | Same bars as experiment 04, fixed here before any download |

---

## 8. Milestones (gates, not dates)

1. [x] Download done, manifest frozen and hashed, kept counts per cell reported.
2. [x] Filter, groups, embeddings, hashes logged; eligibility counted (at least 20 genera).
3. [x] Code checks (section 6) pass.
4. [x] M1 to M4 decided, results note, `research-integrity-check` run.

---

## 9. Freeze record and amendment log

| Date | What | Why |
|---|---|---|
| 2026-12-04 | Pre-registration written | Before any photo was downloaded |
| 2026-12-04 | **Selection written before any image**: `configs/gbif_genus_matched.yaml` (SHA-256 `900a1987782ebc48731b650f254d56d7e595362437c11b05f091b16330f960d4`), 72 genera, 154 museum-genus cells, as section 2 says. By class: Rhynchonellata 25, Magnoliopsida 8, Polypodiopsida 8, Mammalia 7, Trilobita 6, Gastropoda 4, and 1 to 3 for six more; Echinoidea, Merostomata and Malacostraca have none. P1_genus is a plain mean over genera (section 1), so brachiopods carry about a third of it; the per-class split (section 5, exploratory) shows how much that matters | Before the download started |
| 2026-12-04 | **Clarifications before any photo is analysed.** (1) M4 "point the same way" is read as: the same M1 verdict and the same M3 verdict on both backbones; anything else is refuted. (2) Grouping uses `specimen_groups.py fixed`, which applies experiment 04's settled threshold of 0.97 with no new pair vote, as section 2 says (no retuning). (3) Genus is the selected cell genus (`cell_genus` in the manifest, from the GBIF genus key the record was drawn under), not the record's own genus text, which can differ by synonym | Wording in sections 1 and 2 left room; settled before the data exists |
| 2026-12-04 | **Code checks done** (section 6), `tests/test_genus_probe.py`, synthetic data: (1) museum signal only in the genus mix gives P1_genus under 0.08 and M2 above 0.15; (2) a per-museum offset shared by all genera gives P1_genus above 0.3 and M2 within 0.06 of 0; (3) with one genus per class, the M2 difference and its CI are exactly 0; plus eligibility and verdict rules. `src/vision/genus_probe.py` | Before any real embedding exists |
| 2026-12-04 | **Download done, manifest frozen**: `data/raw/specimen_photos/gbif_genus/manifest.csv`, SHA-256 `48ffe85434b38b1b6d6ad59d132da965f1b092670b2b965874c236829d95cfb1`, 4926 photos (1.9 GB), all 72 genera, 138 of the 154 cells got at least one photo, 117 got the full 40, 16 got fewer than 20. By museum: YPM 2552, FMNH 1080, USNM 583, NHMUK 391, MNHNL 240, LACM 80. Fewer than the planned 6,200 because some image servers stopped delivering for some cells (the download stops a cell after 6 failures in a row), which section 2 allowed for; the eligibility rule handles short cells. Log `results/logs/exp07_download.log` | Before the filter, grouping or any embedding |
| 2026-12-04 | **Filter, groups, embeddings, eligibility.** Filter kept 4847 of 4926 (dropped 79: YPM 45, FMNH 21, NHMUK 11, USNM 2). Kept share per museum here vs pilot: YPM 0.982 vs 0.991, FMNH 0.981 vs 0.992, USNM 0.997 vs 1.000, NHMUK 0.972 vs 0.701, MNHNL 1.000 vs 0.996, LACM 1.000 vs 0.966; none far below its pilot share, so no museum is flagged (section 7). Groups at 0.97: 4775 groups, none spanning two museums or two classes; 41 exact copies removed, 4806 photos to the probe. Embeddings `_emb/dinov2_full_probe.npz` SHA-256 `be8d9a21541373bbcd93eb82ccdd2496ec15c9e89cca787a73745e3b0e4b16e7`, `_emb/siglip2_full_probe.npz` SHA-256 `c9b16e6373a927e8d5c8645012d96c236cdc350bda0e5fbb90f087454ad0b163`, both pass `check`. **Eligible: 47 genera (of 72), 97 cells, 3757 photos**, so the experiment is powered (at least 20). Rhynchonellata is 18 of the 47 genera, Magnoliopsida 8, Trilobita 6, the rest 1 to 3 each. Log `results/logs/exp07_pipeline.log` | Before any probe |
| 2026-12-04 | **Result** (`results/experiment_07/`, log `results/logs/exp07_probe.log`). DINOv2: M1 P1_genus 0.436 [0.428, 0.444] supported; M2 P1_class 0.529, difference 0.093 [0.081, 0.104] inconclusive; M3 A_in 0.587, A_out 0.234, G_genus 0.353 [0.339, 0.366] supported. SigLIP 2: M1 0.491 [0.487, 0.495] supported; M2 P1_class 0.589, difference 0.098 [0.091, 0.104] inconclusive; M3 A_in 0.557, A_out 0.142, G_genus 0.415 [0.402, 0.428] supported. M4 supported. Held out in A_out: FMNH, MNHNL, NHMUK, USNM, YPM (LACM has fewer than 3 eligible genera) | Decided by the section 1 rules, no change |
| 2026-12-04 | **Exploratory, added after seeing M2: the M2 gap is a ceiling effect.** Excess over 1/k can reach at most 1 - 1/k. 44 of the 47 genus cells hold 2 museums (ceiling 0.5), while class cells hold 2 to 5 (ceiling up to 0.8). Rescaled by each cell's ceiling, museum within genus is 0.855 (DINOv2) and 0.963 (SigLIP 2), within class 0.853 and 0.958; plain balanced accuracy 0.925 vs 0.915 and 0.981 vs 0.976. So the 0.09 difference comes from k, not from matching the genus. I should have caught this when writing M2: P1 compares fine within one experiment's cells of equal k, not across cells of different k. The pre-registered M2 verdict stays inconclusive as decided; the reading in the results note leans on this check and says so. `python -m src.vision.genus_probe --data-dir ... --explore-normalised`, output `results/experiment_07/explore_normalised.json`, no refitting | Found while reading the per-cell numbers; flagged as post hoc |
| 2026-12-04 | **Code review fixes, M3 and two intervals recomputed** (review of PR #6). Two places where `genus_probe.py` didn't do what sections 1, 2 and 5 say. (1) A_out trained only on the held-out museums' photos, so LACM (in the analysis set, not held out) was missing from training and 80 YPM photos of two genera held only by YPM and LACM (*Plecia*, *Turritella*) couldn't be scored, against section 1's "every held-out museum has scorable genera". Now A_out trains on every analysis photo outside the held-out museum and scores only the held-out museums; all 3677 held-out photos are scored. (2) Every interval used genus by museum bootstrap strata. Section 5 asks for museum strata for A_in and A_out and class by museum for P1_class; genus by museum stays for P1_genus and the paired M2 difference. Separate generators, same seed, so M1 and M2 are unchanged to the last digit. New M3: DINOv2 A_in 0.587, A_out 0.241, G_genus 0.346 [0.332, 0.360]; SigLIP 2 A_in 0.557, A_out 0.149, G_genus 0.408 [0.394, 0.422]; both still supported, M4 still supported. P1_class intervals move in the fourth decimal. Regression test `test_museum_not_held_out_still_trains_a_out`. First-run outputs kept outside the repo; log `results/logs/exp07_probe_v2.log` | Code didn't match the pre-registration; fixing it is not a change of plan, and no verdict moved |
| 2026-12-04 | **Exploratory, added after review**: the class gap on the same photos and held-out museums (`G_class_same_photos` in the result JSONs), so the genus gap can be compared without changing data. DINOv2 0.247 vs G_genus 0.346, SigLIP 2 0.287 vs 0.408. Point estimates only, no interval, and chance differs (0.100 for 10 classes vs 0.021 for 47 genera) | The note had compared G_genus with experiment 04's class gap on a different dataset |
