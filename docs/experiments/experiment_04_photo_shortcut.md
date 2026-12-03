# Experiment 04, Museum Shortcut in Fossil Photo Embeddings (pre-registered)

**Date**: 2026-12-03
**Status**: Pre-registration. Written before any probe has run on the GBIF pilot.
**Data**: GBIF pilot from `docs/notes/14_gbif_pilot_pipeline.md` (15 classes x 250, CC0).
**Rule I hold myself to**: thresholds and analysis below are fixed now. Any change made after
seeing results is logged in section 10 with a date and reason, and reported with the results.

What I have seen so far, stated so nobody has to take my word for it: one kNN run on a 60-photo
test set (4 photos per class). Those numbers (class accuracy 0.12, museum accuracy 0.45) are noise
at that size and did not inform any threshold here.

---

## 0. Purpose

Find out whether a frozen foundation model, looking at museum photos of fossils, picks up the
fossil or the museum that took the photo. Each museum photographs in its own way (Yale on black
glass beads, USNM on grey with a colour chart, NHMUK on white). If class and museum are tangled
in the data, a classifier can score well by recognising the photo setup.

This is the photo-side twin of the GPR question in experiment 03. There the shift is simulated
versus real and the cause I test is polarity. Here the shift is one museum versus another and the
cause I test is background and photo setup. Same method: measure the gap, test a named cause with
a controlled change, report what happens either way.

Scope: I am measuring a domain shift in museum photos. Nothing here says how well anything works
on field photos or on my own photos. Section 8 adds my own photos as a small descriptive anchor,
nothing more.

---

## 1. Hypotheses and pre-registered decision rules

All accuracies are **balanced accuracy** (mean per-class recall) so class imbalance after
filtering does not inflate them. "CI" is a 95% bootstrap CI, 10,000 resamples, resampling
specimen groups (section 3.3), not single photos.

| ID | Claim | Supported if | Refuted if |
|----|-------|--------------|------------|
| **P1** | Museum style is in the embedding | museum is predictable **within a single class** above chance: mean over eligible classes of (balanced acc minus 1/k) >= **0.20**, CI excludes 0 | excess over chance < 0.10 or CI includes 0 |
| **P2** | The class classifier uses it | shortcut gap G = A_in - A_out >= **0.05**, CI excludes 0 | G < 0.02 or CI includes 0 |
| **P3** | Background is a cause | on cutouts, G drops by >= **0.03** (CI of the drop excludes 0) AND A_out(cutout) >= A_out(full) - 0.02 | drop < 0.01, CI includes 0, or cutouts lower A_out by more than 0.02 |
| **P4** | Not one model's quirk | P2's direction (G > 0) holds for both backbones in section 5 | the backbones disagree in sign |

Results between the "supported" and "refuted" bars are reported as inconclusive, with the numbers.

Why these bars: 0.05 is the smallest gap I would call worth a paragraph in a paper. 0.20 above
chance for P1 means museum style is plainly there, not a trace. I picked them before looking and
have no data to tune them on.

Every outcome is reportable. If P2 is refuted, frozen embeddings hold up across museums for
class-level ID, and that is useful to know before I build on them.

---

## 2. Definitions

- **A_in**: class balanced accuracy, 5-fold cross validation, folds made over specimen groups,
  all museums mixed. Train and test share museums.
- **A_out**: class balanced accuracy, leave-one-museum-out. For each eligible museum: train on
  all other museums, test on that museum, score only the classes that also appear in training.
  A_out is the photo-weighted mean over held-out museums. I also report each museum.
- **Eligible museum** (held out in A_out): at least 50 kept photos across at least 3 classes.
- **Eligible class** (for P1): at least 2 museums with at least 20 kept photos each; museum
  prediction runs on those museums only, k = number of them, chance = 1/k.
- **G** = A_in - A_out, computed on the same set of photos (the photos of eligible museums).

The probe is a linear classifier (logistic regression, L2, C = 1.0, balanced class weights) on
frozen, L2-normalised embeddings. I fix C now rather than tune it, because tuning per split would
add a researcher degree of freedom for little gain. The kNN probe already in
`embed_specimens.py` (k = 10, cosine) is reported as a secondary check.

### Baselines reported next to every number

- **Chance**: 1 / number of classes scored.
- **Museum-only**: predict class from museum identity alone (the most common class of that museum
  in training). This shows how much class information the museum label carries by itself, which
  is the ceiling on how far a pure shortcut could get in A_in.

---

## 3. Data

### 3.1 Freeze

The pilot is downloading as I write this. When it finishes I record the SHA-256 of `manifest.csv`
and the photo count per class and museum in section 10, before any probe runs. The analysis uses
that manifest only. GBIF and museum servers change, so a rerun of the downloader is not expected
to give the same photos, and the frozen manifest is the dataset of record.

### 3.2 Photo filter gate (must pass before any probe)

`filter_photo_type.py` decides which photos are specimens. Its label threshold came from 14 test
photos, so I audit it first:

- Draw 300 photos at random (seed 7), stratified by class, from the full manifest.
- I label each by hand as specimen / specimen with label / ledger / label / other, blind to the
  filter's output (a small script shows me the photo only).
- **Gate**: among photos the filter keeps, at least 95% are specimen or specimen with label
  (precision), and the filter keeps at least 90% of the hand-labelled specimens (recall).
- If the gate fails, I may change prompts or the threshold once, using the audit set, then
  re-audit on a fresh 150 photos (seed 8). That change is logged. No second round of tuning.

### 3.3 Specimen groups and near-duplicates

The same physical specimen can show up under two GBIF records (part and counterpart, a cast, a
re-catalogued lot). Those must never fall on both sides of a split.

- Group = same institution + catalog number, merged with any photos whose full-view DINOv2
  embeddings have cosine similarity >= 0.95 (connected components).
- Before freezing 0.95 I look at 30 pairs just above and 30 just below it and log what they are.
  If 0.95 is clearly wrong (for example, most pairs above it are different specimens), I move it
  once, log it, and do not move it again.
- All splits and the bootstrap resample whole groups.

### 3.4 Mask gate (only for P3)

P3 depends on cutouts being specimen and not background.

- I hand-draw masks for 50 random kept photos (seed 9) and compute IoU with the SAM 2 masks
  from `segment_specimens.py` (Grounding DINO box prompt).
- **Gate**: median IoU >= 0.80.
- If the gate fails, P3 is reported as "not testable with the current masks", not as refuted.

---

## 4. Views

- **full**: the photo as downloaded.
- **cutout**: SAM 2 mask applied, everything else set to white.

Only one variable changes between views: the pixels outside the mask. Same photos, same splits,
same probe, same seed.

Known limit, stated up front: the cutout removes the background but keeps the lighting, camera
colour, resolution and JPEG settings, which also differ by museum. So P3 tests "background", not
"everything about the photo setup". If G stays large on cutouts, that points at those remaining
factors, and I will say so rather than call it a mystery.

---

## 5. Backbones

1. **DINOv2-large** (`facebook/dinov2-large`, pooler output, 1024-d). Self-supervised on images.
2. **SigLIP 2** (`google/siglip2-so400m-patch14-384`, image features). Trained on image and text.

Two training styles, so a shortcut finding is not just one model's quirk (P4). Model revisions
are pinned to the Hugging Face commit hash, recorded in section 10 at freeze.

---

## 6. Statistical analysis plan

- Bootstrap over specimen groups, 10,000 resamples, for every accuracy and every difference.
  For A_out the resampling happens within each held-out museum, then the museum results are
  combined with the same weights as the point estimate.
- The probe is deterministic given the data, so seeds matter only for the 5-fold split in A_in. I
  run 5 fold seeds and report the mean, and the bootstrap runs on the pooled predictions.
- Four hypotheses, so I report them all and do not pick the best. No correction for multiple
  tests on P1 to P4 because each has its own pre-set bar, but the per-museum and per-class tables
  are labelled exploratory.
- Effect sizes are reported with every CI. No "state of the art" language.

### Exploratory, clearly labelled, not part of P1 to P4

- t-SNE or UMAP coloured by class and by museum, as a figure only.
- Which classes have the biggest gap.
- Continued self-supervised pretraining on unlabelled GBIF fossil photos, and whether it changes
  G. This would need its own pre-registration before it becomes a claim.

---

## 7. Threats to validity, and where the design answers them

| Objection | Answer |
|---|---|
| "Class and museum are confounded, so the gap is just a different class mix" | A_out scores only classes present in training, uses balanced accuracy, and the museum-only baseline shows how much the class mix alone explains |
| "Duplicates inflate A_in" | Specimen groups with near-duplicate merging, section 3.3 |
| "Ledger pages and labels are doing the work" | Filter gate, section 3.2, measured on a hand-labelled audit |
| "Bad masks make cutouts look worse for no real reason" | Mask gate, section 3.4. The A_out guard in P3 catches a cutout that just destroys information |
| "One backbone" | Two backbones, section 5, P4 |
| "Thresholds picked after the fact" | This document, plus the amendment log |
| "GBIF identifications are wrong sometimes" | Label noise lowers both A_in and A_out about equally and cannot create a gap by itself. I report the number of embedding outliers per class as a rough noise check |
| "Small museums give noisy A_out" | Eligibility floor of 50 photos, per-museum table, bootstrap |

---

## 8. Reality anchor: my own photos (descriptive only)

When my own specimen photos are in `data/raw/specimen_photos/`, I label a test set by hand and
report class balanced accuracy for the probe trained on all GBIF museums, full and cutout. N will
be small and the classes may not match the 15 here, so this is per-photo descriptive reporting,
no hypothesis test. It shows how far museum-to-my-camera is from museum-to-museum.

---

## 9. Milestones (gates, not dates)

1. [ ] Pilot download finished, manifest frozen and hashed (section 10).
2. [ ] Filter audit (300 photos) done, gate passed or the single allowed fix logged.
3. [ ] Specimen groups built, 0.95 threshold checked on 60 pairs.
4. [ ] Mask audit (50 photos) done, gate result logged.
5. [ ] Embeddings for both backbones, both views.
6. [ ] P1 to P4 decided, results note written, `research-integrity-check` run.
7. [ ] Own-photo anchor (section 8), when the photos exist.

---

## 10. Freeze record and amendment log

| Date | What | Why |
|---|---|---|
| 2026-12-03 | Pre-registration written | Before any probe on the pilot |
| 2026-12-03 | **Data frozen** (milestone 1). `manifest.csv` SHA-256 `1d1dc9083bfe611977301e3c618bd2ddd4acea2feb06b924d9ba9bf20ff7f221`, 3697 photos, all on disk, no duplicate GBIF ids or catalog numbers. 250 per class except Echinoidea 248 and Merostomata 199. Museums: YPM 1063, MNHNL 722, NHMUK 645, USNM 621, FMNH 471, LACM 175 | Freeze before any probe, section 3.1 |
| 2026-12-03 | Model revisions pinned: dinov2-large `47b73ee`, siglip2-so400m-patch14-384 `e8e4872`, sam2.1-hiera-large `665f8e2`, grounding-dino-base `12bdfa3` | Section 5 |
| 2026-12-03 | Deviation from the data plan, not from the analysis: only 6 museums delivered photos, not the 11 to 17 the quotas spread over, because the small museums returned no usable images and their share went to the big six. 4 to 6 museums per class. The 50% per-museum cap also failed for Merostomata (YPM 63%), because the cap is counted against the 250 target and the class came up short. All 6 museums meet the section 2 eligibility floor, so no analysis rule changes. I report the museum mix per class with the results | Found at freeze, before any probe |
| 2026-12-03 | **Amendment to section 3.2: the 300-photo audit is labelled by a three-annotator AI consensus, not by me.** A = Qwen3-VL-8B-Instruct (`0c351dd`), greedy, picks one of the five types from written definitions. B = zero-shot ensemble of MetaCLIP 2 (`metaclip-2-worldwide-huge-quickgelu`, `c139061`) and SigLIP so400m v1 (`9fdffc5`), per-type probabilities averaged. C = Claude Sonnet, same definitions. SigLIP 2 is left out of B on purpose, because it is the filter under audit and would partly grade itself. All three see the same anonymised copies (random names, longest side 768 px), with no class, museum, URL or filter output. **Consensus rule**: a photo's label is the type at least 2 of 3 annotators pick. If all three differ, it has no consensus; the gate is then computed twice, once counting those photos as filter errors (the decision number) and once leaving them out (reported). I also report pairwise Cohen's kappa and each annotator's agreement with the consensus. Same rule for the seed-8 re-audit if it is needed | I could not label the photos myself with confidence. This is written before any annotator runs. One photo I had labelled by hand is kept in `_audit/human_partial_labels.csv` and not used. Limit stated with the result: the gate then measures agreement with an AI consensus, not with a human expert |
| 2026-12-03 | **Correction to annotator B, before B produced any labels.** My ensemble is Meta Perception Encoder + SigLIP 2 + SigLIP, not MetaCLIP 2. B is now zero-shot prompt probes: PE-Core-L/14-336 (`timm/PE-Core-L-14-336` via open_clip, `8eff41b`) + SigLIP so400m v1 (`9fdffc5`), which decides. The full ensemble with SigLIP 2 (`e8e4872`) also runs, is written to `annot_clipens_exact.csv`, and is reported only as a check, never as the decision, because SigLIP 2 is the filter under audit. The first B run (with MetaCLIP 2) crashed on a missing tokenizer package before writing any labels. Qwen and Sonnet had already finished and are unchanged | I clarified which models my ensemble uses. Decided before any consensus or score was computed |
| 2026-12-03 | **Milestone 2 done, filter gate passed.** Consensus (2 of 3) reached on all 300 photos, so the no-consensus rule never applied. Consensus: 219 specimen, 64 specimen with label, 16 label, 1 other, 0 ledger. Precision of kept 281/282 = 0.996 (Wilson 95% CI 0.980 to 0.999). Recall of specimens 281/283 = 0.993 (0.975 to 0.998). Gate is 0.95 and 0.90, both lower bounds clear it. Same numbers with the SigLIP 2 check ensemble. Agreement with consensus: Qwen 0.943, Sonnet 0.933, PE + SigLIP 0.827. Cohen's kappa: Qwen vs Sonnet 0.699, Qwen vs B 0.543, Sonnet vs B 0.517. Annotator C was Claude Sonnet 5.5 (`claude-sonnet-5-5`), six blind batches of 50. Limits: this is agreement with an AI consensus, not expert truth; the sample had no ledger pages, so ledger detection is untested; 15 of the 16 label-only photos are NHMUK, matching the filter dropping 193 of 645 NHMUK photos, so NHMUK goes into the probe with 452 photos | Gate result, recorded before any probe |
| 2026-12-03 | **Amendment to section 3.3: the 60 threshold pairs are judged by a three-annotator consensus, not by me.** Grouping runs on the 3481 kept photos, using full-view DINOv2-large embeddings (`47b73ee`, pooler output, L2-normalised). "Just above" = the 30 pairs with the lowest cosine that is still >= 0.95 (all of them if there are fewer than 30). "Just below" = the 30 pairs with the highest cosine under 0.95. Each pair is shown blind (side by side, random id, no names or museums) and judged **same** (the same physical specimen, including another view of it, its part and counterpart, or a cast of it) or **different**. A = Qwen3-VL-8B-Instruct (`0c351dd`) with both photos in one prompt. B = SIFT keypoints + RANSAC homography on the 768 px copies, Lowe ratio 0.75, **same if at least 25 inliers**. The prompt-probe ensemble cannot judge "same object" (it measures look-alike, like DINOv2), so it is replaced by a method that checks whether surface detail lines up. C = Claude Sonnet 5.5, same written definition as A. The label is the 2 of 3 vote. **Decision rule**: 0.95 is too low if fewer than half of the above pairs are same, and then moves once to 0.97. It is too high if half or more of the below pairs are same, and then moves once to 0.93. If both happen, 0.95 stays and I report it. No further moves | I cannot judge specimen identity with confidence. Written before any similarity was computed |
| 2026-12-03 | **Milestone 3 done, threshold moved once to 0.97.** The 30 pairs just above 0.95 (cosine 0.9500 to 0.9519): 1 judged same. The 30 just below: 1 judged same. So 0.95 was too low and moved to 0.97 by the rule. It does not move again. Qwen and Sonnet agreed with the vote on 59 of 60 pairs each. **SIFT failed as an annotator**: it called 56 of 60 pairs same (agreement with the vote 0.10). Most of its matches came in at 60 to 130 inliers, which I read as props shared across one museum's photos (colour charts, rulers, label templates) rather than the fossil. I fixed its rule in advance and did not change it, so in practice the vote was Qwen and Sonnet. Result at 0.97: 3481 kept photos in 3392 groups, 30 groups with more than one photo (119 photos), largest 22, none spanning two museums or two classes. The big groups are museums attaching one photo of a slab or bag to every specimen catalogued from it: 21 sets of byte-identical files cover 95 photos (74 extra copies, 43 of them Trilobita). Every identical set sits inside one group, so none can cross a split. 9 groups join photos that are not identical (other views, part and counterpart). Open issue, not decided here: identical copies still count once each in the accuracies, which section 2 does not address | Grouping result, recorded before any probe |
| 2026-12-03 | **Amendment to section 3: exact copies removed before the probe.** Of each set of byte-identical kept photos (same MD5), I keep the one whose file name sorts first and drop the rest: 74 photos. Groups stay as built; a group just loses its identical extras. The probe, the bootstrap and every count after this use `_groups/groups.csv` rows with `use = True` | One slab photo attached to 22 catalog records would otherwise count 22 times in Trilobita. Decided before any probe |
| 2026-12-03 | **Probe set fixed**: 3407 photos in 3392 specimen groups, no identical files left, no group lost. Per class 160 (Magnoliopsida) to 248 (Bivalvia, Malacostraca); the plants are lowest because the filter dropped many label-only herbarium-style shots. Per museum: YPM 1021, MNHNL 719, USNM 609, FMNH 467, NHMUK 422, LACM 169. Every museum still meets the section 2 floor. Balanced accuracy (section 1) absorbs the class imbalance | Counts the probe will run on |
