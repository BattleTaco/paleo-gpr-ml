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
4. [x] Mask audit (50 photos) done, gate result logged (failed twice, P3 not testable).
5. [x] Embeddings for both backbones, full view only (P3 off).
6. [x] P1 to P4 decided (P1, P2, P4 supported; P3 not testable), results note 16, `research-integrity-check` run.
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
| 2026-12-03 | **Amendment to section 3.4: masks are rated by three AI judges, and the gate becomes a rating.** No AI annotator can draw a trustworthy pixel outline, and I can't draw 50 with confidence, so IoU against hand-drawn masks is replaced. 50 photos from the probe set (`use = True`), drawn at random with seed 9. Each judge sees, blind (random id, no class or museum), the photo and the same photo with SAM's mask tinted green and outlined, side by side, and rates the mask **good** (the green covers the fossil, or the rock slab carrying it when the fossil sits in matrix, and little else; no large part of the fossil missing; no large ruler, label, tray or background area included), **partial** (covers the fossil but misses a noticeable part of it, or also takes in a noticeable prop or background area), or **bad** (mostly misses the fossil, covers mainly background, a ruler or a label, or covers nearly the whole photo). Judges: A = Qwen3-VL-8B-Instruct (`0c351dd`); B = Pixtral-12B (`mistral-community/pixtral-12b`, `c2756cb`), picked because Gemma 3 is gated behind a manual licence and InternVL3 shares Qwen's language model; if Pixtral cannot run on the GPU, B is InternVL3-8B (`OpenGVLab/InternVL3-8B-hf`, `259a3b6`), decided now; C = Claude Sonnet 5.5. A mask's rating is the 2 of 3 vote; if all three differ it counts as not good. **Gate**: at least 80% of the 50 masks rated good (point estimate; Wilson 95% CI reported). If the gate fails, P3 is reported as not testable with the current masks | I chose AI judges over AI reference masks, because reference masks from weaker segmenters would make an IoU look more exact than it is. Written before any mask was rated |
| 2026-12-03 | **Milestone 4, first mask gate: the vote is invalid and I count it as a FAIL.** The 2 of 3 vote came out 50 of 50 good, but only because judges A (Qwen3-VL) and B (Pixtral) answered the single word "good" for every one of the 50 masks. That includes `m043`, where SAM masked the paper label card and missed the crinoid next to it. A judge that cannot flag that mask is not judging, and two of them outvote the third on every image, so the rule as written could only pass. Judge C (Sonnet) rated 32 good, 10 partial, 8 bad: 0.64 good (Wilson 95% CI 0.50 to 0.76), under the 0.80 gate. I checked three of Sonnet's "bad" masks by eye: `m043` label card (bad), `m015` jaw plus its whole plaster mount (partial at best), `m016` fern slab mask covering nearly the full frame with ruler and label inside (bad by the section 3.4 definition). Failures cluster at NHMUK (4 of 7 bad) and YPM. Per museum good by Sonnet is in `_maskcheck/votes.csv`. P3 is not run on these masks | Deviation logged after seeing the outcome, so I state it plainly: the pre-registered rule passed, and I am overruling it because the evidence shows two judges did not work. The redo (next row) uses a new sample and a judge check fixed before any judge runs |
| 2026-12-03 | **Amendment to sections 3.4 and 4, the second and last mask gate.** (1) **Segmentation v2**, frozen in `segment_specimens.py` before the new sample is drawn. Prompt cascade: fossil box at 0.25, then fossil box at 0.15, then a box around the largest region that differs from the backdrop colour (ruler and label boxes blanked), then the center click. Boxes named "fossil ruler" count as neither fossil nor prop. Of SAM's three candidates I take the best scoring one that passes `mask_ok` (touches under 3 borders, at most half inside ruler or label boxes, at least 0.2% of the frame); if none passes, the photo gets `mask_ok = False`. I tuned v2 on the 50 first-gate photos, so they are a development set and cannot be in the new sample. v1 masks kept in `_seg_v1`. (2) **Exclusion**: photos with `mask_ok = False` leave the P3 comparison in both views, so the two views still differ only in the pixels outside the mask. If more than 10% of the probe set, or more than 20% of any one museum's photos, are `mask_ok = False`, P3 is reported as not testable. (3) **Sample**: 50 probe photos (`use = True`, `mask_ok = True`, not in the first sample), seed 19. (4) **Judge check**: 10 control images from 10 other probe photos (seed 29, in neither sample), where the green shows the inverse of SAM's mask, so it covers backdrop and props and is bad by definition. Controls and the 50 get mixed random ids (60 images), and judges cannot tell which is which. A judge is valid only if it rates at least 8 of the 10 controls partial or bad. (5) **Prompt**: same definitions, but each judge first writes one sentence on what the green covers, then the rating alone on the last line; the last line is parsed. Same judges A, B, C as before. (6) **Vote among valid judges**: 3 valid, 2 of 3; 2 valid, good only if both say good; 1 valid, that judge alone, reported as single-judge evidence; 0 valid, gate undecided and P3 not testable. (7) **Gate** unchanged: at least 80% of the 50 rated good, Wilson 95% CI reported, plus results per museum. If it fails, P3 is reported as not testable with these masks. There is no third attempt | The first gate failed for two reasons that are fixable: center-click masks (all 7 in the sample were partial or bad, and clicks were 9% of the probe set, 78% of them YPM or NHMUK, so mask quality was tied to museum, which is the very thing P3 tests), and judges that rated everything good. The control images make a broken judge visible before its vote counts. Written before the new sample was drawn and before any judge ran |
| 2026-12-03 | **Milestone 4 done: second mask gate FAILED. P3 is not testable with these masks.** Segmentation v2 on the full pilot: prompts box 3146, box_low 217, contrast 303, click 31 (was 513 click fallbacks before); `mask_ok = False` for 27 of 3407 probe photos (0.8%; worst museum NHMUK 1.4%), so the exclusion guard holds. Judge check: Qwen caught 0 of 10 controls (rated all 10 good) and is **not valid**; Pixtral caught 10 of 10 (all "partial", none "bad"); Sonnet caught 10 of 10 (all "bad"). By the rule, Pixtral and Sonnet vote and a mask is good only if both say good: 11 of 50 good = 0.22 (Wilson 95% CI 0.13 to 0.35), with 30 of 50 split. Pixtral rated 39 of 50 real masks "partial", and its sentences show it can't tell the mask from the photo (on a control it wrote that the green "covers the shell and part of the background" when the green covered everything but the shell), so it passed the check by saying partial, not by seeing the error. Sonnet alone, the only judge that both passed the check and discriminated, rates 38 of 50 good = 0.76 (0.63 to 0.86), also under 0.80; per museum Sonnet good: YPM 15/18, MNHNL 6/9, USNM 7/9, FMNH 5/6, LACM 3/4, NHMUK 2/4. Every reading of the gate fails. As pre-registered, there is no third attempt: P3 is reported as not testable with the current masks, not as refuted. P1, P2 and P4 use the full view and are unaffected. Section 6 does not list a cutout analysis, so running the cutout view at all would need its own pre-registration first | Both outcomes of the rule and the single trustworthy judge agree, so the fail does not hinge on the judge problem. The judge check did its job: it removed Qwen before its vote counted |
| 2026-12-03 | **Milestone 5 done: full-view embeddings frozen, both backbones.** Probe set = `_groups/groups.csv` rows with `use = True`, 3407 photos, saved in that order by `src/vision/embed_specimens.py`. DINOv2-large (`47b73ee`, pooler output, 1024-d) in `_emb/dinov2_full_probe.npz`, vectors SHA-256 `2017883467fc032e2bae752a111d15c37e5904c37a772f5b9599a62defa4ce87`. SigLIP 2 so400m-patch14-384 (`e8e4872`, image features, 1152-d) in `_emb/siglip2_full_probe.npz`, SHA-256 `2a7509580cafefcc9fd7ebc97b06a595813d6c1b20c8c2cb7ca7efe0688ca563`. Both L2-normalised, finite, unit length; the DINOv2 vectors match the milestone 3 grouping cache (cosine 1.0000 on every photo). No cutout view (P3 is off). No probe has run | Section 5 |
| 2026-12-03 | **Clarification to section 5, before any probe: preprocessing is each model's standard one, and they differ.** DINOv2's processor resizes the short side to 256 and center-crops 224 x 224, so it never sees the outer band of a photo. SigLIP 2's resizes the whole photo to 384 x 384 without cropping, so it sees everything, stretched. Found because two YPM coral photos in one group gave identical DINOv2 vectors: they differ only in a thin strip near the bottom edge (412 pixels, likely printed catalog text), which the crop removes. Rulers, colour charts and labels often sit near the edges and are part of each museum's setup, so DINOv2 likely sees less of the museum style than SigLIP 2 does. I keep the standard preprocessing as written, and if the backbones differ in P1 or P2 I will name the crop as one candidate reason, not as a tested cause. The pair stays: it is in one group, so it can't straddle a split, and the copy rule (identical MD5) does not cover it | Logged before milestone 6 so a backbone difference can't be explained after the fact without this on record |
| 2026-12-03 | Milestone 5 checkbox note: section 9 item 5 says "both views"; only the full view is computed because P3 is not testable | Follows from the milestone 4 result |
| 2026-12-03 | **Clarifications to sections 1, 2 and 6, fixed before any probe runs.** Eligibility from metadata only: all 6 museums are eligible (169 to 1021 photos, 9 to 15 classes), so G uses all 3407 photos; all 15 classes are eligible for P1 (2 to 6 museums with at least 20 photos each); no specimen group spans two museums. Details the plan left open: (a) **Backbones**: P1 and P2 are decided and reported separately for each backbone, with no pooled verdict; P4 compares the two G values. (b) **A_in**: `StratifiedGroupKFold` (5 folds, stratified by class, grouped by specimen group, shuffle) with fold seeds 0 to 4; A_in is the mean over the 5 seeds of the balanced accuracy over all 15 classes. (c) **A_out**: per held-out museum, balanced accuracy over the classes present in both that museum and training; combined by the number of scored photos. (d) **P1 probe**: same logistic regression, predicting museum within one class from the photos of that class's eligible museums only, 5-fold `StratifiedGroupKFold` stratified by museum, fold seeds 0 to 4, mean balanced accuracy per class; P1 statistic is the mean over the 15 classes of (balanced accuracy minus 1/k). (e) **Bootstrap**: 10,000 resamples of specimen groups, drawn within each museum (and within each class and museum for P1), on the fixed out-of-fold predictions, with no refitting; A_in, A_out and G use the same draw, so the CI of G is paired; percentile 95% intervals. (f) **Probe settings**: scikit-learn 1.9.1 `LogisticRegression` (L2, C = 1.0, class_weight balanced, lbfgs, max_iter 5000); kNN check is k = 10, cosine, majority vote, on the same folds. (g) **Museum-only baseline**: for A_in, each test photo gets its museum's most common class in the training folds; for A_out the held-out museum is unseen in training, so the baseline is undefined there and reported as such | The pre-registration fixed the bars and the estimands but not these mechanics. Writing them down now means none of them can be chosen after seeing a number |
| 2026-12-03 | **Milestone 6 results: P1, P2 and P4 supported, on both backbones; P3 not testable.** `src/vision/shortcut_probe.py`, output in `results/experiment_04/`, log `results/logs/exp04_probe.log`. 3407 photos, 15 classes, 6 museums, all photos scored in A_out. Balanced accuracy, 95% group-bootstrap CI (10,000). **DINOv2**: A_in 0.758 [0.744, 0.772], A_out 0.472 [0.457, 0.502], **G 0.286 [0.258, 0.299]**; P1 mean excess over chance **0.568 [0.555, 0.580]**. **SigLIP 2**: A_in 0.765 [0.752, 0.778], A_out 0.444 [0.432, 0.472], **G 0.321 [0.294, 0.333]**; P1 **0.666 [0.657, 0.674]**. kNN check agrees in direction: G 0.304 (DINOv2), 0.403 (SigLIP 2). Baselines: chance 0.067 (in), 0.071 (out); museum-only 0.145 (in), undefined (out). A_out per held-out museum (DINOv2 / SigLIP 2): FMNH 0.351 / 0.306, LACM 0.492 / 0.496, MNHNL 0.507 / 0.416, NHMUK 0.465 / 0.464, USNM 0.518 / 0.499, YPM 0.476 / 0.478. P1 is above 0.40 in every class on both backbones. P4: G > 0 on both | Every verdict clears its bar by a wide margin, so none of them hinges on a detail of the analysis |
| 2026-12-03 | **What the result does and does not show, written with it.** (1) Not in section 7 and a real limit: within one class, museums can hold different taxa (other genera, other formations, other preservation). That alone lowers A_out and raises P1, without any photo style. The museum-only baseline only covers class mix, not mix within a class. P3 was the test that would split photo setup from collection content, and it is off. So the supported claim is: museum identity is strongly decodable from these frozen embeddings, and class accuracy drops by about 0.29 to 0.32 when the test museum is unseen. It is not shown how much of that is photo setup. (2) SigLIP 2 has the larger P1 and G. That fits the crop difference logged before the probe (SigLIP 2 sees the photo edges), but it is a candidate reason, not a tested one. (3) The percentile CIs for A_out, and so for G, are lopsided (point estimate near the top for G): when groups are resampled, a class with few photos in a museum can drop out of a resample and change the per-class mean. All lower bounds stay far from the bars, so no verdict depends on it. Per-class gaps (exploratory): largest for Crinoidea and Echinoidea on both backbones (0.48 to 0.62), smallest for Cephalopoda on DINOv2 (0.06) and Anthozoa on SigLIP 2 (0.07; Cephalopoda 0.09) | Stated now so the result is never quoted as "the model learns the background" |
| 2026-12-03 | **Code review fixes after the results, none of which changes a number.** From the automated review on PR #3. (1) The PE-Core loader in `annotate_consensus.py` never passed the pinned revision `8eff41b` to open_clip, so the pin in this log was not enforced by code. The local cache held only `8eff41b` (also the hub head on this date), so the audit did use it; the loader now downloads that exact snapshot. Re-running annotator B in memory with the fixed loader matches the saved probabilities to 0.00005 and the saved type on all 300 photos, and the consensus is unchanged (219, 64, 16, 1). (2) The scorer counted no-consensus photos as wrong keeps for precision but left dropped ones out of recall, against the rule above; both now count as filter errors for the decision, with the scores without them printed separately. The audit had 0 such photos, so precision 0.996 and recall 0.993 are unchanged. (3) The scorer now refuses to decide unless every sample photo has a label and a filter result. (4) Each new audit gets its own folder, and consensus checks the key against the sample, so a re-audit can't pick up old annotations (audit_1 keeps its paths). (5) The labelling page allows one save at a time. (6) Note 16 no longer predicts the size of the drop on other collections or my own photos; only the six pilot museums were measured | Found after the results, fixed before the merge, logged so the record matches what the code did |
