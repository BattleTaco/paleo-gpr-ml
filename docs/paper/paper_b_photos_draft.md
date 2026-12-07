# Frozen vision models name the museum: shortcut signals in fossil specimen photographs

**Michael Ramirez** (sole author, independent). ORCID 0009-0009-6923-1062.
Correspondence: galvis14306@gmail.com.

**Draft 1, 2026-12-06.** Paper B of two (decision in `docs/paper/outline.md`, 1.1). Built from
`museum_photos_section.md`, which passed its integrity check, plus the outline's section 3. Every
number comes from a pre-registered experiment's results note, named next to it. Nothing here is a
new result. Places where I still owe something are marked **[TODO]**.

**Pre-submission review (2026-12-07).** Every T1 and T2 value checked against its result JSON
(experiments 04, 07, 10, 10b, 11, 12). Two were misrounded and are fixed here and in notes 25 and
28: SigLIP 2 background-only upper bound 1.03 to 1.02, and DINOv2 species K_sp 0.96 to 0.95. No
verdict changes.

---

## Abstract

Museum photographs published to GBIF are the largest open source of real fossil images, and they
are a natural training set for fossil recognition. Each photo is also taken by one museum, with
its own setup, preparation habits and holdings. I asked whether frozen vision models learn the
fossil or the museum. On CC0 fossil photos from six museums, embedded with frozen DINOv2-large and
SigLIP 2 and read by linear probes over specimen-grouped folds, a class probe loses 0.29 [0.26,
0.30] and 0.32 [0.29, 0.33] balanced accuracy on a museum it has never seen. The museum stays
readable inside a single genus (47 genera) and, for the two museums where it can be tested, inside
a single species, so it isn't which taxa a museum holds. Across thirteen pre-registered
experiments I took the photo apart: the
background alone keeps all of the museum signal, the fossil cut out on white keeps 83 to 86% of
it, and inside the cutout most of it is gross shape, which smoothing the outline barely touches
and a convex hull keeps at 84 to 86%. Four experiments failed their own quality gates and are
reported as failed. Why fossils from different museums differ in shape is left open:
preparation, completeness and which pieces get photographed are all candidates. Anyone training
on museum photos should hold out whole museums when testing, and should not assume that cutting
out the background removes the museum.

---

## 1. Introduction

Natural history museums have photographed millions of specimens and published many of the images
openly through GBIF (Hedrick et al. 2020). For fossils, where field images with labels are rare,
these photos are the obvious training data for a recognition model. But every photo comes from one
institution. Each museum has its own camera setup, background, scale bars and colour charts, its
own way of preparing and trimming specimens, and its own holdings. A model trained on such photos
could learn any of these instead of the fossil.

That kind of shortcut (Geirhos et al. 2020) is well documented elsewhere. Classifiers can tell
which dataset an image came from (Torralba and Efros 2011; Liu and He 2025), camera-trap models
fail at new locations (Beery et al. 2018; Koh et al. 2021), and chest X-ray models pick up the
hospital (Zech et al. 2018; DeGrave et al. 2021). Museums are the same kind of setting variable
for specimen photos. I'm not aware of a study that measures it for fossil photos and then takes
the photo apart to see where the museum signal lives.

This paper does both, with frozen embeddings and linear probes, so the question is what the
representation holds rather than what a fine-tuned model can learn. Every experiment was
registered in git before it ran, with its decision bars, and every later change is dated in its
log.

Contributions:

1. A measurement of museum identity in frozen DINOv2 and SigLIP 2 embeddings of fossil photos,
   and of what it costs a class probe on an unseen museum.
2. Controls for collection content at genus and species level, showing the museum signal is not
   the taxa a museum holds.
3. A decomposition of the photo: border, background, cutout, outline, and a single shape number.
4. The failed experiments, reported with the gates they failed, so others don't repeat them.

## 2. Related work

**Dataset bias and shortcuts.** Torralba and Efros (2011) showed that classifiers can name the
dataset an image came from, and Liu and He (2025) found the same with modern networks. Geirhos et
al. (2020) frame this as shortcut learning: a cue that predicts the label in training and doesn't
transfer.

**Setting as a confound.** Beery et al. (2018) showed camera-trap classifiers keyed on location;
WILDS (Koh et al. 2021) made location and hospital shifts into benchmarks. In radiology, models
read the hospital (Zech et al. 2018) and markers on the image (DeGrave et al. 2021). A museum plays
the same role for specimen photos.

**Removing the signal.** LEACE (Belrose et al. 2023) erases linearly encoded concepts in closed
form; I use it as one test of whether the museum can simply be projected out.

**Collections and digitization.** Hedrick et al. (2020) describe how digitized collections are
moving into analyses that use the images alone, which is where this bias would enter.

## 3. Data

**Photos.** CC0 occurrence records with images from GBIF, fossil specimens only.

- *Pilot (experiments 04 to 06, 08, 09):* 15 macrofossil classes, 3697 photos downloaded, with
  only six museums delivering images: FMNH, LACM, MNHNL, NHMUK, USNM and YPM (note 14).
- *Genus-matched set (experiments 07, 10 to 12):* a second download, selected from record counts
  only, of genera that at least two of the six museums hold with 50 or more CC0 photographed
  specimens, 40 specimens per museum and genus, with no overlap with the pilot. 4926 photos came
  down (note 20).

**Photo-type filter.** A SigLIP 2 zero-shot filter drops register pages and label-only shots; it
kept 3481 of the pilot's 3697 photos, and 193 of the 216 drops were NHMUK label photos. I couldn't
audit 300 photos by hand with confidence, so the audit used three AI annotators (Qwen3-VL-8B, a
Perception Encoder plus SigLIP v1 prompt ensemble, and Claude Sonnet) on blind copies with a 2 of 3
vote, an amendment logged before any of them ran. Precision 0.996, recall 0.993 (note 14). Whether
a human expert would agree is not tested.

**Specimen groups.** Photos of one physical specimen must not straddle a split. A group is the same
museum and catalog number, plus any two photos whose DINOv2 embeddings reach cosine 0.97 (the
threshold moved once from 0.95, as the registration allowed, after the annotators judged the pairs
on either side). One museum had attached the same file to many catalog records; I kept one copy of
each. Experiment 04 has 3407 photos in 3392 groups: YPM 1021, MNHNL 719, USNM 609, FMNH 467, NHMUK
422, LACM 169 (note 16). The genus-matched set has 4806 photos after the same filter and grouping,
and 3757 photos in 97 museum-genus cells across 47 genera after the eligibility rule (20 specimen
groups per cell, two museums per genus); brachiopods are 18 of the 47 genera (note 20).

## 4. Method

- **Embeddings.** Frozen `facebook/dinov2-large` (pooled, 1024-d) and
  `google/siglip2-so400m-patch14-384` (image features, 1152-d) (Oquab et al. 2024; Tschannen et al.
  2025). Embeddings were hashed before any probe ran. No fine-tuning anywhere.
- **Probe.** Logistic regression, C = 1, balanced classes, StratifiedGroupKFold over specimen
  groups, 5 folds, 5 fold seeds.
- **Transfer.** A_in is class balanced accuracy with museums mixed; A_out is the same with the test
  museum left out of training; the gap G = A_in - A_out.
- **Museum signal.** Balanced accuracy of a museum probe inside a cell (a class, genus or species),
  normalised to P1n = (BA - 1/k) / (1 - 1/k) for k museums, so 0 is chance and 1 is perfect.
- **Ratios.** Each control is reported as the share of the museum signal it keeps: P1n under the
  control over P1n without it, on the same cells. 95% percentile bootstrap over cells, 10,000
  resamples. The same bars throughout: at least 0.80 with a lower bound above 0.50 means the
  control keeps the signal, under 0.50 means it removes most of it, in between is inconclusive.
- **Views (experiments 10 to 10c).** Masks from SAM 2 (Ravi et al.) passed a registered quality
  gate (0.96) on 1115 single-view photos in 19 genus cells. Views: the full photo, the fossil cut
  out on white, the background alone, a black silhouette of the outline, the outline smoothed, its
  convex hull, and a box-free BiRefNet mask (Zheng et al. 2024) as a check on SAM's box prompt.
- **Registration.** Each experiment has a pre-registration in `docs/experiments/` with its
  hypotheses, bars and how each outcome would read, written before it ran. Deviations are dated in
  its section 9 or 10 log.

## 5. Results

### 5.1 The museum is in the embedding, and it costs transfer (04 to 07)

**[T1]** Balanced accuracy, or its excess over chance where marked, 95% CI over specimen groups.

| Experiment | Measure | DINOv2 | SigLIP 2 | Note |
|---|---|---|---|---|
| 04 | Class, museums mixed (A_in) | 0.76 [0.74, 0.77] | 0.77 [0.75, 0.78] | 16 |
| 04 | Class, test museum unseen (A_out) | 0.47 [0.46, 0.50] | 0.44 [0.43, 0.47] | 16 |
| 04 | Gap G | 0.29 [0.26, 0.30] | 0.32 [0.29, 0.33] | 16 |
| 04 | Museum inside a class (excess over chance) | 0.57 [0.56, 0.58] | 0.67 [0.66, 0.67] | 16 |
| 05 | Museum from the middle 70% only (excess over chance) | 0.57 [0.55, 0.58] | 0.62 [0.61, 0.63] | 18 |
| 06 | A_out change after erasing museum directions (LEACE) | -0.019 [-0.032, -0.005] | -0.008 [-0.025, 0.007] | 19 |
| 07 | Museum inside one genus (excess over chance, 47 genera) | 0.44 [0.43, 0.44] | 0.49 [0.49, 0.50] | 20 |
| 07 | Same, as balanced accuracy (exploratory, no CI) | 0.93 | 0.98 | 20 |
| 07 | Genus gap G_genus | 0.35 [0.33, 0.36] | 0.41 [0.39, 0.42] | 20 |

A class probe loses about 0.3 balanced accuracy on a museum it has never seen (04); predicting
class from the museum alone gets 0.145 against a chance of 0.067, so the class mix per museum
explains little of A_in. The museum is readable without the photo border (05). Erasing its linear
directions doesn't help transfer, and a nearest-neighbour probe still reads the museum after
erasure (06, exploratory). And it's as readable when every photo is the same genus (07). So the
museum signal isn't only the border, can't be removed by a linear projection, and isn't which
genera a museum holds.

### 5.2 Where it lives (10 to 12)

**[F1]** `results/figures/museum_photo_summary.png` puts every registered ratio from 10 to 12 on
one axis. **[T2]** Share of the museum signal kept, 95% CI.

| Experiment | Control | DINOv2 | SigLIP 2 | Verdict | Note |
|---|---|---|---|---|---|
| 10 | Fossil cut out on white / full photo | 0.86 [0.79, 0.93] | 0.83 [0.78, 0.88] | M1 refuted | 25 |
| 10 | Background only / full photo | 1.09 [1.02, 1.16] | 1.00 [0.98, 1.02] | M2 supported | 25 |
| 10b | Smoothed outline / SAM outline | 0.93 [0.81, 1.07] | 0.96 [0.89, 1.02] | O1 refuted | 26 |
| 10b | Convex hull / SAM outline | 0.86 [0.75, 1.00] | 0.84 [0.78, 0.91] | O2 supported | 26 |
| 10c | Box-free elongation / SAM elongation (one feature) | 0.72 [0.38, 1.15] | | E2 inconclusive | 27 |
| 11 | One species / its genus (14 cells) | 0.95 [0.90, 1.00] | 1.00 [0.98, 1.02] | S1 supported | 28 |
| 12 | One species in one state / that species (7 cells) | 1.00 [0.93, 1.07] | 1.01 [1.00, 1.03] | not decided | 29 |

M1 was registered as "the setup carries most of the museum signal" (cutout ratio at most 0.50), so
refuted means the cutout kept most of it. Cutting
the fossil out keeps 83 to 86% of the museum signal, and the background alone keeps all of it. So
the setup names the museum on its own, and so does the fossil without its setup.

10b asks where in the cutout. A black silhouette of the outline alone keeps 0.65 to 0.78 of the
full photo's museum signal (exploratory, note 25). Smoothing that outline keeps 93 to 96% of the
silhouette's signal, and a convex hull keeps 84 to 86%. It's in gross shape, and a single number,
elongation, carries much of it (exploratory: an ellipse keeps 0.75 and 0.84). 10c checks that this
isn't SAM's box prompt drawing the shape: a box-free segmenter (BiRefNet) gives the same
elongation per photo (Spearman 0.90), and the per-genus ratio is inconclusive only because 54 YPM
photos are rock close-ups where neither mask is a fossil. Without them it's 1.00 [0.78, 1.26],
post hoc.

A post hoc screen (10c, section 9) flagged 56 rock close-ups (54 YPM) and 95 photos where BiRefNet
and SAM disagree (IoU under 0.5, 71 YPM). Dropping both (964 photos, 13 cells) keeps every ratio in
T2 on the same side of its bars: cutout 0.89 and 0.89, hull 0.88 and 0.88. **[S1]**
`results/experiment_10c/explore_screen_sensitivity.json`.

**[F3]** `results/figures/paperb_f3_same_genus.png` shows what the views look like for one genus,
*Triarthrus*, with four FMNH and four YPM specimens drawn at random under a rule fixed before
drawing. In this draw the FMNH slabs are compact (elongation 0.11 to 0.23) and the YPM ones longer
(0.44 to 0.88), and the backgrounds differ at a glance. Eight photos are an illustration, not
evidence; the evidence is T2.

11 and 12 ask whether the fossil part is collection content. Inside one species the museum is
named as well as inside its genus (11), so it isn't the species mix. Inside one species from one
state the numbers say the same (12), but that test had 7 cells against a registered guard of 8, so
it's not decided. GBIF records for the two museums share only state and county; county left 2
cells.

### 5.3 What failed

| Experiment | What it asked | Why it isn't a result |
|---|---|---|
| 08, setup attributes | Which of six setup attributes (background, scale, colour chart, label, fill, views) carry the museum | The annotator agreement gate failed on every attribute (kappa 0.01 to 0.45) |
| 08b, rerun with a second VLM | Same, annotator B swapped for Pixtral | Only "views" passed the gate |
| 09, background swap | Does a fossil pasted onto another museum's background read as that museum | Mask gate failed (0.68 against 0.70); most failures were multi-specimen photos |
| 09b, swap on single views | Same, on single-view photos | A blind hand-check found the composites visibly edited (0.77 against 0.50), so the swap isn't clean |

They stay in the repository with their notes (21 to 24). The lesson I'd pass on: setup attributes
are hard to label consistently, even for strong VLMs, and a pasted background is easy to spot.

## 6. Discussion

The practical point is about evaluation. A fossil classifier trained and tested on photos from the
same museums can look good while partly reading the museum. The gap here, about 0.3 balanced
accuracy, is large enough to change what a reader concludes about a model. Testing on a held-out
museum is cheap and should be routine. So should grouping photos by specimen, because one museum
attached one file to many catalog records.

The second point is that the obvious fix doesn't work. Cutting the fossil out of its background
keeps most of the museum signal, and erasing the museum's linear directions doesn't help a class
probe transfer. What's left sits in the fossil's gross shape. I can think of reasons a museum's
fossils would differ in shape within one species: how specimens are prepared and trimmed, how
complete the collected material is, which pieces of a slab get photographed. I haven't tested any
of them, and the paper makes no claim about which it is.

The third is scope. Experiments 11 and 12 are almost all FMNH against YPM, because those are the
museums whose holdings overlap at species level in GBIF. Whether other museum pairs differ in the
same way is open.

## 7. Limitations

- **Six museums, mostly two below genus level.** Experiments 11 and 12 are almost all FMNH against
  YPM.
- **Locality.** GBIF records share only state and county across the two museums. Locality finer
  than a state isn't ruled out, and formation is too sparsely recorded to test (experiment 12).
- **Frozen embeddings and linear probes.** Fine-tuned models may lean on the museum more or less.
- **Two backbones.** One self-supervised, one language-supervised. A third family would make
  "not one model's quirk" firmer **[TODO, outline 3.3, optional]**.
- **AI annotators.** The photo-type audit and specimen-group thresholds were judged by AI
  annotators with registered gates, not by a human expert.
- **Cause not identified.** Why shapes differ between museums is not tested.
- **Registration.** Registered in a public git repository before each run, not in a third-party
  registry.
- **One author.**

## 8. Statements

**Code availability.** github.com/BattleTaco/paleo-gpr-ml, MIT licence, archived on Zenodo as
release v1.0-paper-a, doi:10.5281/zenodo.24914376. That release already holds every probe,
pre-registration and result JSON behind this paper; the GBIF source counts merged after it.
**[TODO: tag a paper B release at submission so one archived version has everything, and cite
its DOI here.]**

**Data availability.** Photos are CC0 occurrence media from GBIF; the manifests list every GBIF
record id, museum, catalog number and source URL. The 8,623 photo records come from eight GBIF
datasets, all CC0, listed with counts in the references and in
`results/gbif_derived_dataset/` (note 30). Registered with GBIF as a derived dataset, doi:10.15468/dd.b7rfce (GBIF.org 2026). Embeddings and every result JSON are in
the repository, hashed in each pre-registration.

**Competing interests.** None. **Funding.** None.

**Use of AI tools.** Vision-language models were used as annotators: Qwen3-VL-8B-Instruct, a Meta
Perception Encoder and SigLIP v1 prompt ensemble, and Claude Sonnet (experiments 04, 08 and 09),
and Pixtral (08b), each behind a registered agreement gate (notes 14, 16, 21 to 24). I also used an
AI coding assistant (Claude, Anthropic) to write and run analysis code and to draft notes,
pre-registrations and parts of this text, under my direction. I designed the experiments, set
every decision rule before the runs, checked the results and the text, and take full
responsibility for the content.

**Compute.** One desktop (RTX 5090). The photo runs weren't timed. Embedding runs at about 690
images/s (DINOv2) and SAM 2 at 0.036 s per mask (note 13), so minutes per experiment; the VLM
annotation runs took longer.

**Ethics.** No human or animal subjects. Museum photos are public CC0 records; no locality finer
than state or county is reported.

---

## Figures and tables

| Item | File | Status |
|---|---|---|
| T1 | table in 5.1 | done |
| T2 | table in 5.2 | done |
| F1 | `results/figures/museum_photo_summary.png` | done |
| F2 | `results/figures/exp10_cutout_retained.png`, `exp10b_outline_retained.png` | supporting, done |
| F3 | `results/figures/paperb_f3_same_genus.png`: *Triarthrus*, FMNH and YPM, four specimens each, full photo, cutout and outline | done; selection rule fixed in `src/vision/plot_example_panel.py` before drawing (FMNH and YPM; the genus with the largest smaller-museum count; screen-ok photos; one per specimen group; seed 2026) |
| S1 | Screen sensitivity, `explore_screen_sensitivity.json` | done |

## References

- Beery, S., Van Horn, G. and Perona, P. 2018. Recognition in terra incognita. ECCV 2018, 456 to
  473. doi:10.1007/978-3-030-01270-0_28.
- Belrose, N. et al. 2023. LEACE: perfect linear concept erasure in closed form. NeurIPS 2023.
  arXiv:2306.03819.
- DeGrave, A. J., Janizek, J. D. and Lee, S.-I. 2021. AI for radiographic COVID-19 detection
  selects shortcuts over signal. Nature Machine Intelligence 3, 610 to 619.
  doi:10.1038/s42256-021-00338-7.
- Geirhos, R. et al. 2020. Shortcut learning in deep neural networks. Nature Machine Intelligence
  2(11), 665 to 673. doi:10.1038/s42256-020-00257-z.
- Hedrick, B. P. et al. 2020. Digitization and the future of natural history collections.
  BioScience 70(3), 243 to 251. doi:10.1093/biosci/biz163.
- Koh, P. W. et al. 2021. WILDS: a benchmark of in-the-wild distribution shifts. ICML 2021, PMLR
  139, 5637 to 5664.
- Liu, Z. and He, K. 2025. A decade's battle on dataset bias: are we there yet? ICLR 2025.
  arXiv:2403.08632.
- Oquab, M. et al. 2024. DINOv2: learning robust visual features without supervision.
  Transactions on Machine Learning Research (January 2024, Featured Certification).
  openreview.net/forum?id=a68SUt6zFt. arXiv:2304.07193.
- Ravi, N. et al. 2025. SAM 2: segment anything in images and videos. ICLR 2025. arXiv:2408.00714.
- Torralba, A. and Efros, A. A. 2011. Unbiased look at dataset bias. CVPR 2011, 1521 to 1528.
  doi:10.1109/CVPR.2011.5995347.
- Tschannen, M. et al. 2025. SigLIP 2: multilingual vision-language encoders with improved semantic
  understanding, localization, and dense features. arXiv:2502.14786.
- Zech, J. R. et al. 2018. Variable generalization performance of a deep learning model to detect
  pneumonia in chest radiographs: a cross-sectional study. PLOS Medicine 15(11), e1002683.
  doi:10.1371/journal.pmed.1002683.
- Zheng, P. et al. 2024. Bilateral reference for high-resolution dichotomous image segmentation.
  CAAI Artificial Intelligence Research 3, 9150038. doi:10.26599/AIR.2024.9150038.
- GBIF.org (7 December 2026). Derived dataset of 8,623 occurrence records from 8 datasets,
  accessed through the GBIF occurrence API. doi:10.15468/dd.b7rfce. Source datasets, with records
  used:
  - Invertebrate Paleontology Division, Yale Peabody Museum (2,461). doi:10.15468/nqheui.
  - Field Museum of Natural History (Geology) Fossil Invertebrates Collection (1,551).
    doi:10.15468/cjabhe.
  - NMNH Paleobiology Specimen Records (USNM) (1,204). doi:10.15468/7m0fvd.
  - Natural History Museum (London) Collection Specimens (1,036). doi:10.5519/qd.njtl6pgb.
  - Palaeontological collections, National Museum of Natural History Luxembourg (962).
    doi:10.15468/vbuvyu.
  - Paleobotany Division, Yale Peabody Museum (768). doi:10.15468/hpasyo.
  - Vertebrate Paleontology Division, Yale Peabody Museum (386). doi:10.15468/ym5axs.
  - LACM Invertebrate Paleontology (255). doi:10.15468/6nxzen.

---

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
