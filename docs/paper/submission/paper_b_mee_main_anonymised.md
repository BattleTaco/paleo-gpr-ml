# Frozen vision models name the museum: shortcut signals in fossil specimen photographs

Article type: Research Article

---

## Abstract

1. Museum photographs published to the Global Biodiversity Information Facility (GBIF) are the
   largest open source of real fossil images, and they are a natural training set for fossil
   recognition. Each photograph is also taken by one museum, with its own setup, preparation habits
   and holdings. I asked whether frozen vision models learn the fossil or the museum.
2. I embedded openly licensed fossil photographs (CC0 or CC BY 4.0) from six museums with frozen DINOv2-large and SigLIP 2 and
   read them with linear probes over specimen-grouped folds. Across fourteen pre-registered
   experiments I controlled for collection content at genus and species level and took the
   photograph apart: border, background, the fossil cut out on white, its outline, and a single
   shape number.
3. A class probe loses 0.29 [0.26, 0.30] and 0.32 [0.29, 0.33] balanced accuracy on a museum it
   has never seen. The museum stays readable inside a single genus (47 genera) and, for the two
   museums where it can be tested, inside a single species, so it is not which taxa a museum
   holds. The background alone keeps all of the museum signal, the fossil cut out on white keeps
   83 to 86% of it, and inside the cutout most of it is gross shape, which smoothing the outline
   barely touches and a convex hull keeps at 84 to 86%. A third model family, a ConvNeXt trained
   with class labels, gives the same verdict on all eight registered results. Four experiments
   failed their own quality gates and are reported as failed.
4. Why fossils from different museums differ in shape is left open: preparation, completeness and
   which pieces get photographed are all candidates. Anyone training on museum photographs should
   hold out whole museums when testing, and should not assume that cutting out the background
   removes the museum.

**Code and data for peer review.** The analysis code, the pre-registrations, the embeddings'
hashes and every result file are provided to reviewers as an anonymised archive uploaded with the
submission as `paperB_review_archive.zip` (file for review only). The photographs are public
occurrence media on GBIF, CC0 or CC BY 4.0 depending on the museum; the eight source datasets are cited in the Data sources section.

**Key-words:** dataset bias, DINOv2, domain shift, fossils, GBIF, museum collections, shortcut
learning, SigLIP 2

---

## 1 | INTRODUCTION

Natural history museums have photographed millions of specimens and published many of the images
openly through GBIF (Hedrick et al., 2020). For fossils, where field images with labels are rare,
these photographs are the obvious training data for a recognition model. But every photograph
comes from one institution. Each museum has its own camera setup, background, scale bars and
colour charts, its own way of preparing and trimming specimens, and its own holdings. A model
trained on such photographs could learn any of these instead of the fossil.

That kind of shortcut (Geirhos et al., 2020) is well documented elsewhere. Torralba and Efros
(2011) showed that classifiers can name the dataset an image came from, and Liu and He (2025)
found the same with modern networks. Camera-trap classifiers keyed on location (Beery et al.,
2018), and WILDS (Koh et al., 2021) made location and hospital shifts into benchmarks. In
radiology, models read the hospital (Zech et al., 2018) and markers on the image (DeGrave et al.,
2021). A museum plays the same role for specimen photographs, and digitised collections are moving
into analyses that use the images alone (Hedrick et al., 2020), which is where this bias would
enter. I'm not aware of a study that measures it for fossil photographs and then takes the
photograph apart to see where the museum signal lives.

This paper does both, with frozen embeddings and linear probes, so the question is what the
representation holds rather than what a fine-tuned model can learn. Every experiment was
registered before it ran, with its decision bars, and every later change is dated in its log.

The contributions are:

1. A measurement of museum identity in frozen DINOv2 and SigLIP 2 embeddings of fossil
   photographs, and of what it costs a class probe on an unseen museum, with every registered
   verdict checked on a third, label-trained model family.
2. Controls for collection content at genus and species level, showing the museum signal is not
   the taxa a museum holds.
3. A decomposition of the photograph: border, background, cutout, outline, and a single shape
   number.
4. The failed experiments, reported with the gates they failed, so others don't repeat them.

## 2 | MATERIALS AND METHODS

### 2.1 | Photographs

CC0 occurrence records with images from GBIF, fossil specimens only, from eight datasets (see Data
sources).

- *Pilot (experiments 04 to 06, 08, 09):* 15 macrofossil classes, 3697 photographs downloaded,
  with only six museums delivering images: the Field Museum of Natural History (FMNH), the Natural
  History Museum of Los Angeles County (LACM), the National Museum of Natural History Luxembourg
  (MNHNL), the Natural History Museum, London (NHMUK), the Smithsonian National Museum of Natural
  History (USNM) and the Yale Peabody Museum (YPM) (Note 14).
- *Genus-matched set (experiments 07, 10 to 12):* a second download, selected from record counts
  only, of genera that at least two of the six museums hold with 50 or more CC0 photographed
  specimens, 40 specimens per museum and genus, with no overlap with the pilot. 4926 photographs
  came down (Note 20).

**Photo-type filter.** A SigLIP 2 zero-shot filter drops register pages and label-only shots; it
kept 3481 of the pilot's 3697 photographs, and 193 of the 216 drops were NHMUK label photographs.
I couldn't audit 300 photographs by hand with confidence, so the audit used three AI annotators
(Section 2.6) on blind copies with a two-of-three vote, an amendment logged before any of them
ran. Precision 0.996, recall 0.993 (Note 14). Whether a human expert would agree is not tested.

**Specimen groups.** Photographs of one physical specimen must not straddle a split. A group is the
same museum and catalogue number, plus any two photographs whose DINOv2 embeddings reach cosine
0.97 (the threshold moved once from 0.95, as the registration allowed, after the annotators judged
the pairs on either side). One museum had attached the same file to many catalogue records; I kept
one copy of each. Experiment 04 has 3407 photographs in 3392 groups: YPM 1021, MNHNL 719, USNM 609,
FMNH 467, NHMUK 422, LACM 169 (Note 16). The genus-matched set has 4806 photographs after the same
filter and grouping, and 3757 photographs in 97 museum-genus cells across 47 genera after the
eligibility rule (20 specimen groups per cell, two museums per genus); brachiopods are 18 of the
47 genera (Note 20).

### 2.2 | Embeddings and probes

- **Embeddings.** Frozen `facebook/dinov2-large` (pooled, 1024-d) and
  `google/siglip2-so400m-patch14-384` (image features, 1152-d) (Oquab et al., 2024; Tschannen et
  al., 2025). Embeddings were hashed before any probe ran. No fine-tuning anywhere.
- **Third family (experiment 13).** Frozen ConvNeXt-Large trained with ImageNet-22k labels and
  fine-tuned on ImageNet-1k (Liu et al., 2022), `timm/convnext_large.fb_in22k_ft_in1k`, pooled
  1536-d features, through timm (Wightman, 2019) with its own evaluation transform. The same
  images, views, folds, seeds and bars as the original experiments, with their analysis code
  unchanged.
- **Probe.** Logistic regression, C = 1, balanced classes, StratifiedGroupKFold over specimen
  groups, five folds, five fold seeds.
- **Transfer.** A_in is class balanced accuracy with museums mixed; A_out is the same with the test
  museum left out of training; the gap G = A_in - A_out.
- **Museum signal.** Balanced accuracy (BA) of a museum probe inside a cell (a class, genus or
  species), normalised to P1n = (BA - 1/k) / (1 - 1/k) for k museums, so 0 is chance and 1 is
  perfect.
- **Ratios.** Each control is reported as the share of the museum signal it keeps: P1n under the
  control over P1n without it, on the same cells. 95% percentile bootstrap over cells, 10,000
  resamples. The same bars throughout: at least 0.80 with a lower bound above 0.50 means the
  control keeps the signal, under 0.50 means it removes most of it, in between is inconclusive.
- **Erasure.** LEACE (Belrose et al., 2023) erases linearly encoded concepts in closed form; I use
  it as one test of whether the museum can simply be projected out.

### 2.3 | Views of the photograph (experiments 10 to 10c)

Masks from SAM 2 (Ravi et al., 2025) passed a registered quality gate (0.96) on 1115 single-view
photographs in 19 genus cells. Views: the full photograph, the fossil cut out on white, the
background alone, a black silhouette of the outline, the outline smoothed, its convex hull, and a
box-free BiRefNet mask (Zheng et al., 2024) as a check on SAM's box prompt.

### 2.4 | Pre-registration

Each experiment has a pre-registration with its hypotheses, bars and how each outcome would read,
written and committed to a public version-controlled repository before it ran (link withheld for
anonymous review; the files are in the review archive under `docs/experiments/`). Deviations are
dated in each one's log. The project notes cited as Note N are in the same archive under
`docs/notes/`.

### 2.5 | Software

Probes and bootstraps used scikit-learn; embeddings used PyTorch, timm and the Hugging Face
model releases named above. The full environment is frozen in the review archive.

### 2.6 | Use of AI tools

Vision-language models were used as annotators, each behind a registered agreement gate:
Qwen3-VL-8B-Instruct, a Meta Perception Encoder and SigLIP v1 prompt ensemble, and Claude Sonnet 5.5
(Anthropic, `claude-sonnet-5-5`) for the photo-type audit and specimen-group thresholds (experiments 04, 08 and 09),
and Pixtral-12B for mask judging in experiment 04 and as the replacement annotator in 08b (Notes
14, 16, 21 to 24). I also used an AI coding assistant, Claude Code (Anthropic)
with Claude Opus 5.5 (`claude-opus-5-5`), to write and run analysis code and to draft notes, pre-registrations and parts of
this text, under my direction. The code it wrote is in the review archive; the commit history is
left out of it for anonymity and is public with the repository after review. I designed the experiments, set every decision rule before the
runs, checked the results and the text, and take full responsibility for the content, including
the code.

## 3 | RESULTS

### 3.1 | The museum is in the embedding, and it costs transfer (experiments 04 to 07)

**Table 1.** Balanced accuracy, or its excess over chance where marked, 95% CI over specimen
groups. The last column gives the project note with the full result.

| Experiment | Measure | DINOv2 | SigLIP 2 | Note |
|---|---|---|---|---|
| 04 | Class, museums mixed (A_in) | 0.76 [0.74, 0.77] | 0.77 [0.75, 0.78] | 16 |
| 04 | Class, test museum unseen (A_out) | 0.47 [0.46, 0.50] | 0.44 [0.43, 0.47] | 16 |
| 04 | Gap G | 0.29 [0.26, 0.30] | 0.32 [0.29, 0.33] | 16 |
| 04 | Museum inside a class (excess over chance) | 0.57 [0.56, 0.58] | 0.67 [0.66, 0.67] | 16 |
| 05 | Museum from the middle 70% only (excess over chance) | 0.56 [0.55, 0.58] | 0.62 [0.61, 0.63] | 18 |
| 06 | A_out change after erasing museum directions (LEACE) | -0.019 [-0.032, -0.005] | -0.008 [-0.025, 0.007] | 19 |
| 07 | Museum inside one genus (excess over chance, 47 genera) | 0.44 [0.43, 0.44] | 0.49 [0.49, 0.50] | 20 |
| 07 | Same, as balanced accuracy (exploratory, no CI) | 0.93 | 0.98 | 20 |
| 07 | Genus gap G_genus | 0.35 [0.33, 0.36] | 0.41 [0.39, 0.42] | 20 |

A class probe loses about 0.3 balanced accuracy on a museum it has never seen (04); predicting
class from the museum alone gets 0.145 against a chance of 0.067, so the class mix per museum
explains little of A_in. The museum is readable without the photograph border (05). Erasing its
linear directions doesn't help transfer, and a nearest-neighbour probe still reads the museum
after erasure (06, exploratory). And it's as readable when every photograph is the same genus
(07). So the museum signal isn't only the border, can't be removed by a linear projection, and
isn't which genera a museum holds.

### 3.2 | Where it lives (experiments 10 to 12)

Fig. 1 puts every registered ratio from experiments 10 to 12 on one axis, and Table 2 gives them
with their verdicts.

![Fig. 1](../../../results/figures/museum_photo_summary.png)

**FIGURE 1** Share of the museum signal each registered control keeps, experiments 10 to 12, for
DINOv2 and SigLIP 2 (and, for 10c, the single shape feature), as ratios of normalised probe scores
with 95% bootstrap intervals. Dashed lines mark the registered bars at 0.50 and 0.80, and the
shaded band between them is inconclusive. Hollow markers are inconclusive or not decided.

**Table 2.** Share of the museum signal kept, 95% CI.

| Experiment | Control | DINOv2 | SigLIP 2 | Verdict | Note |
|---|---|---|---|---|---|
| 10 | Fossil cut out on white / full photograph | 0.86 [0.79, 0.93] | 0.83 [0.78, 0.88] | M1 refuted | 25 |
| 10 | Background only / full photograph | 1.09 [1.02, 1.16] | 1.00 [0.98, 1.02] | M2 supported | 25 |
| 10b | Smoothed outline / SAM outline | 0.93 [0.81, 1.07] | 0.96 [0.89, 1.02] | O1 refuted | 26 |
| 10b | Convex hull / SAM outline | 0.86 [0.75, 1.00] | 0.84 [0.78, 0.91] | O2 supported | 26 |
| 10c | Box-free elongation / SAM elongation (one feature) | 0.72 [0.38, 1.15] | | E2 inconclusive | 27 |
| 11 | One species / its genus (14 cells) | 0.95 [0.90, 1.00] | 1.00 [0.98, 1.02] | S1 supported | 28 |
| 12 | One species in one state / that species (seven cells) | 1.00 [0.93, 1.07] | 1.01 [1.00, 1.03] | not decided | 29 |

M1 was registered as "the setup carries most of the museum signal" (cutout ratio at most 0.50), so
refuted means the cutout kept most of it. Cutting the fossil out keeps 83 to 86% of the museum
signal, and the background alone keeps all of it. So the setup names the museum on its own, and so
does the fossil without its setup.

Experiment 10b asks where in the cutout. A black silhouette of the outline alone keeps 0.65 to
0.78 of the full photograph's museum signal (exploratory, Note 25). Smoothing that outline keeps 93
to 96% of the silhouette's signal, and a convex hull keeps 84 to 86%. It's in gross shape, and a
single number, elongation, carries much of it (exploratory: an ellipse keeps 0.75 and 0.84).
Experiment 10c checks that this isn't SAM's box prompt drawing the shape: a box-free segmenter
(BiRefNet) gives the same elongation per photograph (Spearman 0.90), and the per-genus ratio is
inconclusive only because 54 YPM photographs are rock close-ups where neither mask is a fossil.
Without them it's 1.00 [0.78, 1.26], post hoc.

A post hoc screen (10c) flagged 56 rock close-ups (54 YPM) and 95 photographs where BiRefNet and
SAM disagree (IoU under 0.5, 71 YPM). Dropping both (964 photographs, 13 cells) keeps every ratio
in Table 2 on the same side of its bars: cutout 0.89 and 0.89, hull 0.88 and 0.88 (Table S1).

Fig. 2 shows what the views look like for one genus, *Triarthrus*, with four FMNH and four YPM
specimens drawn at random under a rule fixed before drawing. In this draw the FMNH slabs are
compact (elongation 0.11 to 0.23) and the YPM ones longer (0.44 to 0.88), and the backgrounds
differ at a glance. Eight photographs are an illustration, not evidence; the evidence is Table 2.

![Fig. 2](../../../results/figures/paperb_f3_same_genus.png)

**FIGURE 2** One genus, *Triarthrus*, four FMNH and four YPM specimens drawn at random under a rule
fixed before drawing, shown as the full photograph, the cutout and the outline silhouette, with
each specimen's elongation. Photographs are CC0 occurrence media from GBIF.

Experiments 11 and 12 ask whether the fossil part is collection content. Inside one species the
museum is named as well as inside its genus (11), so it isn't the species mix. Inside one species
from one state the numbers say the same (12), but that test had seven cells against a registered
guard of eight, so it's not decided. GBIF records for the two museums share only state and county;
county left two cells.

### 3.3 | A third model family (experiment 13)

Every verdict above was decided on a self-supervised model and a model trained against text. To
check that none of them is one kind of model's quirk, I registered a third family, a convolutional
network trained with class labels, and fixed in advance that a single verdict going the opposite
way on it would count against the paper's claims. None did. ConvNeXt gives the same verdict as
DINOv2 and SigLIP 2 on all eight registered results (04 P1 and P2, 07 M1 and M3, 10 M1 and M2, 10b
O2, 11 S1), and on three more that were reported but not used for this check (Note 31). Experiment 07 M2, whether matching the genus removes much of the museum signal, was inconclusive on all three models. Experiment 10b O1, whether smoothing the outline removes it, was refuted on all three. Experiment 10b O3, whether a second segmenter's outline (GrabCut) carries the museum too, was supported on all three, though that is a weak check because GrabCut started from SAM's box.

**Table 3.** Experiment 13 next to the two original backbones, 95% CI.

| Measure | ConvNeXt | DINOv2 | SigLIP 2 |
|---|---|---|---|
| 04, gap G | 0.36 [0.33, 0.37] | 0.29 [0.26, 0.30] | 0.32 [0.29, 0.33] |
| 10, cutout / full photo | 0.88 [0.83, 0.93] | 0.86 [0.79, 0.93] | 0.83 [0.78, 0.88] |
| 10, background / full photo | 0.94 [0.86, 1.00] | 1.09 [1.02, 1.16] | 1.00 [0.98, 1.02] |

A label-trained network is, if anything, a little more exposed: it loses more on an unseen museum
and keeps a little more of the museum in a cutout. ImageNet labels never name a museum, so it had
no reason to learn one on purpose.

### 3.4 | What failed

**Table 4.** Experiments that failed their own registered gates.

| Experiment | What it asked | Why it isn't a result |
|---|---|---|
| 08, setup attributes | Which of six setup attributes (background, scale, colour chart, label, fill, views) carry the museum | The annotator agreement gate failed on every attribute (kappa 0.01 to 0.45) |
| 08b, rerun with a second VLM | Same, annotator B swapped for Pixtral | Only "views" passed the gate |
| 09, background swap | Does a fossil pasted onto another museum's background read as that museum | Mask gate failed (0.68 against 0.70); most failures were multi-specimen photographs |
| 09b, swap on single views | Same, on single-view photographs | A blind hand-check found the composites visibly edited (0.77 against 0.50), so the swap isn't clean |

They stay in the review archive with their notes (21 to 24). The lesson I'd pass on: setup
attributes are hard to label consistently, even for strong vision-language models (VLMs), and a
pasted background is easy to spot.

## 4 | DISCUSSION

The practical point is about evaluation. A fossil classifier trained and tested on photographs
from the same museums can look good while partly reading the museum. The gap here, about 0.3
balanced accuracy, is large enough to change what a reader concludes about a model. Testing on a
held-out museum is cheap and should be routine. So should grouping photographs by specimen,
because one museum attached one file to many catalogue records.

The second point is that the obvious fix doesn't work. Cutting the fossil out of its background
keeps most of the museum signal, and erasing the museum's linear directions doesn't help a class
probe transfer. What's left sits in the fossil's gross shape. I can think of reasons a museum's
fossils would differ in shape within one species: how specimens are prepared and trimmed, how
complete the collected material is, which pieces of a slab get photographed. I haven't tested any
of them, and the paper makes no claim about which it is.

The third is scope. Experiments 11 and 12 are almost all FMNH against YPM, because those are the
museums whose holdings overlap at species level in GBIF. Whether other museum pairs differ in the
same way is open.

### 4.1 | Limitations

- **Six museums, mostly two below genus level.** Experiments 11 and 12 are almost all FMNH against
  YPM.
- **Locality.** GBIF records share only state and county across the two museums. Locality finer
  than a state isn't ruled out, and formation is too sparsely recorded to test (experiment 12).
- **Frozen embeddings and linear probes.** Fine-tuned models may lean on the museum more or less.
- **Three backbone families, all frozen.** Self-supervised, language-supervised and
  label-supervised models agree on every verdict; other architectures and fine-tuned models are
  untested.
- **AI annotators.** The photo-type audit and specimen-group thresholds were judged by AI
  annotators with registered gates, not by a human expert.
- **Cause not identified.** Why shapes differ between museums is not tested.
- **Registration.** Registered in a public version-controlled repository before each run, not in
  a third-party registry.
- **One author.**

### 4.2 | Ethics

No human or animal subjects. Museum photographs are public GBIF media, CC0 or CC BY 4.0; no locality finer than
state or county is reported.

---

## REFERENCES

Beery, S., Van Horn, G., & Perona, P. (2018). Recognition in terra incognita. In *Proceedings of
the European Conference on Computer Vision (ECCV)* (pp. 456-473).
https://doi.org/10.1007/978-3-030-01270-0_28

Belrose, N., et al. (2023). LEACE: Perfect linear concept erasure in closed form. In *Advances in
Neural Information Processing Systems 36 (NeurIPS 2023)*. https://arxiv.org/abs/2306.03819

DeGrave, A. J., Janizek, J. D., & Lee, S.-I. (2021). AI for radiographic COVID-19 detection
selects shortcuts over signal. *Nature Machine Intelligence*, 3, 610-619.
https://doi.org/10.1038/s42256-021-00338-7

Geirhos, R., et al. (2020). Shortcut learning in deep neural networks. *Nature Machine
Intelligence*, 2(11), 665-673. https://doi.org/10.1038/s42256-020-00257-z

GBIF.org (7 December 2026). *Derived dataset of 8,623 occurrence records from 8 datasets,
accessed through the GBIF occurrence API.* [DOI withheld for anonymous review]

Hedrick, B. P., et al. (2020). Digitization and the future of natural history collections.
*BioScience*, 70(3), 243-251. https://doi.org/10.1093/biosci/biz163

Koh, P. W., et al. (2021). WILDS: A benchmark of in-the-wild distribution shifts. In *Proceedings
of the 38th International Conference on Machine Learning*, PMLR 139 (pp. 5637-5664).

Liu, Z., Mao, H., Wu, C.-Y., Feichtenhofer, C., Darrell, T., & Xie, S. (2022). A ConvNet for the
2020s. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition
(CVPR)* (pp. 11976-11986). https://doi.org/10.1109/CVPR52688.2022.01167

Liu, Z., & He, K. (2025). A decade's battle on dataset bias: Are we there yet? In *International
Conference on Learning Representations (ICLR 2025)*. https://arxiv.org/abs/2403.08632

Oquab, M., et al. (2024). DINOv2: Learning robust visual features without supervision.
*Transactions on Machine Learning Research*. https://openreview.net/forum?id=a68SUt6zFt

Ravi, N., et al. (2025). SAM 2: Segment anything in images and videos. In *International
Conference on Learning Representations (ICLR 2025)*. https://arxiv.org/abs/2408.00714

Torralba, A., & Efros, A. A. (2011). Unbiased look at dataset bias. In *Proceedings of the IEEE
Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 1521-1528).
https://doi.org/10.1109/CVPR.2011.5995347

Tschannen, M., et al. (2025). SigLIP 2: Multilingual vision-language encoders with improved
semantic understanding, localization, and dense features. *arXiv*.
https://arxiv.org/abs/2502.14786

Wightman, R. (2019). *PyTorch Image Models* [Computer software]. GitHub.
https://github.com/huggingface/pytorch-image-models

Zech, J. R., et al. (2018). Variable generalization performance of a deep learning model to detect
pneumonia in chest radiographs: A cross-sectional study. *PLOS Medicine*, 15(11), e1002683.
https://doi.org/10.1371/journal.pmed.1002683

Zheng, P., et al. (2024). Bilateral reference for high-resolution dichotomous image segmentation.
*CAAI Artificial Intelligence Research*, 3, 9150038. https://doi.org/10.26599/AIR.2024.9150038

## DATA SOURCES

Photographs come from the following GBIF datasets, with the number of records used. All records are CC0. Photographs from FMNH, USNM and YPM are
CC0; photographs from LACM, MNHNL and NHMUK are CC BY 4.0 and are credited here to their rights
holders: the Natural History Museum of Los Angeles County, the National Museum of Natural History
Luxembourg, and the Trustees of the Natural History Museum, London.

Field Museum of Natural History (Geology) Fossil Invertebrates Collection (1,551 records).
https://doi.org/10.15468/cjabhe

Invertebrate Paleontology Division, Yale Peabody Museum (2,461 records).
https://doi.org/10.15468/nqheui

LACM Invertebrate Paleontology (255 records). https://doi.org/10.15468/6nxzen

Natural History Museum (London) Collection Specimens (1,036 records).
https://doi.org/10.5519/qd.njtl6pgb

NMNH Paleobiology Specimen Records (USNM) (1,204 records). https://doi.org/10.15468/7m0fvd

Palaeontological collections, National Museum of Natural History Luxembourg (962 records).
https://doi.org/10.15468/vbuvyu

Paleobotany Division, Yale Peabody Museum (768 records). https://doi.org/10.15468/hpasyo

Vertebrate Paleontology Division, Yale Peabody Museum (386 records).
https://doi.org/10.15468/ym5axs

## SUPPORTING INFORMATION

**Table S1.** Sensitivity of the experiment 10 and 10b ratios to dropping rock close-ups and photographs
where BiRefNet and SAM disagree (`results/experiment_10c/explore_screen_sensitivity.json` in the
review archive).

| Model | Photographs used | n (cells) | Cutout / full | Background / full | Smoothed / outline | Hull / outline |
|---|---|---|---|---|---|---|
| DINOv2 | All photographs | 1115 (19) | 0.86 [0.79, 0.93] | 1.09 [1.02, 1.16] | 0.93 [0.81, 1.07] | 0.86 [0.75, 1.00] |
| DINOv2 | Without rock close-ups | 1059 (16) | 0.88 [0.81, 0.96] | 1.10 [1.00, 1.19] | 0.85 [0.68, 1.02] | 0.85 [0.72, 1.01] |
| DINOv2 | Without close-ups or segmenter disagreement | 964 (13) | 0.89 [0.82, 0.96] | 1.10 [0.98, 1.21] | 0.93 [0.75, 1.10] | 0.88 [0.76, 1.03] |
| SigLIP 2 | All photographs | 1115 (19) | 0.83 [0.78, 0.88] | 1.00 [0.98, 1.03] | 0.96 [0.89, 1.02] | 0.84 [0.78, 0.91] |
| SigLIP 2 | Without rock close-ups | 1059 (16) | 0.86 [0.80, 0.91] | 1.00 [0.98, 1.03] | 0.92 [0.84, 1.00] | 0.80 [0.72, 0.87] |
| SigLIP 2 | Without close-ups or segmenter disagreement | 964 (13) | 0.89 [0.84, 0.94] | 1.01 [0.99, 1.03] | 0.95 [0.86, 1.03] | 0.88 [0.79, 0.95] |
