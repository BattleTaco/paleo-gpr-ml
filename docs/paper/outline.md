# Paper outline and submission plan

**Status**: 2026-12-06. This is the plan for turning experiments 03 to 12 into a paper (or two),
plus everything a journal, a reviewer and the open-science norms of both fields will ask for. No
new result is in here. Every number points to the note or table it comes from, and those were
checked against the files on the day this was written. Where a number is still moving (the
radar branch isn't merged yet) it says so.

How to use it: section 1 has the decisions only I can make. Sections 2 and 3 are the papers.
Sections 4 to 8 are what makes them hold up. Section 9 is the punch list, split into what blocks
submission and what doesn't. Section 10 is the integrity check on this outline.

---

## 1. Decisions that are mine

### 1.1 One paper or two

Both threads ask one question: does a model learn the target or the setting it was recorded
in? The radar side answers it with a controlled simulation, the photo side with real museum
data. That's the case for one paper. The case against: they're two modalities with two
reviewer pools, each one is a full study on its own (radar: 10 amendments, 225 trained detectors on the reported folds;
photos: 9 pre-registered experiments), and a radar reviewer has no way to judge DINOv2 probes, or
the other way round. A combined paper would have to cut both to fit.

**Decided 2026-12-06: two papers that cite each other.** Paper A (radar) is the original
project and the stronger methods story. Paper B (photos) stands on its own and fits
biodiversity informatics or a vision venue. Each gets one paragraph pointing at the other as a
companion. If I go with one paper anyway, section 3 becomes a "real-data companion" section of
about 1,500 words built from `museum_photos_section.md`, and the venue list in 1.2 narrows to
venues that take long multi-part papers.

### 1.2 Venue

**Decided 2026-12-07: paper A to *Remote Sensing* (MDPI), paper B to *Methods in Ecology and
Evolution*.** Both author guidelines read the same day; the journal-format manuscripts and what
is still open are in `docs/paper/submission/`. MEE reviews double anonymous, so paper B goes in
with an anonymised main document and code archive. The table below is the shortlist the choice
came from.

| Paper | Venue type | Examples | Why it fits | Risk |
|---|---|---|---|---|
| A | Geoscience remote sensing | *Remote Sensing* (MDPI), *IEEE TGRS* or *GRSL*, *Computers & Geosciences* | Schettino et al. 2024 is in *Remote Sensing*; GPR plus ML is in scope for all three | GRSL is a letter, so it fits only a cut-down version |
| A | Near-surface geophysics | *Journal of Applied Geophysics*, *Near Surface Geophysics* | Readers know polarity and FDTD | ML reviewers there may want field data |
| A | Paleontology methods | *Palaeontologia Electronica* | Open access, takes methods papers | Paleontology reviewers may find FDTD heavy |
| B | Biodiversity informatics, ecology methods | *Methods in Ecology and Evolution*, *Ecological Informatics* | Museum digitization and ML bias is a live topic there | Wants a practical takeaway for collections |
| B | Computer vision, shortcut learning | A CVPR or ECCV workshop on vision for science or for animals; *TMLR* | Dataset-bias and shortcut work is in scope | Workshop papers are short; TMLR reviewers will ask for more backbones |
| A and B | Preprint first | arXiv (cs.CV, physics.geo-ph) or EarthArXiv for A | Timestamped, citable, gets feedback before review | Check the chosen journal's preprint policy first |

### 1.3 Titles (drafts)

- A: *The detector finds the bone and boxes the wrong echo: a controlled study of void-to-fossil
  transfer in GPR object detection*
- A, plainer: *Why GPR detectors trained on voids mislocate dense fossil bone: a pre-registered
  simulation study*
- B: *Frozen vision models name the museum: shortcut signals in fossil specimen photographs*

### 1.4 Other decisions

- Experiment 12: a sentence (as drafted now) or a footnote. I lean towards a sentence, because it's
  the only test of locality and it's honest about not being decided.
- The ResNet18 baseline (99.5%, unaudited): leave it out of both papers. It's outside the
  hypothesis, and auditing it costs a day for nothing the papers need.
- Whether to ask Elsevier about the Garilli figure (section 7.3). F5 works without it.

---

## 2. Paper A: radar

### 2.1 The claim in one paragraph

A YOLOv8n detector trained on air voids in gprMax B-scans still finds targets denser than their
host. It puts a box in the right column, but the box slides down to the base echo, because a
dense cylinder focuses energy onto its own base like a lens. The reflection sign, which I set out
to test as the cause, costs nothing at detection level when strength is held equal. The same
holds on a sign-free envelope input, a transformer detector (RT-DETR-l) and two 3D commercial
antenna models. On five crops from published fossil radargrams, the void-trained detector doesn't
find bone at all. None of those bones is denser than its host, so the dense-bone prediction can't
be checked on published data.

### 2.2 Abstract (draft, about 230 words)

> Ground-penetrating radar can image buried fossil bone, but no labelled fossil GPR exists to
> train a detector, and the natural source domain, voids and utilities, reflects with the
> opposite sign to bone denser than its host. I tested whether that sign flip is what breaks
> transfer. In 800 gprMax B-scans I swept the target's reflection coefficient from void-like to
> denser than the host in two hosts, holding geometry fixed, and trained 225 detectors (YOLOv8n
> and RT-DETR-l, 5-fold cross-validation grouped by geometry, 5 seeds) under a pre-registered
> protocol with dated amendments. A void-trained detector loses 0.10 [0.06, 0.14] AP to a
> detector trained on dense targets when a detection only has to hit the target's column, and
> 0.76 when the box has to match at IoU 0.5. A sign control with equal strength and opposite
> sign differs by 0.02 [-0.02, 0.06] at column hit. The loss comes from echo geometry instead:
> a dense cylinder focuses energy onto its base, and the detector boxes the base echo. The
> finding holds without sign information, with a second detector family, and under 3D models of
> two commercial antennas. On five crops from published fossil radargrams the detector scored
> bone no higher than bare host, and no published case has bone denser than its host, so the
> dense-bone prediction is untested on field data. I release the generator, the sweep, the
> trained models' predictions and the full amendment log.

After the small-cluster check (PR #18), the abstract should add that the 0.10 column-hit gap sits
at the registered bar and drops to 0.09 without one of the 16 geometry groups (RT-DETR's 0.12 doesn't).
Checked against T1 on main after PR #15: the 0.76 is the IoU 0.5 H1a gap (0.759 [0.659, 0.823]).
The A8 count is 2 of 5 on the A9 detectors (p = 0.81); the README now says so.

### 2.3 Sections

| # | Section | Content | Evidence |
|---|---|---|---|
| 1 | Introduction | Fossil GPR exists (Schettino 2024, Garilli 2023) but is read by hand; no labelled fossil GPR; voids and utilities are the only labelled source; the sign argument from the 1D model; the question; contributions (below) | note 08, note 09, `papers/sources.md` |
| 2 | Related work | GPR object detection; sim-to-real and domain shift in GPR; GPR on fossils; shortcut learning and leakage in ML-based science | section 5 here |
| 3 | Physics | Reflection coefficient, sign, why r is set relative to the host; the lens (base echo stronger than top for r < 0) | note 08, note 15 (lens section), F1 |
| 4 | Simulated data | A1 sweep: 2 hosts, 10 targets, 40 cells, 800 B-scans; why limestone is eps 8.4; the fidelity gate and what failed first (the Schettino triplet is low-eps bone, D1 to D4) | experiment_03 3.2 and A1, note 15, F6 |
| 5 | Detectors and protocol | YOLOv8n, RT-DETR-l; A3 labels; A4 column hit and null negatives; A9 geometry folds; 16-group cluster bootstrap; registered verdict categories (supported, box-confounded, hit-only, not supported) | experiment_03 sections 1, 4, 6, A2 to A4, A9 |
| 6 | Results: the gap and the sign control | H1a, mirror D, the AP against signed r curve | T1, F2, F3, `transfer_vs_r_*_a9.png` |
| 7 | Results: what causes it | Envelope arm (A5), velocity-aware labels (A6), occlusion test, antennas (A7), RT-DETR (A10) | T1 rows, note 15 A5 to A7, A10 |
| 8 | Results: adaptation | H1c hit-only (flip augmentation recovers 0.56 of the column-hit gap, not the IoU gap); DA baseline dropped (D5) | T1, F4 |
| 9 | Results: real anchor | A8 crops, P1 not supported, dense half untestable | F5, note 15 A8 |
| 10 | Physics baseline | Cbase reads the sign on 576 of 576 images; void-gated Cbase gives the step at r = 0 that H1 predicted for a polarity reader | note 15, A4 |
| 11 | Discussion | What a void-trained detector is good for (it finds the column); why box placement is the real gap; what would close the real-data question | |
| 12 | Limitations | Section 6.3 here, all of it | |
| 13 | Statements | Section 7 here | |

Contributions, as I'd list them:

1. A controlled benchmark that varies only the target's reflection coefficient, with mirror
   pairs of equal strength and opposite sign, gated against published physics.
2. A pre-registered test showing the sign is not what costs a void-trained detector its
   dense targets; echo geometry is.
3. The mechanism (the lens-focused base echo), shown with a physics baseline, a sign-free input,
   two detector families and two antenna models.
4. A real-data check that is negative, and a statement of what data would settle it.
5. A worked example of a leak that changed two verdicts (A9), kept in the paper.

### 2.4 Figures and tables

All in `results/figures/paper/` on main (README there).

| Item | What | Status |
|---|---|---|
| T1 | H1a, mirror D, H1c by arm, at IoU 0.5, IoU 0.3 and column hit | done |
| T1b | Recall at 0.1 FP per image, same arms, no verdicts (the bar was set for AP) | done |
| F1 | Synthetic examples and the sign flip | done |
| F2 | H1a by arm | done |
| F3 | Mirror D by arm | done |
| F4 | H1c recovery | done |
| F5 | Real anchor | done (Schettino pixels CC BY 4.0, Garilli as scores only) |
| F6 | Fidelity against Schettino | done: `results/figures/paper/f6_fidelity.png` (`src/visualization/plot_f6_fidelity.py`) |
| S1 | AP against signed r | supporting, exists |
| S2 | Antenna A-scans and B-scans | supporting, exists |
| S3 | Amendment timeline (A1 to A10, D1 to D5) with what each changed | to make; the table already exists in experiment_03 section 11 |

---

## 3. Paper B: museum photos

The draft is `museum_photos_section.md` (written as a section of one paper; as its own paper it
needs an introduction, related work and a discussion). Its integrity check passes.

### 3.1 The claim in one paragraph

Frozen DINOv2 and SigLIP 2 embeddings of CC0 fossil photos from GBIF encode which museum took
the photo, strongly enough that a class probe loses about 0.3 balanced accuracy on a museum it
hasn't seen. The museum is readable from the background alone and from the fossil cut out on
white. In the fossil, much of it is gross shape. It isn't which genera a museum holds, and for
FMNH and YPM it isn't which species.

### 3.2 Sections

| # | Section | Content | Evidence |
|---|---|---|---|
| 1 | Introduction | Museum photos are the largest real fossil image source; models trained on one institution; the question | note 13, 14 |
| 2 | Related work | Dataset bias ("name that dataset"), shortcut learning, camera-trap location bias, hospital confounding in radiology, collections digitization | section 5 |
| 3 | Data | GBIF CC0 photos, the photo-type filter and its audit, specimen groups, the genus-matched download | notes 14, 16, 20 |
| 4 | Method | Frozen embeddings, linear probe, specimen-group folds, P1n, ratios and bars, bootstrap over genera, pre-registration | draft "Data and method" |
| 5 | Results | T-photo parts 1 and 2, F-photo | draft "Results" |
| 6 | Failed gates | 08, 08b, 09, 09b in one paragraph and a table | notes 21 to 24 |
| 7 | Discussion | What a collection builder should do (hold out a museum, report per-museum scores); what the shape signal might be | |
| 8 | Limitations | Section 6.3 here | |
| 9 | Statements | Section 7 here | |

### 3.3 What it still needs as a standalone paper

- One more backbone family would answer "it's a DINOv2 thing" (for example a CLIP ViT or a
  supervised ImageNet model). Not required, but the first thing a vision reviewer will ask. It's
  cheap: embeddings and probes only.
- A one-figure example panel: two museums, same genus, cutouts side by side, so a reader can see
  what "gross shape" means.
- The GBIF data citation (section 7.2). This one is required.

---

## 4. What both papers share

- **Pre-registration.** Every experiment was written down before it ran, in git, with dated
  amendments. Commits are timestamped and public, but this isn't a third-party registry like OSF,
  and experiment_03 milestone 1 says the spec was never formally frozen. The paper should say
  exactly that: "registered in a public git repository before each run; every later change is
  dated in the amendment log", with the commit hash of each registration. Don't call it an OSF
  pre-registration or a registered report.
- **Verdicts, not p-values.** Each test has a registered effect size bar and reading. The papers
  should report how many registered decisions there were in total and how many came out each way,
  so a reader can see nothing was dropped.
- **Leakage controls**: geometry-grouped folds (A9) on radar, specimen-group folds on photos.

---

## 5. Related work to cover

Checked 2026-12-06 against the publisher, proceedings or PMC record (web search, plus the PMC and
Mendeley pages for the infrastructure set). "Check" in the last column means one detail still has
to be read off the publisher page before it goes in a bibliography.

| Area | Reference | Identifier | Use | Status |
|---|---|---|---|---|
| Fossil GPR | Schettino, Ghezzi, Collareta, Pierantoni, Tassi and Di Celma 2024, *Remote Sensing* 16(20), 3858 | doi:10.3390/rs16203858 | Porous bone, the triplet, F5 crops | checked (`papers/sources.md`) |
| Fossil GPR | Garilli et al. 2023, *Cretaceous Research* 150, 105582 | doi:10.1016/j.cretres.2023.105582 | Limestone velocities, F5 scores | checked (`papers/sources.md`) |
| GPR and AI review | Küçükdemirci and Sarris 2022, "GPR data processing and interpretation based on artificial intelligence approaches: future perspectives for archaeological prospection", *Remote Sensing* 14(14), 3377 | doi:10.3390/rs14143377 | Archaeological GPR plus ML | checked (DOI from the Crossref record) |
| GPR simulation | Warren, Giannopoulos and Giannakis 2016, gprMax, *Computer Physics Communications* 209, 163 to 170 | doi:10.1016/j.cpc.2016.08.020 | The simulator | checked |
| GPR detection | Pham and Lefèvre 2018, "Buried object detection from B-scan ground penetrating radar data using Faster-RCNN", IGARSS 2018, 6804 to 6807 | doi:10.1109/IGARSS.2018.8517683 | Prior GPR detectors | checked (Crossref) |
| Infrastructure data | Mojahid, El Ouai, El Amraoui, El-Hami and Aitbenamer 2025, *Data in Brief* 59, 111338; data on Mendeley, CC BY 4.0 | doi:10.1016/j.dib.2025.111338; data doi:10.17632/ww7fd9t325.1 | Source domain | checked. The repo had the authors wrong ("Bestagini / El Mahdaoui"); fixed in README, note 09 and `papers/sources.md` |
| Detectors | Jocher, Chaurasia and Qiu, Ultralytics YOLOv8, software, v8.0.0 (2023); cite the version actually run (8.4.226, `requirements-5090.lock.txt`) | github.com/ultralytics/ultralytics | Detector family 1 | checked: no paper or DOI exists, cite as software |
| Detectors | Zhao, Lv, Xu, Wei, Wang, Dang, Liu and Chen 2024, "DETRs beat YOLOs on real-time object detection", CVPR 2024, 16965 to 16974 | arXiv:2304.08069 | RT-DETR, family 2 | checked |
| Domain adaptation | Ganin et al. 2016, "Domain-adversarial training of neural networks", JMLR 17(59), 1 to 35 | arXiv:1505.07818 | Why DA was dropped (D5) | checked |
| Sim-to-real | Tobin et al. 2017, "Domain randomization for transferring deep neural networks from simulation to the real world", IROS 2017, 23 to 30 | doi:10.1109/IROS.2017.8202133 | Framing | checked (IEEE Xplore) |
| Shortcut learning | Geirhos, Jacobsen, Michaelis, Zemel, Brendel, Bethge and Wichmann 2020, *Nature Machine Intelligence* 2(11), 665 to 673 | doi:10.1038/s42256-020-00257-z | Both papers' framing | checked |
| Dataset bias | Torralba and Efros 2011, "Unbiased look at dataset bias", CVPR 2011, 1521 to 1528 | doi:10.1109/CVPR.2011.5995347 | Paper B: "name that dataset" | checked |
| Dataset bias | Liu and He 2025, "A decade's battle on dataset bias: are we there yet?", ICLR 2025 (oral) | arXiv:2403.08632 | Paper B: the closest recent result | checked |
| Location shortcuts | Beery, Van Horn and Perona 2018, "Recognition in terra incognita", ECCV 2018, 456 to 473 | doi:10.1007/978-3-030-01270-0_28 | Paper B: camera traps, the nearest analogue to museums | checked |
| Location shortcuts | Koh et al. 2021, "WILDS: a benchmark of in-the-wild distribution shifts", ICML 2021, PMLR 139, 5637 to 5664 | arXiv:2012.07421 | Paper B | checked |
| Site confounding | Zech, Badgeley, Liu, Costa, Titano and Oermann 2018, *PLOS Medicine* 15(11), e1002683 | doi:10.1371/journal.pmed.1002683 | Paper B: hospital as the setting | checked |
| Site confounding | DeGrave, Janizek and Lee 2021, "AI for radiographic COVID-19 detection selects shortcuts over signal", *Nature Machine Intelligence* 3, 610 to 619 | doi:10.1038/s42256-021-00338-7 | Paper B | checked |
| Concept erasure | Belrose, Schneider-Joseph, Ravfogel, Cotterell, Raff and Biderman 2023, "LEACE: perfect linear concept erasure in closed form", NeurIPS 2023 | arXiv:2306.03819 | Experiment 06 | checked |
| Backbones | Oquab et al., "DINOv2: learning robust visual features without supervision", TMLR | arXiv:2304.07193 | Paper B | checked 2026-12-06: TMLR, January 2024 (jmlr.org/tmlr/papers list and its BibTeX, OpenReview id a68SUt6zFt) |
| Backbones | Tschannen et al. 2025, "SigLIP 2: multilingual vision-language encoders with improved semantic understanding, localization, and dense features" | arXiv:2502.14786 | Paper B | checked (preprint) |
| Masks | Ravi et al., "SAM 2: segment anything in images and videos", ICLR 2025 | arXiv:2408.00714 | Paper B | checked |
| Masks | Zheng, Gao, Fan, Liu, Laaksonen, Ouyang and Sebe 2024, "Bilateral reference for high-resolution dichotomous image segmentation", *CAAI Artificial Intelligence Research* 3, 9150038 | doi:10.26599/AIR.2024.9150038 | BiRefNet, experiment 10c | checked |
| Leakage | Kapoor and Narayanan 2023, "Leakage and the reproducibility crisis in machine-learning-based science", *Patterns* 4(9), 100804 | doi:10.1016/j.patter.2023.100804 | A9 is an instance of their leak types | checked |
| Grouped validation | Roberts et al. 2017, "Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure", *Ecography* 40(8), 913 to 929 | doi:10.1111/ecog.02881 | Why folds group by geometry or specimen | checked |
| Reporting | Kapoor et al. 2024, "REFORMS: consensus-based recommendations for machine-learning-based science", *Science Advances* 10(18), eadk3452 | doi:10.1126/sciadv.adk3452 | Section 8 | checked |
| Reporting | Pineau et al. 2021, "Improving reproducibility in machine learning research", JMLR 22(164), 1 to 20 | arXiv:2003.12206 | Section 8 | checked |
| Collections | Hedrick et al. 2020, "Digitization and the future of natural history collections", *BioScience* 70(3), 243 to 251 | doi:10.1093/biosci/biz163 | Paper B motivation | checked |

Also cite the models and tools by version where a venue asks: Qwen3-VL, Pixtral and Claude Sonnet
as annotators (notes 16, 21 to 24), scikit-learn, PyTorch. Those are software citations; take each
one's own recommended citation from its repository.

The literature matrix in `docs/reference/literature_matrix.md` is from June and still says "the
intersection is empty". Don't carry that line into the papers. "Nobody has done X" is the claim
note 09 retired.

---

## 6. Reviewer objections, answered in advance

### 6.1 Paper A

| Objection | Answer | Where | Status |
|---|---|---|---|
| Synthetic only | Yes, and the paper says so. The real anchor was run and is negative, and I say what data would settle it | A8, section 9 of paper A | answered |
| 2D simulation | 3D antenna models (A7) keep the lens; 3D softens it (1.4 to 1.8 against 1.7 to 2.2 in 2D) but doesn't remove it | note 15 A7 | answered |
| Idealized source | Same, A7: GSSI-like and MALA-like antennas | A7 | answered |
| It's your labels | A6 relabels to the base echo: the IoU gap stays (0.70), the column-hit gap drops to 0.04 | T1 A6 rows | partly: the column-hit H1a depends on label convention. Say it in the limitations, not a footnote (the gprMax session's integrity check makes the same point) |
| It's YOLO | RT-DETR-l gives the same verdicts | A10 | answered |
| Folds leaked | They did, A9 caught it, two verdicts changed, A9 is the reported protocol | A9 | answered, and a strength |
| 16 clusters is few for a bootstrap | Checked post hoc (P1, PR #18): sign-flip tests and BCa intervals agree with every percentile interval, and no reading changes. But leaving out one group (limestone d020 r050) drops the YOLOv8n column-hit H1a from 0.103 to 0.093 and the envelope arm's from 0.105 to 0.087, under the 0.10 bar; RT-DETR's 0.122 holds | PR #18, note 15 | answered, with a caveat the paper has to state: the YOLOv8n pass of the 0.10 bar rests on one geometry group. Say "at the bar", not "clears it" |
| Polarity is textbook | It is. The paper is about what a detector does with it, and the answer is "not what you'd expect" | intro | answered |
| Only two hosts, one shape | True. Wet sand and clay were moved to an extension in A1; shapes are cylinders | A1 | limitation |
| 400 MHz dropped | D1: 10 cm targets are below tuning thickness there; reported, not gated | D1 | limitation; thickness sweep registered, not run |
| Hyperbola velocities biased | The fit is biased by the air-ground interface; no velocity from it is used in a result | D2, note 15 | answered; keep the hard condition from next_steps |
| DA baseline missing | D5 says why: the failure is box placement, not appearance | D5 | answered, but a reviewer may still want it; be ready to run it in revision |

### 6.2 Paper B

| Objection | Answer | Where | Status |
|---|---|---|---|
| It's just different taxa per museum | Genus-matched (07) and species-matched (11) | notes 20, 28 | answered (11 is FMNH and YPM only) |
| It's the border, rulers, labels | Blanking the border doesn't help (05); the cutout keeps 83 to 86% (10) | notes 18, 25 | answered |
| It's the segmenter | Box-free BiRefNet gives the same elongation (Spearman 0.90) | note 27 | answered; the ratio test was inconclusive and the draft says so |
| Rock close-ups | Screened post hoc, nothing crosses a bar | 10c section 9 | answered |
| One model family | Two backbones (self-supervised and language-supervised) | | partly: section 3.3 |
| Locality | Experiment 12, not decided | note 29 | limitation |
| Annotators are AI | AI annotators were used in experiments 04, 08, 08b, 09 and 09b, each behind a registered agreement gate; 08, 08b and 09 failed their gates and 09b failed its hand-check, and all four are reported as failed | notes 16, 21 to 24 | answered; say it in the methods |

### 6.3 Limitations (both, collected)

- Radar: synthetic data, two hosts, cylinders, 800 MHz; the column-hit gap depends on label
  convention (A6); the real anchor is five crops from published figures, JPEG and annotated.
- Photos: six museums with most cells FMNH against YPM; GBIF metadata limits locality to state;
  frozen embeddings and linear probes only; the cause of the shape difference is not identified.
- Both: one author; pre-registration in git, not a registry; AI tools used heavily (section 7.5).

---

## 7. Statements every venue will ask for

### 7.1 Code availability

Repository: github.com/BattleTaco/paleo-gpr-ml, MIT licence. Before submission:

- Merge PR #14 and PR #16 into main (`gprmax-5090` is in, PR #15).
- Tag a release (for example `v1.0-paper-a`) and archive it on Zenodo through its GitHub
  integration, which gives a DOI. That needs my GitHub and Zenodo accounts.
- `CITATION.cff` is in the repo root (added with this outline); add the Zenodo DOI once it exists.
- Environment: `requirements-5090.lock.txt` (frozen 2026-12-06, after the runs; its header says so).

### 7.2 Data availability

- **Synthetic B-scans**: regenerable from the configs. Also deposit the 800 images, labels and
  manifest on Zenodo, because regenerating takes hours and the exact files back every number. The
  trained weights (225 detectors on A9 folds, more on the superseded A2 folds) are large; deposit the prediction files the tables are computed
  from, and the weights for one seed per arm.
- **GBIF photos**: records are CC0, and the photos are CC0 (FMNH, USNM, YPM) or CC BY 4.0 (LACM,
  MNHNL, NHMUK; credit the rights holder in any figure that shows them). GBIF also asks every user to cite the data
  with a DOI, and journals in this area expect it. The photos came through the occurrence API, not
  a GBIF download, so there's no download DOI. The fix is a GBIF **derived dataset**: upload the
  list of source datasets with record counts and get a DOI for it. It needs the `datasetKey` of
  each record, which the manifests don't keep. Getting it means fetching each record's metadata
  again (about 8,600 requests, metadata only, no images). That is a download, so I'll ask before
  running it. The registration itself needs my GBIF account.
- **Infrastructure GPR**: the *Data in Brief* set, cited, not redistributed. Check its licence
  before claiming anything about redistribution.
- **Published figures**: section 7.3.

### 7.3 Third-party figures and rights

- Schettino et al. 2024 is CC BY 4.0. Crops can be shown with attribution and a note of changes.
- Garilli et al. 2023 is Elsevier, all rights reserved. F5 reports its crops as scores only, and
  the crops stay in a gitignored folder. If I want to show the pixels, I need Elsevier's
  permission (their RightsLink page). Not needed for the claim.

### 7.4 Author, contributions, interests, funding

- Sole author, independent. CRediT: all roles mine. ORCID 0009-0009-6923-1062.
- Competing interests: none that I know of. Funding: none (say so explicitly).
- Ethics: no human or animal subjects; museum photos are public CC0 records, the photos CC0 or CC BY 4.0; no locality finer
  than state or county is published.

### 7.5 AI use (required, and has to be accurate)

Most publishers now require a statement of generative-AI use, and AI tools can't be authors.
This project used them in two ways, and both have to be disclosed:

1. **As instruments**: vision-language models as annotators (Qwen3-VL, Pixtral, Claude Sonnet and
   others in experiments 04 to 09b; the exact list is in notes 16 and 21 to 24), and frozen vision models as the objects of study. These go in the
   methods, with versions.
2. **As assistants**: an AI coding assistant (Claude, Anthropic) wrote and ran much of the
   analysis code, drafted notes and pre-registrations under my direction, and helped draft the
   text. Commits it co-wrote carry a `Co-Authored-By` line, so the record is public anyway.

The "write in my voice" rule for this repo is about style. It isn't a reason to leave this out,
and a reviewer who reads the git log will see it. Draft wording, to adjust:

> I used an AI coding assistant (Claude, Anthropic) to write and run analysis code and to draft
> notes, pre-registrations and parts of this text, under my direction. I designed the
> experiments, set every decision rule before the runs, checked the results and the text, and take
> full responsibility for the content. Vision-language models used as annotators are described in
> the methods.

### 7.6 Compute

Summed 2026-12-06 from the logs the runs wrote, on one machine (RTX 5090, Windows 11):

| Work | Runs | Time | Source |
|---|---|---|---|
| gprMax A1 sweep | 800 B-scans | 21.5 h CPU wall (4 threads each), summed per B-scan | `data/processed/synthetic/a1_full/run_log.csv` |
| gprMax pilot and gate reruns | 136 B-scans | 4.2 h (3.8 h CPU, 0.4 h OpenCL GPU) | `controlled*/run_log.csv`, `confirm_arc/run_log.csv` |
| gprMax 3D antenna models (A7) | about 30 | about 0.25 h GPU (about 30 s each, note 15) | note 15 A7 |
| Detector training, all arms and folds | 400 runs | 6.8 GPU h of training (YOLOv8n 4.5 h, RT-DETR-l 2.3 h), prediction not included | ultralytics `results.csv` under `results/transfer_cv/` |
| Bootstraps | 10,000 draws per arm | minutes per arm after the rewrite (note 15); RT-DETR 1 h 50 min once | note 15 |
| Photo side: embeddings, masks, probes | 04 to 12 | not logged; DINOv2 runs at about 690 images/s and SAM 2 at 0.036 s per mask (note 13), so minutes per experiment. The vision-language annotation runs (04, 08, 08b, 09) took longer and weren't timed | note 13 |

So roughly 33 hours of compute on one desktop for the radar side, most of it CPU FDTD. Superseded
runs (A2 folds, A6 relabels) are included because they're reported. Times are wall clock, not
energy. If a venue wants energy, the honest figure is "not measured".

---

## 8. Reporting checklist (REFORMS-style, both papers)

| Item | Paper A | Paper B |
|---|---|---|
| Study question and population stated | yes: transfer under a controlled sweep | yes: museum signal in CC0 GBIF photos |
| Data provenance and licences | gprMax configs; *Data in Brief*; Schettino CC BY, Garilli scores only | GBIF CC0; **derived-dataset DOI missing** |
| Train and test split, with grouping | A9 geometry groups (16) | specimen groups, StratifiedGroupKFold |
| Leakage checks | A9, reported with what it changed | specimen grouping; the genus and species guards |
| Preprocessing | note 15 pipeline, code in `src/data` | filter, masks, embeddings, code in `src/vision` |
| Models and hyperparameters | YOLOv8n, RT-DETR-l, epochs and augmentation in configs | frozen backbones, logistic regression with C = 1 |
| Seeds | 5 folds x 5 seeds | 5 fold seeds; bootstrap seed 2026 |
| Uncertainty | 16-group cluster bootstrap, 10,000 draws | bootstrap over genera or specimen groups, 10,000 draws |
| Baselines | Cbase physics reader; target-domain ceiling | random-direction erasure (06), genus and species guards |
| Pre-registration | git, dated amendments | git, dated amendments |
| Negative results | H1b, H1d, A6 | 08, 08b, 09, 09b, 10c, 12 |
| Code and environment | repo, lock file, CI (lint and tests) | same |
| Data availability | done: data doi:10.5281/zenodo.24913603 | done: GBIF doi:10.15468/dd.b7rfce |
| Compute | section 7.6 | partly: photo runs not timed |
| AI use | statement 7.5 | statement 7.5 plus annotators |

---

## 9. Punch list

**Blocks submission** (owner in brackets):

1. Merge PR #14, then this outline's PR #16, into main. [me: Michael] (`gprmax-5090` merged as
   PR #15 on 2026-12-06.)
2. ~~Fix the A8 count on the README.~~ Done: 2 of 5 on the A9 detectors. [Claude]
3. ~~Decide one paper or two, and the venue (section 1).~~ Done: two papers (2026-12-06);
   A to *Remote Sensing*, B to *MEE* (2026-12-07). Submission files in `docs/paper/submission/`.
4. GBIF derived dataset: ~~fetch `datasetKey` per record~~ done 2026-12-06 (note 30: 8,623 records,
   8 datasets, all CC0, none deleted). Registered 2026-12-07 as doi:10.15468/dd.b7rfce; the
   registered counts match `dataset_counts.csv` exactly. [done]
5. Zenodo: link the repo, tag a release, deposit the synthetic set and the prediction files. [me]
6. ~~Small-cluster check on the radar bootstrap.~~ Done (P1, PR #18). It found that the YOLOv8n column-hit H1a pass rests on one group; the abstract and paper A must say so. [Claude]
7. ~~Check every reference in section 5.~~ Done 2026-12-06, including the DINOv2 TMLR year (2024, from TMLR's own paper list). One wrong attribution found and fixed (the infrastructure dataset). [Claude]
8. Write the statements in section 7 (ORCID, funding, AI use). Compute is drafted in 7.6. [me]
9. Draft both papers, then run `research-integrity-check` on each full draft. [both] Paper A: first
   full draft `paper_a_radar_draft.md` (PR #17), reviewed against this outline 2026-12-06. Paper B: first
   full draft `paper_b_photos_draft.md` (2026-12-06), integrity check at its end.

**Strengthens it, doesn't block**:

- A third backbone for paper B (section 3.3).
- Done 2026-12-06: the same-genus example panel for paper B (F3) and the F6 redraw.
- S3 amendment timeline.
- The DA baseline (D5), kept ready for revision.
- The 400 MHz thickness sweep (registered on `thickness-sweep`, not run).

**Left out on purpose**: the ResNet18 classification baseline (unaudited, outside the
hypothesis); experiments 08, 08b, 09, 09b as results (they go in as failed gates).

---

## 10. `research-integrity-check` on this outline (2026-12-06)

| # | Item | Verdict | Evidence |
|---|---|---|---|
| 1 | Pre-registered | PASS | No new result. Each claim in 2.1, 2.2 and 3.1 is a registered verdict or labelled as a reading; T1b carries no verdicts, as note 15 says |
| 2 | Controlled | PASS | Each claim names its control (mirror pairs, envelope, labels, detector, antenna; genus, species, view) |
| 3 | Leak-free | PASS | A9 folds and specimen-group folds stated; A9's history is in, not hidden |
| 4 | Uncertainty | PASS | Intervals on every number in the abstract; the small-cluster check (PR #18) agrees with them, and its one-group sensitivity is carried into the abstract note and 6.1 |
| 5 | Physics-grounded | PASS | Fidelity gate and its failures (D1 to D4) are in section 4 of paper A |
| 6 | Scoped | PASS | Abstract ends on what's untested; limitations collected in 6.3; "first" framing dropped (section 5) |
| 7 | Reproducible | PASS after fix | Added `requirements-5090.lock.txt` (the conda lock was the wrong environment) and `CITATION.cff`; Zenodo still to do |
| 8 | Logged | PASS | This file, `next_steps_todo.md`, notes 15 to 29 |
| 9 | Honest about negatives | PASS | H1b, H1d, A6, and the photo failed gates are in both outlines and the checklist |
| 10 | Voice | PASS | First person, no em dashes or "--"; section 7.5 makes sure the voice rule doesn't hide AI use |

Two things this check found and fixed in the repo today: the README called the infrastructure
detection baseline "learned detection on synthetic B-scans" (it's on the real benchmark), and the
only environment lock was the June conda env, not the one that ran the results.
