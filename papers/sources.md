# Sources & Reference Library

**Last updated**: 2026-12-06

This is my master list of every paper and source I'm using for this project. It exists for two reasons:

1. **References for the paper**, so I can cite cleanly later and never lose track of where a claim came from.
2. **My own learning**, this whole project is as much about me becoming a master of deep learning (and learning the GPR + paleontology side from scratch) as it is about the research output. So I'm keeping notes on *what each source teaches me*, not just its bibliographic info.

Everything here is for both my learning and the benefit of the research. When I read something new, it goes in here with a one-liner on why it matters and what I got out of it.

**Where the files live:**
- `papers/references/`, the 6 core PDFs I curated at the start (each has a reading note).
- `papers/references/external/`, PDFs I pulled while researching the gap (the rest are links).
- Licence check (2026-12-06): every PDF in the repo is CC BY or CC BY-NC. Three aren't redistributable and are kept local only (gitignored): Garilli 2023 (Elsevier, all rights reserved) and arXiv 2207.06527 and 2008.08731 (arXiv's non-exclusive licence). They're cited by DOI or arXiv id. The licence for each is noted next to its entry.
- `papers/reading_notes/`, my detailed notes, one per core paper.

---

## Core papers (curated, in repo, with reading notes)

These are the backbone of the literature review. Reading notes are in `papers/reading_notes/`.

| # | Paper | PDF | Note | Why it matters to me |
|---|---|---|---|---|
| 1 | Yu et al., *AI in Paleontology* (review) | `references/AI_in_Paleontology.pdf` | `reading_notes/01_ai_in_paleontology.md` | The big-picture map of where ML is (and isn't) used in paleo. Shows data scarcity is the field's bottleneck. |
| 2 | Schettino, Ghezzi, Collareta, Pierantoni, Tassi & Di Celma, *Detection of Vertebrate Skeletons by Ground Penetrating Radars: An Example from the Ica Desert Fossil-Lagerstätte*, Remote Sensing 16(20), 3858 (2024), doi:10.3390/rs16203858. (Was mis-cited as "Peredo et al." until 2026-12-03.) | `references/GPR_Vertebrate_Skeleton_Detection_2024.pdf` | `reading_notes/02_gpr_vertebrate_skeleton_detection.md` | Proof that GPR physically detects large vertebrate bones. Forward modeling + polarity triplet analysis, my physics anchor for synthetic targets. The only fossil GPR paper that reports polarity, and it's the *low*-eps (porous bone) case. |
| 3 | Garilli et al., *Ground Penetrating Radar to detect dinosaur bones within a Cretaceous hard limestone in Sicily*, Cretaceous Research 150, 105582 (2023), doi:10.1016/j.cretres.2023.105582 | `references/GPR_Dinosaur_Bones_Sicily_2023.pdf` (local only, Elsevier) | `reading_notes/03_gpr_dinosaur_bones_sicily.md` | **The dinosaur one.** Theropod bones found with 2 GHz GPR + Kirchhoff migration + Hilbert transform. My "this is real for dinosaurs" justification. |
| 4 | Kücükdemirci & Sarris, *GPR AI Review* (2022) | `references/GPR_AI_Review_2022.pdf` | `reading_notes/04_gpr_ai_review_2022.md` | How ML is actually applied to GPR (R-CNN, U-Net, ResNet, gprMax synthetic data), but for archaeology/infrastructure, not fossils. Methods menu. |
| 5 | Yu et al., *Fossil CT Segmentation* (2022) | `references/Fossil_CT_Segmentation_2022.pdf` | `reading_notes/05_fossil_ct_segmentation_2022.md` | DeepLab v3+ for fossil-vs-rock segmentation. Architecture reference + shows the CV-in-paleo side. |
| 6 | Knutsen & Konovalov, *Fossil CT Acceleration* (2024) | `references/Fossil_CT_Acceleration_2024.pdf` | `reading_notes/06_fossil_ct_acceleration_2024.md` | UNet + EfficientNet-V2-XL, 0.96 Dice from only 18 slices. Lessons on training under extreme data scarcity (my situation too). |

---

## External sources found during gap validation (June 2026)

Pulled while confirming the gap is still open. PDFs marked saved are in `papers/references/external/`; the rest are paywalled or bot-blocked, so they're links.

### Confirms the gap (most important)

- **GPR Detection of Fossil Structures in Conductive Media, FDTD + Attributes (Bargiano, Italy)**, MDPI Geosciences 2021. *Link only.* Probably Ercoli, Bizzarri, Baldanza, Bertinelli, Mercantili & Pauselli (2021), Geosciences 11, 386 (authors not yet checked against the paper).
  https://www.mdpi.com/2076-3263/11/9/386
  Does GPR fossil detection with **FDTD modeling + attribute analysis, NOT machine learning**, and literally says GPR fossil prospecting is *"currently poorly exploited in paleontology."* This is my single best citation that the gap is real. Also a model for how to set up FDTD/gprMax for fossil-like targets.

- **A Review of ML Applications for Identification & Classification in Paleontology**, ScienceDirect 2025. *Link only (paywall).*
  https://www.sciencedirect.com/science/article/pii/S1574954125003383
  Recent survey of ML in paleo. Useful to confirm GPR/subsurface prospecting is absent from the field's ML work, and to position my contribution.

- **Bridging Theory and Practice: AI-Driven Techniques for GPR Interpretation**, MDPI Applied Sciences 2025. *Link only.*
  https://doi.org/10.3390/app15158177
  State-of-the-art review of AI on GPR (CNNs, hybrid physics-informed, multimodal fusion). My reference for "what's current in DL+GPR", none of it is fossils.

- **Advancing Paleontology: Deep Learning in Fossil Image Analysis (survey)**, Springer AI Review 2024. *Link only.*
  https://link.springer.com/article/10.1007/s10462-024-11080-y
  Survey of DL on fossil *images*. Confirms the paleo-DL world is image/CT-focused, not GPR.

### Dinosaur / fossil GPR precedent (physics-based, no ML)

- **Use of GPR in Detecting Fossilized Dinosaur Bones (Texas sauropod quarry)**, ResearchGate. *Link only.* Likely Main & Hammon (2003), Cretaceous Research 24(3), 335-345, doi:10.1016/S0195-6671(03)00047-8 (unverified). Bones were excavated, but GPR couldn't tell bone from carbonate concretions.
  https://www.researchgate.net/publication/252789955_Use_of_ground_penetrating_radar_in_detecting_fossilized_dinosaur_bones
  Sauropod bones located + excavated with GPR in Cretaceous Texas. More dinosaur precedent for the intro.

- **GPR Detection of Sirenian Fossil Bones under a Sunflower Field, Tuscany**, ScienceDirect. *Link only.* Tinelli, Ribolini, Bianucci, Bini & Landini (2012), Comptes Rendus Palevol 11, 445-454, doi:10.1016/j.crpv.2012.04.002 (verified). 200 MHz, confirmed by excavation, about 12 cm/ns (eps ~6.2). A strong real-data anchor for H1d, figures worth digitizing.
  https://www.sciencedirect.com/science/article/pii/S1631068312000796
  Another real fossil-GPR success (sea cow). Breadth for "GPR finds fossils, manually."

### DL + GPR methods I can borrow (infrastructure/threats, transferable techniques)

- **A Deep Learning-Based GPR Forward Solver for Predicting B-Scans**, arXiv 2207.06527. *Saved locally (arXiv non-exclusive licence, not in the repo):* `external/GPR_DL_Forward_Solver_arxiv_2207.06527.pdf`
  Bimodal encoder-decoder that predicts B-scans of buried objects in heterogeneous soil. Directly relevant to fast synthetic-data generation as an alternative/complement to gprMax.

- **GPR Subsurface Object Detection & Reconstruction (DepthNet)**, arXiv 2008.08731. *Saved locally (arXiv non-exclusive licence, not in the repo):* `external/GPR_DepthNet_arxiv_2008.08731.pdf`
  Detects B-scan hyperbolas, denoises, predicts dielectric to get depth. Good architecture reference for the detection side.

- **Automatic Road Subsurface Distress Recognition via DL Cross-Verification**, arXiv 2507.11081. *Saved:* `external/GPR_Road_Subsurface_DL_arxiv_2507.11081.pdf`
  Recent (2025) DL-on-GPR detection pipeline. Cross-verification idea could reduce false positives on rare targets like fossils.

- **DL + Geometric Modeling for 3D Reconstruction of Subsurface Utilities from GPR**, PMC12567710. *Link only.*
  https://pmc.ncbi.nlm.nih.gov/articles/PMC12567710/
  3D from GPR. Aspirational direction if I ever go from 2D B-scan detection to 3D fossil reconstruction.

---

### Sim-to-real / domain adaptation for GPR (method grounding for H1)

Found while pressure-testing the hypothesis (2026-06-10). These establish that my *method* (synthetic training + domain adaptation) is an accepted, active paradigm, so reviewers won't reject the approach, only the execution. All *link only*.

- **Physics-guided hierarchical domain adaptation with deep adversarial learning (subsurface radar)**, arXiv 2512.17831 (2025).
  https://arxiv.org/abs/2512.17831
  Closest methodological cousin: bridges simulated->real GPR with physics-guided adversarial DA. Cite as the state of the art my transfer recipe sits next to. Differentiator: they do material-property estimation on infrastructure; I do detection on the fossil target domain with a polarity mechanism.

- **DDA-GPR: symmetric adversarial domain adaptation for few-shot underground cavity identification**, ScienceDirect 2025.
  https://www.sciencedirect.com/science/article/abs/pii/S0263224125026272
  Adversarial DA for *cavities* specifically. Direct related work and a baseline DA method to compare my polarity-aware adaptation against (H1c).

- **Multi-source domain adaptation of GPR data for IED detection**, Springer SIViP 2022.
  https://link.springer.com/article/10.1007/s11760-022-02394-x
  Establishes cross-domain DA between GPR target types. Supports that "transfer between GPR domains" is a recognized problem; my novelty is the *fossil* domain + the polarity cause.

- **Public infrastructure GPR dataset (utilities / voids / intact, Morocco, 400 & 200 MHz)**, Data in Brief, PMC11847285.
  Mojahid, El Ouai, El Amraoui, El-Hami and Aitbenamer, *Data in Brief* 59, 111338 (2025), doi:10.1016/j.dib.2025.111338; data CC BY 4.0, doi:10.17632/ww7fd9t325.1. Checked against the PMC record and the Mendeley Data page 2026-12-06.
  https://pmc.ncbi.nlm.nih.gov/articles/PMC11847285/
  **This is (the published version of) my training dataset.** Cite it as the source; note that it means infrastructure detection is a solved/public task and cannot be my novelty.

### Real-fossil GPR figures to digitize (H1d test anchor, TODO)

Per the plan, build a small *real* fossil-GPR test set by digitizing B-scan figures from these (cite + seek permission; log crops + provenance here as I extract them):
- Garilli et al. 2023 (theropod, Sicily), `references/GPR_Dinosaur_Bones_Sicily_2023.pdf` (local only)
- Schettino et al. 2024 (whale skeleton, Peru), `references/GPR_Vertebrate_Skeleton_Detection_2024.pdf`
- Bargiano fossil-GPR FDTD paper (Italy), link in the gap-validation section above.

---

## Research sweep on readout, fidelity and transfer (2026-12-03)

Five parallel literature searches after the gprMax fidelity check, written up in
`docs/research/gpr_readout_and_transfer/report.md` (the full reference table, every entry tagged
Verified / Partially verified / Needs verification, is at the end of that report; the five topic
notes sit next to it). Anything tagged "Needs verification" there gets checked against its DOI
before I cite it in the paper. The ones I'm leaning on, all verified unless marked:

**Picking and velocity**
- Wunderlich, Wilken et al. (2022), Hyperbola detection with RetinaNet and comparison of hyperbola fitting methods, Remote Sensing 14(15), 3665, doi:10.3390/rs14153665 (author list partly verified). Onset picks bias velocity; a consistent later phase doesn't. My most likely explanation for the +10-17%.
- Ristic, Petrovacki & Govedarica (2009), Computers & Geosciences 35(8), 1620-1630, doi:10.1016/j.cageo.2009.01.003. Joint velocity + radius fitting.
- Dou, Wei, Magee & Cohn (2017), Real-time hyperbola recognition and fitting in GPR data, IEEE TGRS 55(1), 51-62, doi:10.1109/TGRS.2016.2592679 (pages unverified). C3 clustering + orthogonal fit.
- Delf, Giannopoulos, Bingham & Curtis (2021), A sliced-3D approach to FDTD modeling, Geophysics 86(6), H43-H52, doi:10.1190/geo2020-0222.1. 2D vs 3D: travel times are fine, wavelet phase shifts by pi/4.

**Polarity and thin beds**
- Zeng & Backus (2005), Interpretive advantages of 90-degree-phase wavelets, Parts 1 and 2, Geophysics 70(3), C7-C15 and C17-C24, doi:10.1190/1.1925740 and 10.1190/1.1925741. Thin layers read as a 90-degree rotated wavelet, which is my 400 MHz void reference problem.
- Puryear & Castagna (2008), Layer-thickness determination using spectral inversion, Geophysics 73(2), R37-R48, doi:10.1190/1.2838274. Sign of the top reflection below tuning.
- Deparis & Garambois (2009), Geophysics 74(1), J1-J12, doi:10.1190/1.3008545. Thin-bed GPR phase/amplitude vs offset.
- Jazayeri, Kazemi & Kruse (2019), Sparse blind deconvolution of GPR data, IEEE TGRS 57(6), 3703-3712, doi:10.1109/TGRS.2018.2886741.
- Bradford & Deeds (2006), GPR thin-bed offset-dependent reflectivity, Geophysics 71(3), doi:10.1190/1.2194524 (pages unverified).

**gprMax fidelity**
- Warren, Giannopoulos & Giannakis (2016), gprMax, Computer Physics Communications 209, 163-170, doi:10.1016/j.cpc.2016.08.020 (DOI from memory, check).
- Giannakis, Giannopoulos & Warren (2016), A realistic FDTD numerical modeling framework of GPR for landmine detection, IEEE JSTARS 9(1), 37-51, doi:10.1109/JSTARS.2015.2468597.
- gprMax docs, analytical comparisons, and the v4.0.0-4.0.2 release notes (v4 is not bit-for-bit v3; 4.0.2 fixed a boundary bug). https://docs.gprmax.org and https://github.com/gprMax/gprMax/releases

**Sim-to-real**
- Kang et al. (2025), Shape-aware topological representation for pipeline hyperbola detection, IEEE Sensors J., doi:10.1109/JSEN.2025.3642308, arXiv:2506.06311. gprMax-only YOLO got mAP@0.5 = 0.031 on a field site, 0.59-0.64 after fine-tuning on ~125 real images.
- Wang & Sun (2026), FFDT sim-to-real transfer for far-field GPR, arXiv:2610.19265 (preprint).
- Zhou et al. (2022), arXiv:2210.11833. gprMax targets pasted into real empty backgrounds.
- Sun, Cheng & Fan (2022), Learning to remove clutter in real-world GPR images, IEEE TGRS, doi:10.1109/TGRS.2022.3176029. Comes with the CLT-GPR clutter set.

**Bone and host permittivity**
- Schneider (2017), GPR imaging of prehistoric animal bone-beds, PhD dissertation, University of Kansas. The only bone permittivity data at GPR frequencies I found: modern bone 7.7-10.6.
- Shannon & Rossman (1992), Phys. Chem. Minerals 19(3), 157-165, doi:10.1007/BF00202103. Apatite 8.3-10.5 (1 MHz).
- Martinez & Byrnes (2001), KGS Bulletin 247. Gypsum 6.5 at 750 MHz, and other rock values.
- Meaney et al. (2012), Int. J. Biomed. Imaging 2012, 649612, doi:10.1155/2012/649612. Bone eps vs mineralization.

## How I add to this list

When I read or find something new:
1. Add a row/bullet here with the link, where the PDF lives (if saved), and a one-line "why it matters to me."
2. If it's a core paper I'll cite heavily, save the PDF and write a full reading note in `papers/reading_notes/`.
3. If it changes the gap or the plan, update `docs/notes/05_research_contribution.md` and `docs/reference/literature_matrix.md`.

Keep it honest, note what a source actually shows, and where it stops short of what I'm trying to do.


## A8 crop log (real-fossil anchor, H1d)

Logged 2026-12-05 before any detector or Cbase saw a crop. Calibration and exclusions:
`src/data/a8_crops.json`. Side labels are the source authors' own readings.

| crop | source and figure | freq | processing | bone (authors' mark) | side | host crop | polarity ref |
|---|---|---|---|---|---|---|---|
| S10_T1 | Schettino et al. 2024, Fig 10, profile x = 3 m | 400 MHz | regained, grey, no colour bar | vertebral column at y = 6.75 m (trace T1), top about 7.2 ns | r > 0 | y = 11.81 m | direct wave |
| G5_LID10002 | Garilli et al. 2023, Fig 5 | 2 GHz | bandpass, background removal, gain | x = 2.0 m, apex 0.19 m | unread | x = 0.19 m | none |
| G5_TID10017 | Garilli et al. 2023, Fig 5 | 2 GHz | same | x = 0.31 m, apex 0.19 m | unread | x = 1.11 m | none |
| G5_LID10012 | Garilli et al. 2023, Fig 5 | 2 GHz | same | x = 0.72 m, apex 0.28 m | unread | x = 0.16 m | none |
| G5_LID10001 | Garilli et al. 2023, Fig 5 | 2 GHz | same | x = 2.68 m, apex 0.23 m | unread | x = 3.39 m | none |

Schettino figures are CC BY 4.0 (doi:10.3390/rs16203858) and committed under
`papers/figures/schettino2024/` with this attribution. Garilli et al. 2023 (doi:10.1016/j.cretres.2023.105582)
is Elsevier, all rights reserved: its figure images and crops stay in the gitignored
`data/external/garilli2023_local/`, and only derived numbers are committed.
