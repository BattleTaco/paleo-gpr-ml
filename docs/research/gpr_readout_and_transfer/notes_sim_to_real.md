# Sim-to-Real Transfer and Domain Adaptation for Deep-Learning GPR Detectors Trained on gprMax / FDTD Data

Scope note: research run 2026-12-03, about 20 web tool calls. Where a claim relies only on an abstract or a search snippet, that is stated. Items marked "(unverified)" come from the researcher's background knowledge and were not confirmed against a fetched source in this session. The report writer should treat them as leads, not facts.

## 1. Which papers train GPR detectors/classifiers on gprMax/FDTD data and test on real data, what gaps they report, and what closed them

### Takeaway
Wherever it is quantified, a detector trained only on gprMax data nearly fails on real field B-scans. Kang et al. 2025 measured YOLOv5s mAP@0.5 = 0.031 for simulation-only training versus 0.357 for training on about 125 real images. The consistent fix is simulation pre-training followed by fine-tuning on a small real set, which gave 0.591, or 0.643 with a topological encoding. Two other approaches also close much of the gap: physics-based calibration of the simulated antenna/system response (FFDT), and fusing simulated targets into real target-free background.

### Cited Findings
- **Kang, M., Kaji, S., Lee, S.-Y., Kim, T., Ryu, H.-H., Choi, S. (2025), "Shape-Aware Topological Representation for Pipeline Hyperbola Detection in GPR Data," IEEE Sensors Journal, DOI 10.1109/JSEN.2025.3642308; arXiv:2506.06311.**
  - Simulated data: 300 gprMax B-scans; 350 MHz Ricker source; Peplinski soil; fractal stochastic heterogeneous soil plus homogeneous cases; 16 m × 6 m domain, 6 mm cells; pipe diameters 0.3, 0.5 and 1.0 m; background removal, band-pass and AGC, with 5 AGC variants per scan. The simulations were explicitly "not generated to replicate any specific field site."
  - Real data: 350 MHz antenna; Site A 86 images, Site B 70 images (5-fold CV, about 125 train / 31 val); Site C 11 images used as an independent test site. - [arXiv HTML](https://arxiv.org/html/2506.06311v3)
  - YOLOv5s mAP@0.5 on test Site C: Sim-only 0.031±0.037; Real-only 0.357±0.089; Sim pre-train + real fine-tune (S2R) 0.591±0.097; with topological encoding (TE-S2R) 0.643±0.069. The corresponding mAP@0.5:0.95 values are 0.013, 0.115, 0.274 and 0.306. - [arXiv HTML](https://arxiv.org/html/2506.06311v3)
  - YOLOv11 gives the same ordering: Sim 0.040, S2R 0.795, TE-S2R 0.806 mAP@0.5. - [arXiv HTML](https://arxiv.org/html/2506.06311v3)
  - The authors say sim-only models "exhibit significantly degraded performance on the test set compared to the validation set," which indicates "a substantial domain gap." - [arXiv HTML](https://arxiv.org/html/2506.06311v3)
  - Caveat: the test set is 11 images and the standard deviations are large.
- **Wang, C., Sun, H.-H. (2026), "FFDT: Sim-to-Real Domain Transfer Method for Far-Field Ground Penetrating Radar," arXiv:2610.19265.**
  - Method: physics-based, not GAN. It models the simulated and real GPR systems with angle-dependent transfer functions that capture 3-D antenna radiation, then uses ray tracing to map simulated data into the real-GPR domain. - [arXiv abs](https://arxiv.org/abs/2610.19265)
  - Results: YOLO11 tested on real GPR, FFDT-trained vs SimGPR-trained: mAP50 0.9941 vs 0.8996; mAP70 0.8792 vs 0.7683; mAP90 0.5899 vs 0.1828. - [arXiv HTML](https://arxiv.org/html/2610.19265)
  - Signal match: the maximum difference falls from 4.67 dB to −45.88 dB (PEC cylinder case). In the metallic-rod experiment FFDT reaches −20.80 dB, while angle-independent calibration baselines reach only −1.96 dB (wavelet cross-convolution), −2.13 dB (wavelet deconvolution) and −2.03 dB (angle-independent transfer function). On a commercial GP8800 it reaches −16.28 dB. - [arXiv HTML](https://arxiv.org/html/2610.19265)
  - The paper attributes the gap to differences in antenna type, front-end and waveform between the simulated and real systems. It argues that effective-wavelet calibration leaves residual errors because real antennas are angle-dependent. - [arXiv HTML](https://arxiv.org/html/2610.19265)
  - Its related-work section groups prior approaches into five families: (1) sim pre-training plus real fine-tuning; (2) hybrid or mixed datasets; (3) adversarial UDA (including DDA-GPR); (4) GAN augmentation; (5) physics calibration (wavelet cross-convolution, deconvolution, transfer functions, FWI). - [arXiv HTML](https://arxiv.org/html/2610.19265)
- **Zhou, X., Liu, S., Chen, A., Fan, Y., Chen, H. (2022), "Improving the Anomaly Detection in GPR Images by Fine-Tuning CNNs with Synthetic Data," arXiv:2210.11833.**
  - Data: 200 gprMax images were fused with segments of real, target-free pavement GPR images using Daubechies-2 wavelet fusion (min rule for approximation coefficients, max rule for detail coefficients). The real data were only 15 GSSI SIR-30 B-scans from 6 roads, cut into 300 normal segments. - [arXiv HTML](https://arxiv.org/html/2210.11833v2)
  - Results averaged over the 6 roads: fine-tuning with the fused synthetic data raised ResNet-18 precision/recall from 86.54/84.23% to 94.09/96.36%, VGG16 from 85.16/84.85% to 93.71/95.87%, and AlexNet from 83.89/82.78% to 91.66/95.52%. That is about +10 percentage points of recall. - [arXiv HTML](https://arxiv.org/html/2210.11833v2)
- **Pham, M.-T., Lefèvre, S. (2018), "Buried Object Detection from B-Scan Ground Penetrating Radar Data Using Faster-RCNN," IGARSS 2018; arXiv:1803.08414.**
  - Setup: a CNN pre-trained on grayscale CIFAR-10, then Faster R-CNN trained and fine-tuned on real plus gprMax-simulated B-scans, with 50 simulated radargrams. Three scenarios were compared; training on simulated plus real data gave the best results on real test data. The authors frame this as promising for GPR with limited training samples. - [arXiv](https://arxiv.org/pdf/1803.08414); [ResearchGate](https://www.researchgate.net/publication/323956908_Buried_object_detection_from_B-scan_ground_penetrating_radar_data_using_Faster-RCNN)
  - Exact AP numbers were not retrieved in this session.
- **Giannakis, I., Giannopoulos, A., Warren, C., "A machine learning based fast forward solver for ground penetrating radar with application to full waveform inversion," IEEE TGRS (accepted manuscript TGRS-2018-00486; published 2019; DOI 10.1109/TGRS.2019.2891206 (unverified)).**
  - The network was trained on gprMax data that used a model of the GSSI 1.5 GHz antenna, the same antenna used for the real measurements. The authors report good accuracy on both synthetic and real rebar data. - [UWL repository](https://repository.uwl.ac.uk/id/eprint/5754/1/TGRS-2018-00486.R2.pdf)
  - A related Giannakis-group ML scheme for rebar-diameter estimation was trained entirely on FDTD data with a real-antenna model and transferred to real data. - [ResearchGate](https://www.researchgate.net/publication/339862200_A_Machine_Learning_Scheme_for_Estimating_the_Diameter_of_Reinforcing_Bars_Using_Ground_Penetrating_Radar)
  - The gprMax paper describes combining Peplinski soil models with fractal functions to produce realistic heterogeneous soils and rough surfaces. - [gprMax paper, UWL](https://repository.uwl.ac.uk/id/eprint/5367/1/gprmax_new(2).pdf)
- **Tree-root inversion (heterogeneous soil, PMC 2025).** The authors pre-trained on simulations, fine-tuned on measured data, and deliberately chose simulation parameters consistent with the experimental site to shrink the gap. - [PMC11820573](https://pmc.ncbi.nlm.nih.gov/articles/PMC11820573/)
- **Review evidence.** A 2026 Sensors review of GPR utility detection says most deep-learning models rely heavily on gprMax-type synthetic data, and that a persistent mismatch with field measurements is a central open problem. - [Sensors 26(9):2708](https://www.mdpi.com/1424-8220/26/9/2708)
- **Negative result.** TriView-YOLO (Thawinutchokaudom, S., Youwai, S., Kongkitkul, W., et al., 2026, arXiv:2608.09522) reports that adding public and synthetic training images gave no gain for field cavity detection in soft marine clay (80-140% water content). Its full model reached mAP50 0.558±0.028. A search snippet reported mAP50 0.442±0.012 with public plus synthetic data added; this number was not confirmed on the abstract page. - [arXiv abs](https://arxiv.org/abs/2608.09522); [search snippet PDF](https://arxiv.org/pdf/2608.09522)

### Inferences
- A sim-only detector should be expected to score near zero on real B-scans unless the simulated system response is calibrated. Kang et al. got 0.03 mAP even with Peplinski and fractal soils. Soil realism alone does not close the gap; antenna/wavelet response and processing chain (gain, background removal) matter at least as much. This is consistent with FFDT.
- Realistic numbers for this project:
  - Fine-tuning on real data gives roughly +0.2 to +0.4 mAP@0.5 over real-only training when real data are around 100 images.
  - Fusing real target-free background gives about +8 to +12 points of precision/recall in classification.
  - With only a handful of digitized fossil B-scans, few-shot fine-tuning is barely possible, so calibrating the simulated wavelet and processing to each source survey becomes the main lever.
- Digitized published figures are already processed: gain, filtering and colormaps are applied. The simulated data must therefore be run through a comparable processing and rendering pipeline (AGC variants as in Kang et al., grayscale or colormap rendering) before transfer can be assessed.

### Gaps
- The full-text numbers for these papers named in the assignment were not retrieved in this session: Lei et al. (hyperbola CNN/DCSI), Kim et al., Liu et al., Ozkaya, Bai, Hou et al., and Warren et al. sim-to-real ML. Their gap/gain figures need a separate lookup.
- No exact AP values were retrieved for Pham & Lefèvre 2018.

## 2. Image-to-image translation (CycleGAN, CUT, diffusion) and GAN augmentation for GPR sim-to-real

### Takeaway
CycleGAN-style translation of gprMax B-scans toward measured style is used in several GPR papers, with modest reported gains (for example, more than +3% mAP in tree-root detection). The physics-based FFDT paper criticises GAN outputs because they are not physically paired with the simulated ground truth. That criticism matters for H1: an unconstrained translator could alter reflection polarity and invalidate labels. No CUT- or diffusion-based GPR sim-to-real study with real-data metrics was found.

### Cited Findings
- **Tree-root detection, Remote Sensing 18(23):4077 (2026), "CGL-Net and GPCL…"** A CycleGAN was trained on 200 gprMax B-scans (source) and 200 measured B-scans (unlabeled target). The authors note that style transfer narrows only the texture-level gap (surface clutter, moisture-dependent attenuation). - [MDPI](https://www.mdpi.com/2072-4292/18/23/4077)
- **Tree-root hyperbola augmentation, BioResources.** Generic augmentations (scales, stretches, flips, crops) plus CycleGAN-generated data improved mAP by more than 3%. - [BioResources](https://bioresources.cnr.ncsu.edu/resources/training-data-augmentations-for-improving-hyperbola-recognition-in-ground-penetrating-radar-b-scan-image-for-tree-roots-detection/)
- **"GPR B-Scan Image Augmentation via GAN With Multiscale Discrimination Strategy" (ResearchGate, 2023-24).** This work cites a CycleGAN with a multiscale discriminator that generates B-scans from synthetic data. It reports that detectors trained on mixed GAN-simulated plus real B-scans performed better, and it pairs a YOLO detector with a domain-adaptation module. Exact numbers were not retrieved. - [ResearchGate](https://www.researchgate.net/publication/376825529_GPR_B-Scan_Image_Augmentation_via_GAN_With_Multiscale_Discrimination_Strategy)
- **"Synergistic Multi-Model Approach for GPR Data Interpretation: Forward Modeling and Robust Object Detection," Remote Sensing 17(14):2521 (2025), DOI 10.3390/rs17142521.** A CycleGAN maps permittivity maps to B-scans as an unpaired forward model, and an EfficientDet detector reaches mAP 0.579 on synthetic data (+16.0% over YOLOv3, +23.5% over RetinaNet). The headline result is on synthetic, not field, data. - [MDPI](https://mdpi.com/2072-4292/17/14/2521); [DOI](https://doi.org/10.3390/rs17142521)
- **Improved CycleGAN for road-surface GPR restoration, Remote Sensing 17(5):823 (2025), DOI 10.3390/rs17050823.** This is real-to-real style transfer between normal (1,269) and undulating-surface (1,439) B-scans. - [DOI](https://doi.org/10.3390/rs17050823)
- **Rice, W. (2019), "Applying Generative Adversarial Networks to Intelligent Subsurface Imaging and Identification," MSc thesis, arXiv:1905.13321.** GAN-augmented training raised classifier accuracy from 82% to 98%. Whether the test data were real or simulated is not stated in the abstract. - [arXiv](https://arxiv.org/abs/1905.13321)
- **Related MMU paper**, "A GANs-Based Deep Learning Framework for Automatic Subsurface Object Recognition From GPR Data" (IEEE Access 2021). - [e-space MMU](https://e-space.mmu.ac.uk/627413/8/A_Gans-Based_Deep_Learning_Framework_for_Automatic_Subsurface_Object_Recognition_From_Ground_Penetrating_Radar_Data.pdf)
- **FFDT critique.** GAN-generated real-like B-scans "are not physically paired with simulated ground truth." - [arXiv HTML](https://arxiv.org/html/2610.19265)
- **Non-GPR precedent.** RL-CycleGAN (Rao et al., CVPR 2020) adds a task-consistency loss to CycleGAN to keep task-relevant content during sim-to-real translation. - [CVF](https://openaccess.thecvf.com/content_CVPR_2020/papers/Rao_RL-CycleGAN_Reinforcement_Learning_Aware_Simulation-to-Real_CVPR_2020_paper.pdf)

### Inferences
- For a polarity hypothesis, any translator must be constrained to preserve amplitude sign. Options:
  - a task- or polarity-consistency loss, in the style of RL-CycleGAN, such as the sign of the wavelet at the hyperbola apex;
  - translating only the background or clutter channel and adding the simulated target response afterwards.
- Otherwise, a CycleGAN trained on mixed real data could learn to "normalise" negative-polarity responses toward the dominant real polarity. This is an inference; no paper was found that tests it.
- With very few real fossil B-scans (on the order of 10), CycleGAN training on the target domain is unlikely to be stable. The tree-root study used 200 real B-scans. Physics-based calibration (wavelet or transfer function) or background fusion is more practical.

### Gaps
- No GPR papers using CUT (contrastive unpaired translation) or diffusion models for sim-to-real with real-data detection metrics were found in this session.

## 3. Unsupervised / semi-supervised domain adaptation and few-shot learning for GPR

### Takeaway
Adversarial domain adaptation for GPR exists mainly in semi-supervised few-shot form (DDA-GPR, cavities) and for inversion (a UDA comparison of domain classifiers). No fully unsupervised GPR detection-DA paper with field metrics was found. Pre-training on simulation and then fine-tuning on few real samples remains the dominant and best-quantified strategy.

### Cited Findings
- **DDA-GPR (Measurement, 2025, ScienceDirect PII S0263224125026272), "symmetric adversarial domain adaptation for few-shot underground cavity identification in urban roads."** A symmetric adversarial module closes the simulation-to-real gap, and a detector is then trained on auto-labeled simulated data plus a few labeled real samples. Numbers were not retrieved (paywalled). - [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0263224125026272)
- **"Enhancing Deep Learning-Based GPR Data Inversion With Unsupervised Domain Adaptation: Comparison of Domain Classifiers" (IEEE, 2025, document 10994693).** The inversion network is trained adversarially against a domain classifier. A local 3×3-convolution domain classifier beat pointwise and global alignment. - [IEEE](https://ieeexplore.ieee.org/document/10994693/); [TechRxiv preprint](https://www.techrxiv.org/users/684887/articles/1224430/master/file/data/UDA_Inversion_Comparison_(Preprint)/UDA_Inversion_Comparison_(Preprint).pdf)
- **"Bridging simulation and reality in subsurface radar-based sensing: physics-guided hierarchical domain adaptation with deep adversarial learning" (2025).** This combines unsupervised anomaly detection with physics-informed adversarial DA for material-property estimation. - [ResearchGate](https://www.researchgate.net/publication/398936655_Bridging_simulation_and_reality_in_subsurface_radar-based_sensing_physics-guided_hierarchical_domain_adaptation_with_deep_adversarial_learning)
- **SAR analogues of simulated-to-real UDA:**
  - domain- and class-level alignment for SAR target classification (ISPRS J. Photogramm. Remote Sens., 2023/24) - [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0924271623003155);
  - simulation-assisted SAR classification with UDA (Journal of Radars, DOI 10.12000/JR21179) - [Radars](https://radars.ac.cn/en/article/doi/10.12000/JR21179).
- **CARE (arXiv:2302.04832).** Supervised sim-to-real detection adaptation with conditional alignment and reweighting. It is a general-vision method relevant when a few labeled real images exist. - [arXiv](https://arxiv.org/pdf/2302.04832)
- **Sun, H.-H., Cheng, W., Fan, Z. (2022), "Learning to Remove Clutter in Real-World GPR Images Using Hybrid Data," IEEE TGRS, DOI 10.1109/TGRS.2022.3176029, arXiv:2205.08135.** Its CLT-GPR hybrid dataset contains clutter collected by different GPR systems in multiple scenarios, and its CR-Net clutter-removal network is trained on that data. Clutter removal is an alternative to adaptation: map real data toward a "clean," simulation-like domain instead of mapping simulation toward real. Code and data: [project page](https://haihan-sun.github.io/GPR.html). - [arXiv](https://arxiv.org/abs/2205.08135)

### Inferences
- A "polarity-aware" adaptation could combine adversarial feature alignment with class- or polarity-conditional alignment, as in the SAR class-level alignment and CARE work. This would align void-like and bone-like responses separately, so DANN does not collapse the polarity cue into a domain-invariant (sign-agnostic) feature. This is a design suggestion, not reported work.
- The reverse direction (real → clean/sim-like via a clutter-removal net such as CR-Net) is attractive when only around 10 real images exist, because the clutter-removal model is trained on large, separate data.

### Gaps
- Few-shot metric-learning or meta-learning for GPR detection with quantified real-data gains was not found in this session.
- MMD-based GPR adaptation papers were not found.

## 4. Polarity- or phase-aware features and augmentations for GPR deep learning

### Takeaway
No published GPR deep-learning study was found that explicitly uses polarity-flip augmentation, sign-invariant features, complex-valued networks, or envelope + instantaneous-phase multi-channel inputs as a tested sim-to-real or polarity-robustness method. Polarity reversal is recognised in the literature as a physically meaningful discriminator, such as metal versus non-metal, and phase-channel fusion has been proposed but not tested. This is a genuine gap that H1 can occupy.

### Cited Findings
- **Jafuno, D., Mian, A., Ginolhac, G., Stelzenmuller, N. (2024), "Classification of Buried Objects from GPR Images by using Second Order Deep Learning Models," arXiv:2410.07117.**
  - Data: real Geolithe data, 699 radargrams, 1,584 hyperbola thumbnails in 4 classes.
  - The paper states that polarity reversal occurs when waves reflect off objects with permittivity higher than the host, and shows reversed (− + −) patterns for metal and rubber-coated targets. The classifiers take grayscale thumbnails with no explicit polarity processing. - [arXiv HTML](https://arxiv.org/html/2410.07117)
- **3-D utility reconstruction from GPR (PMC12567710, 2025).** This paper proposes fusing instantaneous amplitude and phase around hyperbola apexes into YOLO or Mask R-CNN as extra input channels. It is a proposal, not a tested result. - [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12567710/)
- **Permittivity estimation (Remote Sensing 14(17):4293, 2022).** The paper uses the Hilbert transform to get the complex signal and phase. It compares target-boundary phase with direct-wave phase to locate hyperbolas, so phase relative to the direct wave encodes the sign of the contrast. - [MDPI](https://www.mdpi.com/2072-4292/14/17/4293)
- **Kang et al. 2025** use random horizontal flips (p=0.5) only; these preserve amplitude sign. - [arXiv HTML](https://arxiv.org/html/2506.06311v3)
- **FFDT** discusses phase only as a calibration error and does not treat reflection polarity. Polarimetric extension is left as future work. - [arXiv HTML](https://arxiv.org/html/2610.19265)

### Inferences
- **Experimental arms for H1.** These are inferences, not literature findings:
  - (a) raw signed amplitude;
  - (b) envelope only, which is sign-invariant and should remove the void/bone failure if polarity is the cause;
  - (c) envelope + cos(instantaneous phase) relative to the direct wave, two channels;
  - (d) amplitude-sign-flip augmentation (multiply A-scans by −1), which should make the detector polarity-invariant.

  If (b) and (d) close the air-void → bone gap while contrast-magnitude matching does not, that directly supports the "polarity, not magnitude" claim. Arm (c) tests whether the polarity information can be kept, for classification, while detection stays invariant.
- **Digitized-figure caveat.** Figures from papers often use colormaps or grayscale with unknown sign convention and gain, and some show envelope or migrated data. The polarity convention must be recovered for each figure, for example from the direct-wave or surface-reflection colour, before polarity-aware inputs make sense.

### Gaps
- I found no reliable sources on sign-flip augmentation or complex-valued CNNs for GPR detection. This absence is itself a finding for the report.

## 5. Public GPR datasets (real and synthetic) usable as benchmarks or for background/noise

### Takeaway
There is no standard, widely used real-GPR hyperbola benchmark. Usable resources:
- the Zenodo "GPR Dataset" (annotated hyperbolas; restricted access);
- the Mendeley open GPR dataset 10.17632/ww7fd9t325.1;
- Sun et al.'s CLT-GPR clutter dataset (real multi-system clutter, useful as background);
- a 170-image Roboflow hyperbola set;
- several Zenodo road and moisture sets;
- the Kaggle gprMax Deep Learning Challenge (synthetic).

### Cited Findings
- **Zenodo "GPR Dataset," 10.5281/zenodo.13144711.** Annotated B-scans of buried cylinders in soil from the OERAD Concretto system, with bounding boxes, masks and apex points in CVAT XML and YOLO formats. Listed as "Dataset Restricted". - [Zenodo](https://zenodo.org/records/13144711)
- **Mendeley Data 10.17632/ww7fd9t325.1.** An open-source GPR dataset referenced by a Nature Communications paper on a reservoir-enhanced SAM for subsurface diagnosis (s41467-025-67382-4). Per the snippet, that paper's own B-scans are gprMax simulations mixed with real background noise. Annotation content is unverified; the article page redirected to a login. - [Nature Comms](https://www.nature.com/articles/s41467-025-67382-4)
- **CLT-GPR (Sun, Cheng, Fan 2022)**, a large-scale hybrid clutter dataset from multiple GPR systems and scenarios; code and data via the [project page](https://haihan-sun.github.io/GPR.html). - [arXiv](https://arxiv.org/abs/2205.08135)
- **Roboflow "GPR Dataset"**: 170 hyperbola images with annotations. - [Roboflow](https://universe.roboflow.com/annotation-v5zxq/gpr-9pdij/dataset/1)
- **Zenodo multi-channel road-anomaly GPR samples** with labels (cavity, void, pipeline), published Nov 2026. - [Zenodo 24338741](https://zenodo.org/records/24338741)
- **Zenodo GPR moisture dataset** (building floors, lab and on-site); no hyperbola labels. - [Zenodo 10776685](https://zenodo.org/records/10776685)
- **Kaggle "GprMax Deep Learning Challenge 1 (GDLC-1)"**, a synthetic gprMax competition. - [Kaggle](https://www.kaggle.com/competitions/gpr-max-deep-learning-challenge-1-gdlc-1)

### Inferences
- For a "real background + simulated target" pipeline as in Zhou et al. 2022, the target-free regions of CLT-GPR, the Zenodo moisture set, or the Roboflow images could supply real clutter and texture. Each source's antenna frequency must be matched to the simulation (the fossil papers are typically 100-500 MHz; check each source).
- None of these datasets contain negative-polarity (high-εr) non-metallic targets explicitly labelled as such. A real-data polarity test set would have to be assembled. This is an inference from the dataset descriptions seen.

### Gaps
- Licence and access terms for the Mendeley and restricted Zenodo sets were not verified.

## 6. Evaluation pitfalls: data leakage across synthetic geometries, overfitting to simulator artifacts, metrics

### Takeaway
The main pitfalls seen are:
- validation on the same distribution as training (sim-val or within-site splits), which overstates field performance;
- random within-survey splits;
- tiny real test sets with large variance.

Kang et al. show that sim-only models look fine on validation but collapse on an unseen site. TriView-YOLO uses random within-survey splits.

### Cited Findings
- Sim-only models "exhibit significantly degraded performance on the test set compared to the validation set" (Kang et al. 2025). Site-held-out testing (Site C) exposed the gap. - [arXiv HTML](https://arxiv.org/html/2506.06311v3)
- In Kang et al. the test set is 11 images and the mAP@0.5 standard deviation is about ±0.07-0.10 across folds, so differences under about 0.1 are not robust. - [arXiv HTML](https://arxiv.org/html/2506.06311v3)
- TriView-YOLO splits data "randomly within surveys", not across sites. That risks spatial autocorrelation leakage, although the test set is field-only and unaugmented. - [arXiv abs](https://arxiv.org/abs/2608.09522)
- Headline GAN-augmentation results are sometimes reported on synthetic test sets (EfficientDet mAP 0.579 on synthetic data), which says little about field transfer. - [MDPI rs17142521](https://mdpi.com/2072-4292/17/14/2521)
- Faster R-CNN hyperbola detectors produce false positives from multiple reflections, such as reverberations (from a 2022 hyperbola-detection paper). - [IEEE 9843151](https://ieeexplore.ieee.org/document/9843151/)
- Metrics used across the papers: mAP@0.5 and mAP@0.5:0.95 (Kang), mAP50/70/90 (FFDT), precision/recall (Zhou), and classification accuracy (Rice; Bournemouth thesis). - sources as above.

### Inferences
- For this project:
  - Split synthetic data by geometry family (object shape, size and depth bins, soil realisation seed), not by random image, so test geometries are never seen in training.
  - Hold out whole fossil sites (Sicily, Peru) as separate test domains.
  - Report per-site results with bootstrap confidence intervals, since there will be very few images.
  - Use mAP@0.5 plus recall at a fixed false-positive rate.
- **Simulator artifact checks.** Look for perfectly periodic fractal textures, PML reflections, an ideal direct wave, and the absence of system ringing. Ablate these, for example by testing on simulations with PML or cell size changed, to verify the detector is not keying on them.
- **Polarity-specific leakage.** If all positives in training are air voids and all negatives are host-only, a detector may learn "a hyperbola with sign X". The polarity test must therefore match void and bone at equal |Δε| (contrast magnitude) to separate polarity from contrast magnitude. This is what H1 requires.

### Gaps
- No GPR-specific paper systematically quantifying leakage across synthetic geometries was found.

## 7. GPR deep learning applied to fossils, bones, archaeology or burials

### Takeaway
No deep-learning GPR study on fossils or bone detection was found. Archaeological and burial work exists: a CNN/transfer-learning PhD thesis on graves reports over 90% accuracy on real data, RetinaNet hyperbola detection has been applied at an archaeological site, and there are early gprMax-trained archaeology feasibility studies. None quantifies a sim-to-real gap.

### Cited Findings
- **Green, A. (2020), "Detecting Graves in GPR Data…", PhD thesis, Bournemouth University.** CNNs with transfer learning on radargrams of medieval graves and time-slices of modern proxy clandestine graves; over 90% accuracy. The author notes more training data would help. - [Bournemouth eprints](https://eprints.bournemouth.ac.uk/34284/1/GREEN,%20Ashely_Ph.D._2020.pdf)
- **"Hyperbola Detection with RetinaNet and Comparison of Hyperbola Fitting Methods in GPR Data from an Archaeological Site" (2022).** - [ResearchGate](https://www.researchgate.net/publication/362388307_Hyperbola_Detection_with_RetinaNet_and_Comparison_of_Hyperbola_Fitting_Methods_in_GPR_Data_from_an_Archaeological_Site)
- **"GPR Data Processing and Interpretation Based on AI Approaches: Future Perspectives for Archaeological Prospection" (2022).** A review. - [ResearchGate](https://www.researchgate.net/publication/362002730_GPR_Data_Processing_and_Interpretation_Based_on_Artificial_Intelligence_Approaches_Future_Perspectives_for_Archaeological_Prospection)
- **"Deep Learning Approaches for GPR Detection for Archaeological Applications" (2025)** states that simulation-based training can be effective where annotated samples are scarce. - [ResearchGate](https://www.researchgate.net/publication/396187369_Deep_Learning_Approaches_for_Ground_Penetrating_Radar_Detection_for_Archaeological_Applications)
- **American Journal of Student Research (Oct 2025).** A student paper that used gprMax to synthesise archaeological features (walls, graves) because annotated archaeological GPR data are scarce. Its results are preliminary. - [AJOSR PDF](https://ajosr.org/wp-content/uploads/journal/published_paper/volume-3/issue-5/ajsr2025_4MAi6rdG.pdf)
- **"Radar diagnostic testing for classification of unmarked graves" (SN Applied Sciences, 2025).** Proposes synthetic responses to supplement measured grave signatures, and warns that grave-signature diversity may require thousands to millions of training samples. - [Springer](https://link.springer.com/article/10.1007/s42452-025-07949-4)
- **"Machine learning applications in archaeological practices: a review" (arXiv:2501.03840).** - [arXiv](https://arxiv.org/pdf/2501.03840)

### Inferences
- A polarity-controlled gprMax study of bone versus void, with transfer to digitized fossil B-scans, appears to be novel based on this search.
- Archaeological grave studies are the nearest analogues for clutter and host heterogeneity (backfill contrast). The Green thesis is the best real-data reference point for achievable accuracy.

### Gaps
- No study was found that measured the dielectric polarity of fossil bone in GPR in an ML context.
- No ML papers were found for the Sicily theropod or Peru whale GPR surveys. These should be checked by the fossil-data researcher.
- Exact metrics for the RetinaNet archaeology paper were not retrieved.
