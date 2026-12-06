# Research Log

Chronological record of research progress, decisions, and open questions for the paleo-gpr-ml project.

---

## 2026-03-23 - Initial EDA on GPR Dataset

### What I did

- Ran full exploratory analysis on the GPR B-scan dataset in notebook `01_gpr_data_exploration.ipynb`
- Cataloged all 2,524 images across 6 directories (3 original, 3 augmented)
- Parsed and validated YOLO and VOC bounding box annotations
- Computed pixel intensity distributions, depth profiles, frequency spectra
- Analyzed augmentation diversity via SSIM
- Built a simple RF classifier on image-level features as a sanity check
- Generated 16 figures saved to `results/figures/`

### What I learned

- The effective dataset is ~285 unique scenes. The 2,239 augmented images are mild transforms. This is much smaller than it looks on the surface.
- Classes are separable even with basic statistics (mean intensity, edge density, etc.). A CNN should have plenty to work with.
- Original images are a mess: variable sizes, RGB, no annotations. The augmented set is the practical training data.
- There's a real data leakage risk. Must split by original image ID, not by individual image. If augmented copies of the same scene end up in both train and val, I'll get inflated metrics that mean nothing.
- Spatial bias exists in bbox placement. The model could potentially cheat by learning location instead of pattern.
- Depth profiles are genuinely different between classes. The vertical structure of B-scans carries class-discriminative information, which makes sense physically. Cavities, utilities, and intact subsurface all interact differently with the radar pulse at different depths.

### What confused me

- Not sure what augmentation pipeline was used to create the augmented set. The dataset doesn't document this anywhere I can find. Knowing the exact transforms matters for deciding what additional augmentation to apply during training.
- The originals have no annotations at all. Did whoever created this dataset annotate from scratch on the augmented versions? Or did they annotate originals first and the annotations got lost? This is a gap in the dataset provenance that bugs me.

### Decisions made

- Start with 3-class classification on augmented images (intact vs cavities vs utilities)
- Split by original image ID (70/15/15)
- Use grayscale, normalize to [0, 1]
- Don't use original images in first experiment (too messy, no annotations)
- First model: simple CNN or fine-tuned ResNet18

### What to do next

- Build data preparation script with ID-based splits
- Write baseline experiment spec
- Start the classification baseline notebook
- Eventually: read the papers and create reading notes (Workstream A)

---

## 2026-03-23 - Baseline Classification Experiment

### What I did

- Built `src/data/build_splits.py` to create leak-proof train/val/test splits by original image ID
- Created and ran `notebooks/02_baseline_classification.ipynb` with two baselines:
  - SimpleCNN (4 conv blocks, ~500K params): 96.7% test accuracy
  - ResNet18 (pretrained, fine-tuned, ~11M params): 99.5% test accuracy
- Both trained with weighted cross-entropy, AdamW, cosine scheduling
- Generated confusion matrices, training curves, error analysis, confidence distributions

### What I learned

- Classification on this dataset is essentially solved. Both models clear the 70% bar easily, and the ResNet is near-perfect.
- The by-ID split works. No obvious leakage. Train-val gaps are tiny (SimpleCNN ~0.9%, ResNet ~0%).
- The intact class has 482 unique IDs, not 75. The augmented filenames don't directly correspond to the original directory count. More diversity than expected.
- Even the simple CNN crushes it, which means the classes are trivially separable at the image level. Not surprising given the EDA showed strong differences in intensity, texture, and depth profiles.
- The interesting challenge isn't classification on this dataset. It's detection (localizing anomalies) and generalization (working on new GPR data).

### Decisions made

- Classification baseline is done. No need to iterate further on this task.
- Next priority: object detection using YOLO annotations
- Grad-CAM analysis is worth doing to verify the model looks at the right regions
- Synthetic data planning should start soon, because the real research question is about generalization

### 3 things I learned
1. Pre-augmented datasets with distinct classes can make classification trivially easy, even with honest splits
2. Simple architectures are surprisingly strong when signal-to-noise ratio is high
3. The EDA predicted this outcome. The RF sanity check and feature separability analysis basically told me the classes are well-separated

### 2 things I still don't understand
1. Why the intact class has 482 unique IDs when there are only 75 originals. Naming convention mismatch?
2. Whether the model's near-perfect accuracy comes from learning real GPR physics or dataset-specific patterns

### 1 thing I want to investigate next
Grad-CAM on the trained ResNet18 to see what spatial regions drive predictions

---

## 2026-03-23 - Grad-CAM Analysis and Object Detection

### What I did

- Ran Grad-CAM analysis on both trained models (notebook `03_gradcam_analysis.ipynb`)
- Built detection data preparation script (`src/data/prepare_detection_data.py`)
- Trained YOLOv8n on 2-class (cavity vs utility) and binary (anomaly) detection
- Evaluated on held-out test set with by-ID splits

### What I learned

- **Cavities: the model genuinely sees the anomaly.** 51% of Grad-CAM attention falls inside the cavity bounding box, and 88% of the bbox is covered. The classification model is looking at the right region.
- **Utilities: the model uses broader context.** Only 18% of attention is inside the utility bbox. The model classifies correctly but looks at the whole image pattern, not the annotated target specifically. This makes sense because hyperbolic tails extend well beyond the bbox.
- **Detection mAP@0.5 is ~0.60.** Both 2-class (0.581) and binary (0.600) framings work. Binary is slightly better.
- **False positive rate on intact images is 0.7%.** Only 1 out of 148 intact test images triggered a false detection. The detector cleanly separates "something" from "nothing."
- **Utilities are easier to detect than cavities.** AP@0.5: utility 0.625 vs cavity 0.538. The hyperbolic signature is geometrically distinctive.

### Decisions made

- Binary anomaly detection is the better framing for fossil work (don't need to distinguish target types)
- Detection baseline is established. Ready for synthetic data experiment.
- Grad-CAM confirms the classification model learns physically meaningful features (at least for cavities)

### What to do next

- Generate synthetic fossil-like GPR data with gprMax
- Test transfer from infrastructure detection to fossil-like targets
- Write up everything so far as a coherent research narrative

---

## 2026-03-23 - Literature Review (6 Papers)

### What I did

- Read all 6 papers in `papers/references/` and wrote detailed reading notes for each in `papers/reading_notes/`
- Built out the literature matrix in `docs/reference/literature_matrix.md` with gap analysis
- Papers covered: AI in Paleontology (review), GPR Vertebrate Skeleton Detection (Ica Desert whale), GPR Dinosaur Bones Sicily (theropod in cave), GPR AI Review (archaeological prospection), Fossil CT Segmentation (protoceratopsian skulls), Fossil CT Acceleration (minimal annotation workflow)

### What I learned

- **The intersection of ML + GPR + fossils is genuinely empty.** Archaeological GPR detection with ML exists. Fossil detection with GPR exists (physics-based). Nobody has combined ML + GPR for fossil detection. This is the gap I'm filling.
- **Fossilized bone produces a positive-negative-positive polarity triplet** in GPR traces (Schettino et al.). Permittivity of mineralized bone is ~7-12 vs. ~3-5 for dry sediment. This contrast is detectable.
- **Hyperbolic signatures from bones look similar to utility hyperbolas.** The Sicily paper shows dinosaur bones producing diffraction hyperbolas that are geometrically similar to what pipes produce. This means my infrastructure GPR model might partially transfer.
- **gprMax synthetic data is standard practice** in GPR ML research. Multiple groups use it to supplement scarce real data. This validates my planned synthetic data pipeline.
- **Minimal annotations can work** if the architecture and augmentation are right. Knutsen achieved 0.96 Dice with only 18 annotated CT slices using UNet + EfficientNet-V2 + heavy augmentation.
- **Generalization across targets is hard.** Yu et al.'s CT model trained on protoceratopsian skulls completely failed on other dinosaur genera. I should expect similar brittleness and plan domain adaptation.

### Decisions made

- My research contribution is clear: first ML-based fossil detection from GPR data, bridging infrastructure GPR training data to paleontological targets via synthetic data.
- Should compare YOLO with Faster R-CNN for detection (both used in GPR literature).
- Synthetic data pipeline with gprMax should use dielectric values from Schettino et al. and reproduce the polarity triplet signature.
- Include Hilbert transform / instantaneous amplitude as an input feature (already implemented, validated by Sicily paper).
- Use Dice and IoU for evaluation if I do segmentation, not pixel accuracy.
- Consider iterative annotation workflow from Knutsen for scaling up GPR annotations.

### What to do next

- Grad-CAM analysis on trained ResNet18 to verify it learns real GPR features
- Object detection experiment (YOLO on cavities + utilities annotations)
- Synthetic data plan with gprMax for fossil-like GPR targets
- Consider Faster R-CNN as alternative to YOLO

---

## 2026-12-04 - Experiment 03 on the full A1 set: first H1 readout

Catch-up entry. Between March and now the work lived in notes 08 to 17 and in
`docs/experiments/experiment_03_transfer.md`; this log points at them instead of repeating them.

### What I did

- Simulated all 800 A1 B-scans in gprMax on the 5090 box (40 geometry cells per host, 10 sweep
  values each, 800 and 400 MHz). Setup and run in note 15.
- Ran the fidelity gate (deviations D1 to D3). It failed on 4 of 64 cells; the cause was a
  Hilbert wrap-around bug in the readout, not the physics. Fixed and diffed row by row before any
  training (D4, note 15).
- Fixed the label boxes (A3), switched to grouped 5-fold CV over cells (A2), added the column-hit
  check and null negatives (A4). All logged before training.
- Trained 75 YOLOv8n detectors (void, rm020, void_flip; 5 folds x 5 seeds).

### What I learned

- At IoU 0.5 the void-trained detector falls off a cliff at r = 0 (AP 0.98 to 0.24 at r = -0.2).
  Under the column-hit check it barely moves (0.98 to 0.97 in dry sand, 0.87 in limestone).
  Pre-registered verdicts: H1a and H1b box-confounded, H1c not supported.
- The cause is echo geometry: for dense targets the detector boxes the lens-focused base echo
  instead of the top (`results/tables/box_placement_void.csv`). Sign-flip augmentation doesn't
  help. Polarity, as such, does not break transfer on this set.
- Lens physics and the reference list behind it: `docs/research/gpr_readout_and_transfer/report.md`.

### What confused me

- How much of the residual 0.06 asymmetry at column hit is sign and how much is the weaker top
  echo at r = -0.3. Answered by A5 the same day (preliminary intervals): a sign-free envelope
  detector keeps the asymmetry (D 0.039, H1a 0.070, both clear of zero) and the same base-echo
  box slide. The residual is echo geometry, not sign (note 15). Final at 10,000 resamples:
  D 0.039 [0.023, 0.053], H1a 0.070 [0.053, 0.084].
- Analysis latency: the cell bootstrap is now batched (`APMetric`), 3.7 h to 100 s, verified
  against the old path to 1e-12 in tests and to 0.0005 on the real data (score ties).

### Decisions made

- Report H1 as not supported on the controlled set, with the IoU result as a box confound.
- A6 (physics label boxes, retrained, final): IoU 0.5 mirror D 0.67 [0.63, 0.70], so the cliff is real
  mislocalization, not the label convention. Physics labels close the IoU 0.3 gap (0.34 to 0.09) and
  shrink the column-hit gap to 0.017 [0.002, 0.031]; the box still starts on the base echo (note 15).
- A7 (antenna-model check) registered before any run (e6a556b); the H1d rewrite becomes A8.
- A7 part 1: with GSSI- and MALA-like 3D antenna models the base echo still beats the top on dense
  targets (8/8, ratio 1.36 to 1.77), lands where the A6 model says (8/8) and polarity flips as
  predicted (12/12). The lens is not an artifact of the 2D line source (note 15).
- A7 part 2 (B-scans, 25 void-trained detectors): detection carries over (P5 6/6). The box slide
  holds for the GSSI-like antenna but splits for the MALA-like one (P4 3/4, not supported as registered);
  no detector boxes the top echo alone with either.
- A8 / H1d (2026-12-05): on published fossil radargrams (Schettino 2024, Garilli 2023; 5 usable
  crops) the void-trained detector doesn't find bone (bone beats host 3/5, p = 0.50; scores 0.006 to
  0.10). No author-read dense bone exists in these sources, so the box-slide prediction is
  untestable on real data. The paper's real-data claim has to be scoped to that (note 15).
- A9 (2026-12-05): the A2 folds leaked (62/64 test cells had a shifted twin in training). On
  geometry-grouped folds H1a becomes supported (column hit 0.103 [0.058, 0.141]) and H1c hit-only;
  the sign control at column hit drops to 0.024 with a CI over zero. A9 is now the protocol (note 15).
- A9 downstream (2026-12-05): on A9 folds the envelope arm (A5) keeps the main verdicts, so sign
  still isn't what the detector uses. With physics labels (A6) the detection-level gap falls to
  0.042, under the 0.10 bar, so H1a's "supported" depends on the label convention; the IoU 0.5 gap
  (0.70) and mirror D (0.60) don't. Occlusion keeps its direction (base mask hurts more on 51/64
  and 50/64 cells, p <= 4e-6).
- A10 (2026-12-06): RT-DETR-l on A9 folds gives the same verdicts as YOLOv8n (H1a supported,
  column hit 0.122; mirror D box-confounded, column hit 0.017 with a CI over zero) and the same
  box slide (+0.63 box heights in limestone at r = -0.3). Architecture-agnostic, as registered.
  Paper T1 and F2 to F4 now carry all four arms (`results/figures/paper/`).
- A8 rerun on the A9 void detectors (2026-12-06): bone beats host 2/5 (p = 0.81), scores 0.004
  to 0.09; same reading as before. Paper F5 drawn from it.
- Recall at 0.1 FPPI (2026-12-06): the registered secondary metric was never computed until the
  integrity check caught it. Now in T1b. Same reading as AP: a gap at column hit on both families
  (YOLOv8n 0.31, RT-DETR 0.29), no sign effect clear of zero, gap gone with base-echo labels (0.05).
  No verdicts, since the 0.10 bar was set for AP. Note 15.
- A7 part 2 rescored on the A9 detectors (2026-12-06): P5 6/6, P4 2/4 (was 3/4). The GSSI-like
  antenna still slides; with the MALA-like one most detectors now draw a tall top-to-base box. No
  box on the top echo alone with either antenna.
- Status: final for the main arms (10,000 resamples, same verdicts as the preview). Physics reader (Cbase) read sign right on 576 of 576 images at 800 MHz, so sign is readable; the detector just does not use it.

---

## Questions Raised by the Literature (and EDA)

- ~~What radar signatures would fossilized bone produce compared to pipes or voids?~~ **Answered**: Positive-negative-positive polarity triplet, permittivity contrast of ~7-12 vs ~3-5.
- Will synthetic fossil-like geometry actually transfer to real geology? *Still open, but synthetic data is standard in GPR ML.*
- Is object detection better than segmentation for subtle radar anomalies? *Both used in literature. Detection (R-CNN, YOLO) for B-scans, segmentation (U-Net) for C-scans.*
- ~~How much preprocessing is standard in GPR ML papers?~~ **Answered**: Migration (Kirchhoff), Hilbert transform, gain correction. Varies by study.
- ~~Do most papers use raw radargrams or processed radargrams?~~ **Answered**: Both. Some detect on raw B-scans, others on migrated. No consensus.
- Would a binary anomaly framing work better than 3-class for the initial task? *Still open.*
- How should I handle the domain gap between synthetic and real data when I get there? *Still open, but fine-tuning on real data after synthetic pretraining is the common approach.*

---

## Methods to Borrow from the Literature

- **Preprocessing techniques**: Kirchhoff migration (collapses hyperbolas to points), Hilbert transform / instantaneous amplitude (highlights reflectors regardless of polarity), AGC gain correction
- **Augmentation ideas**: Full 360-degree rotation + flips (Knutsen), Albumentations library, negative sampling (2 negatives per 8-17 positives)
- **Detection framing approaches**: Faster R-CNN for B-scan detection (Verdonck, Pham), YOLO for object detection, U-Net for time-slice segmentation (Kücükdemirci)
- **Evaluation metrics beyond accuracy**: Dice coefficient, IoU, per-class recall, confusion matrices. Accuracy is misleading when background dominates.
- **Synthetic data strategies (gprMax)**: Generate synthetic B-scans with known target geometry and dielectric properties. Use for pretraining/hyperparameter tuning, fine-tune on real data. Include polarity triplet signature as physics constraint.
- **Annotation efficiency**: Iterative human-in-the-loop (Knutsen): label few -> train -> predict -> correct -> retrain. Test-time augmentation for free performance.
