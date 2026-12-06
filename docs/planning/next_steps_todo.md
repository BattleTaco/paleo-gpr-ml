# Next Steps TODO

**Last updated**: 2026-12-03
**Context**: EDA, literature review, classification baseline, Grad-CAM analysis, and object detection baseline are all complete. The project is transitioning from "can I detect anomalies in infrastructure GPR?" (yes) to "can I detect fossil-like anomalies?" (the actual research question).

---

## Where I am

### Completed
- [x] EDA on GPR B-scan dataset (`notebooks/01_gpr_data_exploration.ipynb`, 25+ figures)
- [x] Data understanding doc (`docs/reference/data_understanding.md`)
- [x] Leak-proof train/val/test splits by original image ID (`src/data/build_splits.py`)
- [x] Classification baseline: SimpleCNN 96.7%, ResNet18 99.5% (`notebooks/02_baseline_classification.ipynb`)
- [x] Literature review: 6 papers read, reading notes for all in `papers/reading_notes/`
- [x] Literature matrix with gap analysis (`docs/reference/literature_matrix.md`)
- [x] Literature synthesis (`docs/notes/03_literature_synthesis.md`)
- [x] Research contribution framing (`docs/notes/05_research_contribution.md`)
- [x] Grad-CAM analysis (`notebooks/03_gradcam_analysis.ipynb`, 10 figures)
  - Cavities: 51% attention in bbox, 88% bbox covered (model sees the anomaly)
  - Utilities: 18% attention in bbox (model uses broader context, not just the target)
- [x] Object detection baseline (`notebooks/04_object_detection.ipynb`)
  - YOLOv8n 2-class: mAP@0.5 = 0.581
  - YOLOv8n binary: mAP@0.5 = 0.600
  - False positive rate on intact: 0.7%
- [x] Detection data prep script (`src/data/prepare_detection_data.py`, both 2class and binary modes)
- [x] Synthetic data plan written (`docs/planning/synthetic_data_plan.md`)
- [x] Detection experiment spec (`docs/experiments/experiment_02_detection.md`)
- [x] **Dedicated conda research env `paleo-gpr-ml` built + verified** (2026-06-10, `docs/notes/07_environment_setup.md`, `environment.yml`, `environment.lock.yml`). Python 3.11, torch 2.12 (MPS: True), ultralytics/monai/timm/albumentations all import. OpenMP collision fixed via persisted `KMP_DUPLICATE_LIB_OK=TRUE`. **gprMax deferred** (not on PyPI; source build is a mac/arm64 rabbit hole; FDTD runs on the CUDA box anyway).
- [x] **1D forward-model physics validation** (2026-06-10, `docs/notes/08_forward_model_1d_validation.md`, `src/data/forward_model_1d.py`, `tests/test_forward_model_1d.py`, `results/figures/forward_model_1d_polarity.png`). Cheap sanity check before FDTD. 11 physics tests pass; ruff/mypy clean. **Key finding: bone (high eps) and cavity (low eps) are polarity-inverted, and bone contrast is ~1.7x weaker than cavity.** -> concrete domain-gap hypothesis for the transfer phase.
- [x] **Defensible hypothesis locked** (2026-06-10, `docs/notes/09_research_hypothesis.md`). Retired the fragile "first ML" headline; thesis is now a **mechanistic transfer study** (H1: void->fossil transfer fails via polarity inversion; characterize + close it) with falsifiable H1a-d, a causal control, a real-fossil anchor (digitize from literature), and a physics baseline. Grounded in the accepted sim-to-real/domain-adaptation GPR literature.
- [x] **Experiment pre-registered** (2026-06-10, `docs/experiments/experiment_03_transfer.md`). Conditions, metrics, >=5-seed/bootstrap-CI analysis, pre-set decision rules, reviewer-objection defense map, planned figures, gated milestones. Governs all transfer work.
- [x] **Research guidelines + integrity gate** (2026-06-10, `docs/research_guidelines.md`, `research-integrity-check` skill). Standing publishable-research practices + a pre-result checklist to run before claiming any finding.
- [x] **Controlled gprMax generator built** (2026-06-10, `docs/notes/10_synthetic_generator.md`, `src/data/generate_gprmax_models.py`, `configs/synthetic_controlled.yaml`, `tests/test_generate_gprmax_models.py`). Emits paired void/bone/anti_bone/null `.in` files that differ ONLY in target dielectric (the H1b causal control, verified byte-identical apart from eps). 9 tests, ruff/mypy clean. **Not yet simulated**, gprMax runs on the CUDA box; fidelity gate pending.
- [x] **Physics baseline built (Cbase)** (2026-06-10, `docs/notes/11_polarity_baseline.md`, `src/models/polarity_matched_filter.py`, `src/models/run_polarity_baseline.py`, `tests/test_polarity_matched_filter.py`, `results/figures/polarity_baseline.png`, `results/tables/polarity_baseline.csv`). Polarity matched filter, non-ML reference for the ML detectors. Classifies void/bone/anti_bone/null correctly on clean traces; anti_bone reads void-like (early support for H1b). Holds polarity under noise to ~0.7 noise/signal. 8 tests, full suite 28/28, ruff/mypy clean. Runs on Mac, no gprMax needed. 2D version waits on synthetic B-scans.
- [x] **Repo cleanup pass** (2026-06-10). Reorganized docs into `notes/` (journal), `experiments/`, `planning/`, `reference/`, with `docs/README.md` + `docs/notes/README.md` indexes; updated all cross-references. Removed AI tells (em dashes, "--") from everything written this work; switched the plural voice to first-person singular so it reads as sole-author. Mirrored the journal and key docs to the Obsidian vault at `Personal Research/paleo-gpr-ml/`. Tests still 28/28.
- [x] **CUDA-machine pipeline ready** (2026-06-10). `src/data/process_gprmax_output.py` converts merged gprMax B-scans to images + YOLO labels (box from known geometry; 6 tests). `notebooks/05_synthetic_data_generation.ipynb` is a detailed, run-it-yourself notebook (GPU check, generate, run gprMax, fidelity gate, convert, visualize). `requirements-cuda.txt` installs nightly cu128 PyTorch for the RTX 5090 (Blackwell, sm_120). `docs/notes/12_cuda_runbook.md` is the setup runbook. Full suite 34/34, ruff/mypy clean. Everything left ready for the personal machine.

- [x] **Specimen photo track: env + foundation models** (2026-12-03, `docs/notes/13_specimen_photo_setup.md`, `src/vision/foundation_check.py`). Repo `.venv` with stable torch 2.14.1+cu130 on the 5090 (nightly no longer needed). SAM 2 (sam2.1-hiera-large) and DINOv2-large load and run: 0.036 s per SAM mask, ~690 DINOv2 images/s, 1.6 GB VRAM. Suite 34/34. Photos not in the repo yet, they go in `data/raw/specimen_photos/` (gitignored).
- [x] **GBIF specimen photo pilot pipeline** (2026-12-03, `docs/notes/14_gbif_pilot_pipeline.md`, `configs/gbif_pilot.yaml`, `src/data/download_gbif_specimens.py`, `src/vision/filter_photo_type.py`, `src/vision/segment_specimens.py`, `src/vision/embed_specimens.py`). CC0 fossil photos from GBIF, 15 classes x 250, spread over 11 to 17 museums per class with a 50% cap. SigLIP 2 filter drops NHMUK register scans and label cards. Grounding DINO box prompt cut tiny SAM masks from 11 to 2 of 49 on the test run. Full pilot: 3697 photos from 6 museums.
- [x] **gprMax running on the 5090, pilot simulated, fidelity check run (did not pass)** (2026-12-03, `docs/notes/15_gprmax_on_5090.md`, `src/data/run_gprmax_models.py`, `src/data/check_gprmax_fidelity.py`, `results/figures/gprmax_fidelity_*.png`, `results/tables/gprmax_fidelity.csv`). gprMax 4.0.2 from a PyPI wheel into the repo `.venv`, GPU via OpenCL (pycuda can't build here: no MSVC, no CUDA toolkit, no admin). GPU matches CPU to ~6e-6, but on the 2D pilot grid the CPU is ~4x faster per B-scan (GPU wins past ~0.4M cells: 4x at 1.6M, 11x in 3D). 32 pilot B-scans simulated, merged, converted to images + YOLO labels (16 s per B-scan effective). Fidelity: 800 MHz cells pass polarity (bone vs void ~-0.98) and control magnitude (anti/bone 0.94-1.00); 400 MHz fails (10 cm target below tuning thickness); hyperbola velocity fit biased +10-17% (simulator velocity itself checks out within ~3%). **Schettino's + - + triplet is a low-eps porous-bone signature**, the opposite of my `bone` class. Suite 39/39.
- [x] **Experiment 04, museum shortcut in fossil photo embeddings** (2026-12-03, pre-registered in `docs/experiments/experiment_04_photo_shortcut.md`, results in `docs/notes/16_museum_shortcut_results.md`, `src/vision/shortcut_probe.py`, `results/experiment_04/`). 3407 photos, 15 classes, 6 museums. Filter audit, specimen groups and both mask gates done by three-annotator AI consensus with a logged amendment for each. P1, P2, P4 supported on DINOv2 and SigLIP 2 (G = 0.29 and 0.32); P3 not testable because the mask gate failed twice. Open: how much of the gap is photo setup versus different taxa per museum. Own-photo anchor (section 8) waits on my photos. Suite 40/40.
- [x] **Experiment 05, edge blanking** (2026-12-04, pre-registered in `docs/experiments/experiment_05_edge_blanking.md`, results in `docs/notes/18_edge_blanking_results.md`, `src/vision/blank_views.py`, `src/vision/edge_probe.py`, `results/experiment_05/`). Same probe set, three views (full, center with the outer 15% grey, ring with only that band), no crop. E1 supported (the band names the museum, P1 0.64), E2 refuted on DINOv2 (G drop 0.003) and inconclusive on SigLIP 2 (0.029, all from A_in falling; A_out flat on both), E3 supported (museum still readable from the center, P1 0.57 and 0.62). Genus-matched test not feasible on current data (3 usable genera). Suite 48/48.
- [x] **Experiment 06, museum erasure** (2026-12-04, pre-registered in `docs/experiments/experiment_06_museum_erasure.md`, results in `docs/notes/19_museum_erasure_results.md`, `src/vision/museum_erasure.py`, `results/experiment_06/`). LEACE on museum-within-class directions, refit in every fold, random-rank control. L1 supported (mechanically: linear museum probe at chance), L2 refuted on both backbones (A_out gain -0.019 DINOv2, -0.008 SigLIP 2), L3 signs agree. Exploratory kNN: museum still readable after erasure (0.31 and 0.30 above chance). Suite 55/55.
- [x] **Experiment 07, genus-matched** (2026-12-04, pre-registered in `docs/experiments/experiment_07_genus_matched.md`, results in `docs/notes/20_genus_matched_results.md`, `src/data/download_gbif_genus.py`, `src/vision/genus_probe.py`, `results/experiment_07/`). 4926 photos, 47 eligible genera. M1 supported (museum within genus, P1 0.44 and 0.49, balanced acc 0.93 and 0.98), M2 inconclusive (0.09, and post hoc a ceiling effect of P1 across k: normalised, no drop), M3 supported (G_genus 0.35 and 0.41, after the review fix), M4 supported. Suite 61/61.
- [x] **Experiment 08, setup attributes** (2026-12-04, pre-registered in `docs/experiments/experiment_08_setup_attributes.md`, results in `docs/notes/21_setup_attributes_results.md`, `src/vision/setup_attributes.py`, `src/vision/setup_probe.py`, `results/experiment_08/`). Six attributes, Qwen3-VL plus a PE + SigLIP v1 ensemble, Claude Sonnet reference in two passes plus a tiebreak. G0 failed on every attribute (kappa 0.01 to 0.45), so S1 to S5 weren't decided. Exploratory: the ensemble is the weak link; Qwen and the reference agree on scale, colour chart and views. Suite 69/69.
- [x] **Experiment 08b, rerun with Pixtral** (2026-12-04, `docs/experiments/experiment_08b_setup_attributes_rerun.md`, `docs/notes/22_setup_attributes_rerun_results.md`, `results/experiment_08b/`). Only annotator B changed. Only views passed G0 (colour chart missed by 0.001), so S1 to S5 not decided; no third annotator, as pre-registered. Qwen and Pixtral fail on different attributes; fill is a definition problem.
- [x] **Experiment 09, background swap** (2026-12-04, `docs/experiments/experiment_09_background_swap.md`, `docs/notes/23_background_swap_results.md`, `src/vision/background_swap.py`, `results/experiment_09/`). K0 mask gate failed (Sonnet 34 of 50 good, 0.68 against 0.70, 10 of 10 controls caught), W1 to W3 not decided. Most failures are multi-specimen photos, which would bias the swap toward the background. Suite 75/75.
- [x] **Experiment 09b**: background swap on single-view photos (note 24). W1 supported on both backbones, W2 not, W3 refuted as written; DINOv2 leans on the FMNH and YPM pair.
- [x] Hand-check of 09b composites: failed (S obvious 0.77 vs controls 0.50), so 09b stays out of the paper (note 24).
- [x] Pre-register experiment 10 (`docs/experiments/experiment_10_cutout_probe.md`): museum probe trained and scored inside full, cutout and background-only views of the 09b pool; M1 to M3 plus a genus guard D0.
- [x] Run experiment 10 (note 25): D0 passes, M1 refuted, M2 and M3 supported. Cutting out the background doesn't remove the museum signal.
- [x] Pre-register and run the outline follow-up, experiment 10b (note 26): O1 refuted, O2 and O3 supported, O4 supported. The signal is in gross shape, much of it elongation; O3 is weak because GrabCut started from SAM's box.
- [x] Experiment 10c (note 27): box-free BiRefNet elongation. R0 passes, E1 supported, E2 inconclusive (0.72 [0.38, 1.15]); 54 YPM rock close-ups with arbitrary SAM masks explain the spread, and without them K_R is 1.00 (post hoc). Leans material.
- [x] Screen rock close-ups out of the pool: `_elong/screen.csv` flags 56 rock close-ups and 95 photos where the two segmenters disagree (10c section 9). Dropping them leaves every 10 and 10b ratio on the same side of its bars. A later mask experiment should pre-register which flags it drops.
- [x] ~~Optional: specimen dimensions from catalogue records.~~ Not possible: in a GBIF sample of 10 records per museum only MNHNL publishes dimensions, so museums can't be compared.
- [x] Experiment 11 (note 28): species-matched probe. S1 supported on both backbones (K_sp 0.96, 1.00); the species mix isn't the museum signal. 13 of 14 cells are FMNH against YPM.
- [x] Same species and same locality for FMNH and YPM (experiment 12, note 29). GBIF only shares state and county across the two; county left 2 cells, state 7, so the guard failed and it's not decided. K_loc 1.00 and 1.01 point the same way as experiment 11.
- [x] Draft of the museum-photo paper section, experiments 04 to 12 (`docs/paper/museum_photos_section.md`), with the summary figure `results/figures/museum_photo_summary.png`.
- [ ] Before submission: decide sentence or footnote for experiment 12; rerun `research-integrity-check` on the draft next to the radar sections (first pass done, 2026-12-06).
- [ ] README status line still says photo experiments 04 to 08; update it after PR #10 merges (that PR edits the lines next to it).
- [ ] **Next on the photo side**: separate setup from content below genus. Same specimen photographed by two museums (casts, exchanged material) if GBIF has enough, or a within-genus check of what the probe uses (background, scale bars, fossil crop).

### Key results so far
- Classification is trivially easy on this dataset (99.5%). Not the interesting problem.
- Detection is meaningfully harder (mAP 0.60). This is the real task.
- Binary anomaly detection (cavity + utility = "anomaly") works as well as 2-class and is the right framing for fossil prospecting.
- The model learns physically meaningful features for cavities but uses whole-image context for utilities.
- False positive rate is near-zero (0.7%), meaning the detector cleanly separates "something" from "nothing."
- Literature confirms: nobody has done ML + GPR + fossils. This is a genuine gap.
- Forward model confirms the physics: bone reflects with **opposite polarity** to the cavities in my training data, and ~1.7x weaker. Transfer from cavity-trained models to bone is therefore not guaranteed, this is now an explicit, testable research hypothesis.
- Photo track (experiment 04): frozen foundation-model embeddings of museum fossil photos carry strong museum identity, and a class probe loses about 0.3 balanced accuracy on a museum it hasn't seen. The cause (photo setup or collection content) is still open.

---

## What to do next (in priority order)

> **2026-12-03, gate before anything else (note 15):** the fidelity check did not pass, so no
> synthetic B-scan gets used for training yet. In order:
> 1. ~~Decide how to amend H1 for the Schettino finding.~~ Done 2026-12-03: amendment A1 (experiment_03
>    section 11, note 09). Bone becomes a sweep of r relative to each host (porous +0.20, null, mineralized
>    -0.20), limestone 6 -> 8.4 from Garilli's velocities, 10 values x 2 hosts x 40 cells =
>    800 B-scans (~3.6 h CPU). Sweep support in
>    `generate_gprmax_models.py` and the porous 2.5 point in `check_gprmax_fidelity.py` done
>    2026-12-03 (note 15, "A1 code step"). Sweep fidelity checks 1-2 written and run on the 800 MHz half of the
>    A1 grid (40 B-scans): all 4 cells pass signs and mirror amplitudes, after fixing a
>    first-arrival pick bug (note 15).
> 2. ~~Decide what to do with 400 MHz on 10 cm targets.~~ Decided 2026-12-03 (D1, note 15): kept and
>    reported as the tuning-regime condition, never gated; polarity gates count 800 MHz only.
>    New evidence 2026-12-03 (note 15): with known-sign flat references and a phase readout, high-eps
>    targets read cleanly at 400 MHz, but near a quarter wavelength the top and base echoes merge and
>    the first arrival's sign flips (held-out sand r = -0.20 read positive). A thin-bed rule set
>    from physics failed its held-out confirmation (12/14 decided, 1 wrong). 800 MHz is clean on
>    every readout. A thickness sweep or a two-interface inversion would be needed to keep 400 MHz.
> 3. Replace the limb-picking hyperbola fit (cross-correlation picks or a migration velocity scan).
>    Done 2026-12-03 (tracked picks + exact cylinder path, note 15). It wasn't the picks: a
>    full-space control reads v within 0.3%, and the remaining +15-24% on the real cells comes from
>    the antennas sitting on the air-ground interface. Full-space control added as check 3b (passes).
>    Decided 2026-12-03 (D2): 3b gates kinematics, check 3 is reported as the air-ground bias.
>    **Hard condition:** build a half-space travel-time model before any velocity or depth from
>    these readouts is used on real data.
> 4. ~~Fix the Sicily citation everywhere: first author is V. Garilli, not Catanzariti.~~ Done 2026-12-03.
> 5. (Grid convergence 2026-12-03: identical sequences at 2, 1 and 0.5 mm, peaks within 0.2%, so
>    this is physics, not grid.) Schettino re-run at A1 values: all bone-alone and porous variants
>    give the expected signs, but
>    eps 15 on the Mn layer gives - - + - instead of - + -. Decided 2026-12-03 (D3): the hand-written
>    string was wrong; check 4 now gates on r >= 0.90 against an exact 1D stack prediction, all six
>    variants kept (lowest r 0.961, passes). Open, not gated: FDTD peaks are 1.19 to 1.31x the 1D ones.
> 6. Work through the prioritized change list at the end of
>    `docs/research/gpr_readout_and_transfer/report.md` (2026-12-03 literature sweep): known-sign flat
>    references and a phase-based polarity estimator with an "undetermined" band for 400 MHz, an
>    onset (AIC) picker, and an exact-series 2D cylinder check. Done so far: same-phase picks and
>    the exact cylinder path (item 3), and the 1 mm / 0.5 mm rerun (item 5, didn't change it).
> 8. Thickness sweep (h / lambda_in 1/20 to 2, both hosts, both signs of r), arc rule and its
>    criterion frozen as of 2026-12-03. Maps where 400 MHz polarity stops being observable.
> 7. ~~Re-run `check_gprmax_fidelity.py`.~~ Done 2026-12-03 with D1 to D3: gate `pass: true`
>    (summary_a1.json). Next: generate the full A1 set (about 80 min at pilot
>    geometry on CPU, about 10 h for deeper scenes with CPU and GPU together, sizes in note 15).

> **2026-06-10 reframe:** The thesis is now the falsifiable hypothesis **H1** in
> `docs/notes/09_research_hypothesis.md` (void→fossil transfer fails due to polarity
> inversion; characterize + close it). That reorders the work below: spec the experiment
> *before* the model code, and make the synthetic generator produce the **controlled**
> void/bone/anti-bone/null sets H1 needs, not just generic "fossil-like targets."

### 0. Formalize the experiment spec, [x] DONE (2026-06-10)
Pre-registered in **`docs/experiments/experiment_03_transfer.md`**: the train x test matrix (C0-C4 + baselines), exact metric definitions, the >=5-seed / bootstrap-CI analysis plan, pre-set decision rules for H1a-d, a reviewer-objection -> defense map, planned paper figures (T1, F1-F6), and gated milestones. Frozen; any post-hoc change must be logged there with date + reason.

**This spec now GOVERNS the transfer work below.** Steps 2 and 3 (transfer experiment, extra architectures) are subsumed by experiment_03 §2 (conditions) and §5 (two architecture families). Step 1's generic "fossil-like targets" is superseded by the controlled **void / bone / anti-bone / null** design (experiment_03 §3.2). Read experiment_03 as the source of truth; the older steps below are kept for their implementation detail only.

### 1. Synthetic GPR Data Generation with gprMax

**Why**: I need synthetic fossil-like targets to test whether the detector transfers from infrastructure anomalies to paleontological targets. This is the core research question. **Now scoped to H1:** generate the *controlled* comparison sets, void (ε=1), bone (ε≈7-12), anti-bone (low-ε, equal |contrast| to bone, for the H1b causal control), and null (no contrast), with geometry/clutter held constant across target types. Plus the real-fossil digitization (H1d anchor) and a physics baseline (polarity-triplet matched filter).

**Plan is written**: `docs/planning/synthetic_data_plan.md` has full details. Key parameters:

| Parameter | Values |
|---|---|
| Bone permittivity | 7-12 (from Schettino et al. 2024) |
| Sediment permittivity | 3-5 (dry sand), 10-25 (wet) |
| Target shapes | Elliptical bone fragment, bone cluster, articulated skeleton approx |
| Depths | 0.3-1.5 m |
| Frequencies | 400 MHz, 800 MHz |
| Host media | Dry sand, wet sand, dry clay, loam |
| Target dataset size | ~475 synthetic B-scans |

**Steps**:
1. Install gprMax (`pip install gprMax` or build from source). Test with a simple model.
2. Create `src/data/generate_gprmax_models.py`, script that programmatically generates gprMax input files with parameterized target geometry, depth, host medium, and antenna frequency.
3. Run simulations. Each model produces one synthetic B-scan. Start with a small batch (10-20) to validate, then scale up.
4. Create `src/data/process_gprmax_output.py`, convert gprMax HDF5 output to 224x224 JPEG images matching my real data format. Generate corresponding YOLO annotation files from known target positions.
5. **Validation checks before training**:
   - Visual plausibility: do synthetic B-scans look like real GPR data?
   - Polarity triplet: verify bone targets produce the positive-negative-positive pattern from Schettino et al. (2026-12-03: that triplet belongs to low-eps bone, see note 15)
   - Hyperbola shape: compare synthetic bone hyperbolas with real utility hyperbolas
   - Add realistic noise to synthetic data
6. Create `notebooks/05_synthetic_data_exploration.ipynb`, visualize and validate the synthetic data, compare with real data side by side.
7. Write notes in `docs/notes/07_synthetic_data_notes.md`.

**Risk**: gprMax simulations can be slow. If compute is a bottleneck, start with 2D models (faster) and a smaller dataset. The plan calls for ~475 B-scans, but even 50-100 would be enough for initial transfer experiments.

### 2. Transfer Learning Experiment (Synthetic -> Detection)

**Why**: This is the experiment that answers the research question. Can a detector trained on infrastructure GPR data find fossil-like targets?

**Steps**:
1. **Phase 1: Infrastructure-only baseline** (already done). YOLOv8n binary detector, mAP@0.5 = 0.600.
2. **Phase 2: Synthetic pretraining**. Pretrain YOLOv8n on synthetic data (all target types including fossil-like), then fine-tune on real infrastructure data. Compare with Phase 1.
3. **Phase 3: Transfer to fossil targets**. Take the Phase 2 model and test on held-out synthetic fossil-only B-scans. Can it detect fossil-like targets it was pretrained on but never saw during fine-tuning?
4. **Phase 4 (aspirational)**: If I can find any published raw GPR data from a paleontological site, test on that.
5. Create `notebooks/06_transfer_experiment.ipynb`.
6. Write up in `docs/notes/08_transfer_experiment_notes.md`.

**Metrics to report**: mAP@0.5 at each phase, per-target-type AP, false positive rate, visual examples of detections on synthetic fossil data.

### 3. Experiment with Additional Detection Architectures

**Why**: The literature uses both YOLO and Faster R-CNN for GPR detection. Comparing architectures strengthens the paper.

**Steps**:
1. Train Faster R-CNN (torchvision, ResNet50-FPN backbone) on same detection data.
2. Compare mAP with YOLOv8n.
3. Optionally try YOLOv8s (small) to see if a larger model helps.
4. Add results to `results/tables/detection_results.csv`.

**Lower priority than synthetic data. Do this if time permits or if YOLO results are weak.**

### 4. Deeper Grad-CAM / Feature Analysis

**Why**: The Grad-CAM results for utilities were surprising (model doesn't focus on the bbox). Understanding this better could inform the paper narrative.

**Steps**:
1. Run Grad-CAM on intermediate layers (not just layer4) to see where the model starts distinguishing classes.
2. Try Grad-CAM++ or Score-CAM for comparison.
3. Compute feature similarity between cavity regions and utility regions in the model's embedding space.
4. Test whether the model's features cluster by class in a meaningful way (t-SNE or UMAP on penultimate layer features).
5. Add to `notebooks/03_gradcam_analysis.ipynb` or create a new notebook.

**Lower priority. Do after synthetic data experiment.**

### 5. Paper Writing Preparation

**Why**: The project has enough results for at least a workshop paper or short conference paper.

**Steps**:
1. Create `docs/paper_outline.md` with the narrative structure:
   - Problem: fossil prospecting is slow, GPR can detect bones, ML can detect GPR anomalies, nobody has combined them
   - Method: train on infrastructure GPR, generate synthetic fossil targets, test transfer
   - Results: classification baseline, detection baseline, Grad-CAM analysis, synthetic data quality, transfer results
   - Discussion: what worked, what didn't, implications for fieldwork
2. Collect all figures into a coherent set. Current inventory:
   - EDA: 16 figures in `results/figures/`
   - Grad-CAM: 10 figures
   - Detection: 3 figures + YOLO training curves
   - Synthetic data: TBD
3. Draft the methods section first (easiest, most concrete).
4. Identify target venue (see `docs/notes/05_research_contribution.md` for options).

**Start this after the synthetic data and transfer experiments are done.**

---

## File inventory (what exists where)

### Notebooks
| File | Status | Description |
|---|---|---|
| `notebooks/01_gpr_data_exploration.ipynb` | Complete | EDA, 25+ figures |
| `notebooks/02_baseline_classification.ipynb` | Complete | SimpleCNN + ResNet18, 99.5% acc |
| `notebooks/03_gradcam_analysis.ipynb` | Complete | Grad-CAM on both models, bbox overlap |
| `notebooks/04_object_detection.ipynb` | Complete | YOLOv8n 2-class + binary, mAP 0.60 |
| `notebooks/05_synthetic_data_exploration.ipynb` | **Not created** | Validate synthetic gprMax data |
| `notebooks/06_transfer_experiment.ipynb` | **Not created** | Synthetic pretrain -> fossil detection |

### Scripts
| File | Status | Description |
|---|---|---|
| `src/data/build_splits.py` | Complete | By-ID train/val/test splits |
| `src/data/prepare_detection_data.py` | Complete | YOLO-format detection data |
| `src/data/generate_gprmax_models.py` | **Not created** | Generate gprMax input files |
| `src/data/process_gprmax_output.py` | **Not created** | Convert gprMax output to images |

### Documentation
| File | Status | Description |
|---|---|---|
| `docs/research_log.md` | Up to date | 4 dated entries |
| `docs/reference/data_understanding.md` | Complete | Dataset documentation |
| `docs/reference/literature_matrix.md` | Complete | 6 papers + gap analysis |
| `docs/planning/synthetic_data_plan.md` | Complete | gprMax parameters and strategy |
| `docs/experiments/experiment_01_baseline.md` | Complete | Classification spec |
| `docs/experiments/experiment_02_detection.md` | Complete | Detection spec |
| `docs/planning/immediate_research_todo.md` | Phase 1 complete | Updated with Phase 2 items |

### Notes
| File | Description |
|---|---|
| `docs/notes/01_gpr_eda_notes.md` | EDA findings |
| `docs/notes/02_baseline_experiment_notes.md` | Classification results |
| `docs/notes/03_literature_synthesis.md` | Cross-paper synthesis |
| `docs/notes/04_gradcam_notes.md` | Grad-CAM findings |
| `docs/notes/05_research_contribution.md` | Novelty framing |
| `docs/notes/06_detection_experiment_notes.md` | Detection results |

### Reading notes
All 6 in `papers/reading_notes/01_*.md` through `06_*.md`.

### Models
| File | Description |
|---|---|
| `results/models/simple_cnn_best.pt` | SimpleCNN 96.7% |
| `results/models/resnet18_best.pt` | ResNet18 99.5% |
| `results/detection/yolov8n_2class/weights/best.pt` | YOLOv8n 2-class mAP 0.581 |
| `results/detection/yolov8n_binary/weights/best.pt` | YOLOv8n binary mAP 0.600 |

---

## Quick-start for next session

```bash
conda activate paleo-gpr-ml
cd /home/michael-ramirez/GitHub/personal/paleo-gpr-ml

# Check what's new
git status
cat docs/planning/next_steps_todo.md

# Next action: install gprMax and start synthetic data generation
# See docs/planning/synthetic_data_plan.md for full details
```

**First thing to do**: Install gprMax, create a simple test model, verify it runs, then start building the parameterized model generation script.
