# Next Steps TODO

**Last updated**: 2026-12-06
**Context**: Both threads have their pre-registered verdicts. Radar: experiment 03 is decided on
leak-free folds with two detector families (A1 to A10, note 15). Photos: experiments 04 to 12
(notes 16 to 29). The project is now in the write-up phase; the plan is `docs/paper/outline.md`.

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

- [x] **Experiment 03 run to its verdicts** (2026-12-03 to 2026-12-06, note 15, amendments A1 to A10 and D1 to D5 in experiment_03 section 11). 800-B-scan A1 sweep passed the fidelity gate; 75 YOLOv8n and 50 RT-DETR-l models on A9 geometry folds. H1a supported at column hit (0.10), mirror D box-confounded (sign costs nothing at detection level), H1c hit-only, H1d not supported on five published crops, dense-bone half untestable. Envelope input (A5), velocity-aware labels (A6) and two 3D antenna models (A7) all leave the box slide in place. Paper tables and figures T1, F1 to F5 in `results/figures/paper/` (on `gprmax-5090`).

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
- [x] README status line updated to experiments 04 to 12.
- [ ] **Next on the photo side**: separate setup from content below genus. Same specimen photographed by two museums (casts, exchanged material) if GBIF has enough, or a within-genus check of what the probe uses (background, scale bars, fossil crop).

### Key results so far

See the README "Results so far" and `docs/paper/outline.md`. The list that used to be here was
the June view (classification "trivially easy", "nobody has done ML + GPR + fossils") and is
superseded: the ResNet18 number is unaudited, and the "first to do it" framing was retired in
note 09.

---

## What to do next (in priority order)

The full submission punch list, with what blocks submission and what doesn't, is section 9 of
`docs/paper/outline.md`. The short version:

1. **Merge the open work into main.** PR #14 (photo integrity fixes), then PR #16 (this plan).
   The radar recall@0.1 FPPI work and its integrity check are on main (PR #15).
2. ~~Rerun `research-integrity-check` on the radar results.~~ Done 2026-12-06 on the final state
   (note 15); it found the missing recall metric, now T1b. Still open from it: say in the paper that
   the column-hit H1a verdict depends on the label convention (A6).
3. **Decide the paper's shape and venue** (outline section 1): one paper with both threads, or
   radar first and photos as their own short paper.
4. **Things only I can do**: register the GBIF photo set as a derived dataset (DOI), link the repo
   to Zenodo and cut a tagged release, ask Elsevier (or not) about the Garilli figure, write the AI
   use and funding statements.
5. **Draft**: methods first (both threads), then results from T1, F1 to F6 and T-photo, F-photo,
   then introduction and discussion last.
6. **Decide the ResNet18 baseline** (99.5%, train-val gap exactly 0.0, unaudited): rerun it with
   the A9-style leak check or leave it out of the paper. It's outside the hypothesis either way.

Optional research, not needed for the paper:

- Same specimen photographed by two museums (casts, exchanged material), if GBIF has enough.
- An own-photo anchor: my specimens under two setups (experiment 04 section 8).
- Real dense-bone GPR (raw traces over bone with a known contrast). The one thing that would
  test the controlled finding on real data.
- Thickness sweep for the 400 MHz polarity question. Rule and criterion frozen and the runner
  built on branch `thickness-sweep` (486718e), no simulation run yet.

### Older plans

The June plan (steps 0 to 5: generic synthetic targets, synthetic pretraining, Faster R-CNN,
Grad-CAM, a paper outline at `docs/paper_outline.md`) and the 2026-12-03 fidelity-gate list were
done, replaced by experiment 03's conditions, or dropped. They're in git history
(`git show d3fd73f:docs/planning/next_steps_todo.md`). The one item still open is the 400 MHz
thickness sweep, listed above.

---

## Where things are

- Index of every doc: `docs/README.md`. Notes 00 to 29: `docs/notes/README.md`.
- Pre-registrations: `docs/experiments/`. Paper plan and drafts: `docs/paper/`.
- Results: `results/experiment_04` to `results/experiment_12`, radar tables in `results/tables/`,
  figures in `results/figures/` (paper set in `results/figures/paper/`).

## Quick-start for next session

```bash
cd C:/Users/galvi/Documents/Repo/paleo-gpr-ml
git status && git log --oneline -5
.venv/Scripts/python -m pytest tests/ -q
cat docs/paper/outline.md   # section 9 is the punch list
```
