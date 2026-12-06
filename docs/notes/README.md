# Research journal

These are my notes in the order I did the work. Each one is a record of what I set out to do,
what I found, what broke, and what I decided. I read these to remember the path, not just the
result.

- `00_vision_and_goals.md` why this project exists and what done looks like. The north star.
- `01_gpr_eda_notes.md` first look at the GPR dataset, what is in it and what would bite me later.
- `02_baseline_experiment_notes.md` the classification baseline (SimpleCNN, ResNet18).
- `03_literature_synthesis.md` what the papers tell me, pulled together.
- `04_gradcam_notes.md` what the classifier actually looks at.
- `05_research_contribution.md` the early gap framing. Superseded by 09, kept for the record.
- `06_detection_experiment_notes.md` the YOLOv8 detection baseline.
- `07_environment_setup.md` the dedicated conda env, and the OpenMP fix.
- `08_forward_model_1d_validation.md` the 1D physics check. Where the bone vs cavity polarity
  inversion shows up.
- `09_research_hypothesis.md` the spine of the paper. H1 and why it is defensible.
- `10_synthetic_generator.md` the controlled gprMax generator (void, bone, anti_bone, null).
- `11_polarity_baseline.md` the non-ML physics baseline (polarity matched filter).
- `12_cuda_runbook.md` how to set up the RTX 5090 / Blackwell machine and run the synthetic data step.
- `13_specimen_photo_setup.md` the env and foundation models (SAM 2, DINOv2) for the specimen photo track.
- `14_gbif_pilot_pipeline.md` the GBIF fossil photo pilot: downloader, photo-type filter, box-prompted SAM 2,
  the AI-consensus audits, specimen groups, and the two failed mask gates.
- `15_gprmax_on_5090.md` gprMax 4 on the 5090 (OpenCL GPU), the first simulated B-scans, and a fidelity
  check that did not pass. Also where I found that Schettino's triplet is a low-eps bone signature.
- `16_museum_shortcut_results.md` experiment 04 results: museum identity is strongly decodable from
  frozen fossil photo embeddings, and class accuracy drops about 0.3 on an unseen museum.
- `17_amplitude_offset.md` why the Schettino FDTD peaks ran 1.19 to 1.31 times the 1D prediction
  (slab width against the Fresnel zone), and what that means for the mirror pairs.
- `18_edge_blanking_results.md` experiment 05 results: the museum style fills the outer band of the
  photo, but blanking it doesn't help on an unseen museum, and the museum stays readable from the middle.
- `19_museum_erasure_results.md` experiment 06 results: erasing the linear museum-within-class
  directions (LEACE) doesn't raise accuracy on an unseen museum, and costs some class signal that transfers.
- `20_genus_matched_results.md` experiment 07 results: the museum is just as readable inside one
  genus (M1 supported, G_genus 0.35 and 0.41); M2's gap is a ceiling effect of P1 across k
- `21_setup_attributes_results.md` experiment 08 results: no setup attribute passed the annotator
  gate (the zero-shot ensemble is the weak link), so S1 to S5 weren't decided
- `22_setup_attributes_rerun_results.md` experiment 08b: with Pixtral as the second annotator only
  views passes the gate; the two VLMs fail in different places and fill is a definition problem
- `23_background_swap_results.md` experiment 09: the mask gate failed (0.68 against 0.70) and
  showed that multi-specimen photos would bias the swap toward the background
- `24_background_swap_single_view_results.md` experiment 09b: on single-view photos the museum
  probe follows the background (share 0.61 DINOv2, 0.86 SigLIP 2), but the hand-check found the
  swaps visibly edited (0.77 vs 0.50 for controls), so it stays out of the paper
- `25_cutout_probe_results.md` experiment 10: cutouts keep 83 to 86% of the museum signal and the
  background alone keeps all of it; much of the cutout's signal is in the fossil's outline
- `26_outline_probe_results.md` experiment 10b: the outline's museum signal survives smoothing
  and sits in gross shape, largely elongation; GrabCut redraws SAM's outline too closely to
  settle whether SAM is the cause
- `27_elongation_probe_results.md` experiment 10c: box-free BiRefNet measures the same
  elongation as SAM; E2 inconclusive because 54 YPM rock close-ups have no fossil to outline;
  without them the signal is kept in full (post hoc)
- `28_species_matched_probe_results.md` experiment 11: inside one species the museum is named
  as well as inside the genus (K 0.96 and 1.00), so it isn't the species mix; 13 of 14 cells are
  FMNH against YPM
- `29_locality_matched_probe_results.md` experiment 12: same species from one state; the guard
  failed (7 cells against 8, county infeasible), so not decided, but K is 1.00 and 1.01

The 2026-12-03 literature sweep on picking, polarity, gprMax fidelity, sim-to-real and bone
permittivity (report, five topic notes, tagged reference list) lives in
`../research/gpr_readout_and_transfer/`.

The experiment specs these notes refer to live in `../experiments/`. The active to-do list is
`../planning/next_steps_todo.md`. The runnable notebook for the synthetic step is
`notebooks/05_synthetic_data_generation.ipynb`.
