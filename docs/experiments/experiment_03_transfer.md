# Experiment 03, Transfer Spec (pre-registered)

**Date**: 2026-06-10
**Status**: Pre-registration. Written BEFORE any modeling so I can't move goalposts.
**Amended**: 2026-12-03 (A1, bone target becomes a permittivity sweep). See section 11. Still
before any detector training run.
**Tests**: H1a-d from `docs/notes/09_research_hypothesis.md`.
**Rule I hold myself to**: thresholds and analysis below are fixed now. Any change made
after seeing results must be logged here with a date and reason, and reported in the paper.

---

## 0. Purpose

Quantify and causally explain whether a GPR anomaly detector trained on void/utility data
transfers to high-permittivity fossil-like targets, and whether physics-grounded synthetic
data + polarity-aware adaptation closes the gap. This is the empirical core of the paper.

Honest scope statement (goes in the paper too): I am characterizing a **domain shift**, not
delivering a deployable fossil finder. Every quantitative claim is about *relative* transfer
behaviour under controlled conditions, anchored by a small real-fossil reality check.

---

## 1. Hypotheses and pre-registered decision rules

Primary metric: **mAP@0.5** (detection). Secondary: **recall @ fixed FPR = 0.1 per image**,
and a **polarity-confusion score** (defined in §4). "CI" = 95% bootstrap CI over the test set
(10,000 resamples), aggregated across >=5 training seeds.

| ID | Claim | Supported if | Refuted if |
|----|-------|--------------|------------|
| **H1a** | The transfer gap exists | mAP(bone->bone ceiling) - mAP(void->bone) >= **0.10** AND its CI excludes 0 | drop < 0.05 or CI includes 0 |
| **H1b** | Polarity is the *cause* | void-trained mAP(anti-bone, void-polarity) - mAP(bone, equal \|contrast\|) >= **0.10**, CI excludes 0 | difference ~0 (gap is not polarity) |
| **H1c** | The gap is closable | best adaptation recovers >= **50%** of the H1a gap, CI of recovery excludes 0 | no condition recovers meaningfully |
| **H1d** | It survives real data | adapted detector scores higher than void-trained baseline on the digitized real-fossil set (per-image, one-sided sign test p<0.1 given small N, reported descriptively too) | adapted <= baseline on real data |

Every outcome, including refutation, is a reportable result. A clean "no" on H1b or H1d
is a genuine scientific finding, not a failure. I will report it as such.

> **Amendment A1 (2026-12-03, revised the same day, see section 11), supersedes the H1a, H1b
> and H1d rows above.** Short version: Schettino's whale bones are *low*-eps (porous, air and
> gypsum filled) and read with void-like polarity, while iron-mineralized bone is high-eps. So
> "fossil bone" isn't one polarity. The bone target becomes a sweep of the signed reflection
> coefficient r **relative to each host's own eps** (r > 0 below host, void-like; r < 0 above
> host, inverted), with target eps_t = eps_h ((1 - r) / (1 + r))^2. The prediction H1 makes is that
> transfer drops **sharply where r changes sign**, not gradually as \|r\| shrinks. Metrics, the
> 0.10 / 0.05 thresholds, seeds and CIs are unchanged.
>
> Sweep: r = +0.30, +0.20, +0.10, +0.05, 0, -0.05, -0.10, -0.20, -0.30 in each host, plus void.
> Named points:
>
> | point | r | eps in dry sand (4) | eps in limestone (8.4) | meaning |
> |---|---|---|---|---|
> | void | (absolute, eps 1) | 1.00 (r +0.333) | 1.00 (r +0.487) | air cavity, the training source domain |
> | porous bone | +0.20 | 1.78 | 3.73 | below host: air/gypsum-filled bone, Schettino's Ica whale side (their bone, eps ~2.2 to 2.5, sits at r +0.12 in sand and +0.29 in limestone) |
> | null | 0 | 4.00 | 8.40 | at host: no contrast, negative control |
> | mineralized bone | -0.20 | 9.00 | 18.90 | above host: in sand that's fluorapatite (9, the old `bone` class), in limestone it's hematite-level (~19). Dinosaur Ridge style |
>
> | ID | Claim (amended) | Supported if | Refuted if |
> |----|-------|--------------|------------|
> | **H1a** | The gap exists for bone denser than the host | at the mineralized-bone point (r = -0.20), mAP(ceiling, trained and tested there) - mAP(void-trained) >= **0.10**, CI excludes 0 | drop < 0.05 or CI includes 0 |
> | **H1b** | Polarity is the cause, and the drop is sharp at the sign change | (primary) over the mirror pairs r = ±0.10, ±0.20, ±0.30 (3 per host, 6 total), the void-trained pooled difference D = mean[mAP(+\|r\|) - mAP(-\|r\|)] >= **0.10**, CI excludes 0. (shape, reported with a pre-set reading) fitting mAP = a + b+ \|r\| [r>0] + b- \|r\| [r<0] per host, "sharp" means b+ CI excludes 0 and b- CI includes 0 or b- <= 0.25 b+ | D's CI includes 0, i.e. the curve is symmetric in r (contrast, not sign). "Gradual" shape = b+ and b- CIs overlap. |
> | **H1c** | The gap is closable | unchanged, measured on the H1a gap at r = -0.20 | unchanged |
> | **H1d** | Real bone sorts by polarity | each digitized crop gets a side label (r > 0 or r < 0) from the Cbase filter plus the source paper's own reading, logged in `papers/sources.md` **before** any detector sees it. Porous / r > 0 crops (Schettino P4A): void-like, so polarity-aware adaptation gives no gain (one-sided sign test for adapted > baseline not significant at p < 0.1). r < 0 crops: adapted > baseline, one-sided sign test p < 0.1. | adapted > baseline on r > 0 crops (sign test p < 0.1), or adapted <= baseline on r < 0 crops. If no r < 0 real crops exist, that half is reported as untestable, not as support. |

---

## 2. Conditions (the training x test matrix)

Target domains (all generated by the *same* controlled scene generator, §3):
- **void**, air-filled, eps = 1 (matches my real cavities' physics; low-eps, positive top polarity)
- **bone**, fossil-like, eps in [7, 12] (high-eps, negative top polarity)
- **anti-bone**, low-eps target whose \|reflection coefficient\| is matched to bone but with
  *positive* (void-like) polarity. This is the causal control. (Per-host eps; see §3.)
- **null**, target eps = host eps (no contrast). Negative control: should be ~undetectable.

Conditions:
| # | Train data | Test data | Purpose |
|---|-----------|-----------|---------|
| C0a | synthetic void | synthetic void | source-domain ceiling |
| C0b | synthetic bone | synthetic bone | target-domain ceiling |
| C1 | real infra (void/utility) + synthetic void | synthetic bone | **naive transfer (H1a)** |
| C2 | synthetic void | bone vs anti-bone (held-out) | **polarity control (H1b)** |
| C3a | synthetic bone (physics-grounded) | synthetic bone | adaptation: direct synthetic training (H1c) |
| C3b | synthetic void + **polarity augmentation** (random amplitude sign-flip) | synthetic bone | adaptation: cheap mitigation (H1c) |
| C3c | synthetic void -> bone via **adversarial domain adaptation** (DANN-style) | synthetic bone | adaptation: accepted-method comparison (H1c, stretch) |
| C4 | best of C3 | **real digitized fossil B-scans** | **reality anchor (H1d)** |
| Cbase | physics baseline (polarity-triplet matched filter, non-ML) | all synthetic + real | "why ML over interpretation?" |
| Cnull | synthetic void | null target | sanity: confirms detector needs real contrast |

> **Amendment A1 (2026-12-03, revised the same day).** The conditions keep their names, but
> "bone" and "anti-bone" now mean points on the sweep (section 1 table):
> - C0b and C3a use the **mineralized-bone point (r = -0.20)** as the target domain.
> - C1 tests the void-trained detector on **every sweep value**, which gives the full
>   mAP vs signed-r curve.
> - C2 is the set of **mirror pairs** r = ±0.10, ±0.20, ±0.30 (equal \|r\|, opposite sign). The
>   old anti_bone in dry sand was exactly the r = +0.20 point, so it's still in there. The ±0.05
>   pair is reported but not part of the H1b primary rule. Void isn't paired, it's the training
>   domain.
> - C3b/C3c adapt towards the r < 0 side and are scored at r = -0.20 plus the whole r < 0 side.
> - Cnull is the r = 0 point.
> - C4 is scored separately for r > 0 and r < 0 real crops (section 1, H1d).

---

## 3. Data

### 3.1 Real infrastructure (already in repo)
Public benchmark (utilities/voids/intact, 400 & 200 MHz; cite the *Data in Brief* source,
PMC11847285). Used as the realistic source domain in C1. Splits by original scene id
(`src/data/build_splits.py`), no augmentation leakage.

### 3.2 Controlled synthetic sets (gprMax, on the CUDA box)
The controlled-comparison principle: **hold scene geometry, target geometry, depth distribution,
host medium, and clutter realization constant across target domains; vary ONLY the target
dielectric.** That is what lets me read the result causally.

- Generator: `src/data/generate_gprmax_models.py` (to build), parameters grounded in the forward
  model (`docs/notes/08_*`) and `docs/planning/synthetic_data_plan.md`.
- Dielectrics: host = dry sand (4), wet sand (15-25), clay (5-8), limestone (6). Bone in [7,12].
  Void = 1. Null = host.
- **Anti-bone construction (the control), computed per host eps_h:** choose target eps_a < eps_h
  such that \|r_top\| matches bone's. For eps_h = 4 and bone eps_b = 9: r_bone_top = -0.2, so
  solve (sqrt(4) - sqrt(eps_a))/(sqrt(4) + sqrt(eps_a)) = +0.2 -> eps_a ~ 1.78. Same magnitude,
  opposite sign. Recompute per host so the control is always magnitude-matched.
- Frequencies: 400 MHz and 800 MHz (main); 2 GHz as a cross-frequency robustness check
  (Garilli regime).
- Size: per the plan, ~75 scenes/target-type x 4 types + backgrounds, with paired scene ids
  across target types so C2 is a true within-scene comparison. Final counts logged at generation.
- **Fidelity validation (required before use):** reproduce Schettino's bone polarity triplet and a
  Garilli-style hyperbola in the synthetic output; report the match. Do not use sims that
  fail this check.

> **Amendment A1 (2026-12-03, revised the same day), supersedes the dielectric, size and
> fidelity bullets above.**
>
> - **Hosts:** dry sand (eps 4) and limestone (eps **8.4**) for the main sweep. Wet sand and clay
>   move to a later extension. Wet sand (15-25) would push the r = -0.30 point to eps 50 to 90,
>   which a 2 mm grid can't resolve.
> - **Where 8.4 comes from:** Garilli et al. (2023) give no permittivity. Their hyperbola-fit
>   velocities (p. 9) are 9.77 cm/ns (area A1), 10.37 cm/ns (A4, two signals), 10.50 and
>   11.20 cm/ns (Zone 2, near the outcropping bone), which they say match published
>   Paleozoic-Mesozoic limestones. eps = (29.98 / v)^2 gives 9.4, 8.4, 8.2 and 7.2. I use 8.4, the
>   most-reported velocity. Caveat: my own hyperbola picker reads velocities 10 to 17% high (note
>   15). If their fits carry a bias like that, true eps would be higher still. I can't tell whether
>   their method has it, so 7.2 to 9.4 is the supported range, and a host sweep over it is an
>   extension, not part of the main run. The old config value (6, 12.2 cm/ns) was faster than every
>   velocity in the paper.
> - **Sweep values per host (10):** void, then r = +0.30 to -0.30 as in section 1, all relative to
>   the host:
>
>   | host | target eps, r = +0.30, +0.20, +0.10, +0.05, 0, -0.05, -0.10, -0.20, -0.30 (plus void = 1) |
>   |---|---|
>   | dry sand (4) | 1.16, 1.78, 2.68, 3.27, 4.00, 4.89, 5.98, 9.00, 13.80 |
>   | limestone (8.4) | 2.44, 3.73, 5.62, 6.88, 8.40, 10.26, 12.55, 18.90, 28.97 |
>
>   I defined the points by r, not by absolute eps, because absolute anchors break across hosts.
>   With limestone at 8.4 the old fluorapatite bone (eps 9) sits at r = -0.017, almost no
>   reflection, so its sign would be ambiguous. Mineralized bone in limestone has to be well above
>   9.4, and r = -0.20 puts it at 18.9, about the hematite value Schettino et al. quote (~19,
>   uncited in their text; one measurement gives 12-15 at 3 GHz, see note 15).
>   Goethite (13-14 in Schettino) would sit near r = -0.12 in limestone.
>   The cost: "mineralized bone" is eps 9 in sand and 18.9 in limestone, two physically
>   different targets with the same r. H1a and H1b are reported per host as well as pooled.
> - **Size:** 40 paired geometry cells per host, every cell simulated at all 10 values, so
>   2 x 10 x 40 = **800 B-scans**, with 80 void scenes for training (the old plan had ~75 per type).
>   At the measured 16.1 s per B-scan (note 15, CPU, pilot geometry) that's about **3.6 h**. It fits
>   inside the note 15 envelope (about 80 min for row A plus about 10 h for row B). Cell split
>   (settled 2026-12-03 after D1, `configs/synthetic_a1_full.yaml`): 32 cells at 800 MHz (depth to
>   centre 0.10/0.13/0.16/0.20 m x radius 0.04/0.05 m x apex x 0.19/0.23/0.27/0.31 m) and 8 cells
>   at 400 MHz as the tuning-regime condition (depth 0.10/0.20 x radius 0.04/0.05 x x 0.23/0.27).
> - **Splits:** by geometry cell. All 10 sweep values of a cell go to the same split, so a test
>   geometry is never seen in training at any eps. Without this a void-trained detector could be
>   scored on bone in a geometry it already learned as a void.
> - **Fidelity criterion:** the Schettino comparison tests **porous bone in Schettino's own setting**
>   (eps 2.5 slab in eps 4.5 sediment, r = +0.15), not the old bone class: with and without a
>   1 cm Mn-oxide layer it has to give Schettino's + - + sign sequence, and the same slab at eps 9
>   and 15 has to give the mirror - + -. On the sweep itself, every point with \|r\| >= 0.10 must
>   correlate with void with the sign of r, and each mirror pair's amplitude ratio must be in
>   [0.8, 1.25]. The ±0.05 points are reported, not gated. The pilot check ran porous bone at eps
>   2.2 and got + - +. It gets re-run at 2.5 when the gate is re-run. The pilot's limestone cells
>   used eps 6, so they're stale for limestone and get regenerated at 8.4.
> - **Still open, not decided by A1:** what to do with 400 MHz on 10 cm targets (tuning), and the
>   hyperbola velocity readout (note 15).

### 3.3 Real-fossil anchor (digitized, H1d)
Small test-only set digitized from B-scan figures in Garilli (theropod), Schettino (whale),
Bargiano (fossil-FDTD). Provenance, crops, and permission status logged in `papers/sources.md`.
Treated as a semi-quantitative reality check, never as a training set or a benchmark. Limits
(JPEG figures, no raw traces, tiny N) stated explicitly.

---

## 4. Metrics (exact definitions)

- **mAP@0.5**, standard detection AP at IoU 0.5. Primary.
- **Recall @ FPR 0.1/image**, recall at the score threshold giving 0.1 false positives per
  image. This is the operationally meaningful number for prospecting (you screen, then dig).
- **Polarity-confusion score**, for the matched bone vs anti-bone pair (C2): the difference in
  detection rate / mean confidence between equal-\|contrast\| targets that differ only in sign.
  Directly measures polarity sensitivity.
- **Fidelity metrics (synthetic vs published physics)**, qualitative + amplitude-profile
  comparison of the synthetic triplet/hyperbola against the papers.
- All detection metrics reported with bootstrap CIs and across >=5 seeds (mean +/- CI).

---

## 5. Models

To show the *finding* is not an artifact of one architecture (a standard reviewer worry), run
the core conditions on **two detector families**:
1. **YOLOv8** (already validated in repo, `notebooks/04_object_detection.ipynb`), one-stage.
2. **Faster R-CNN or RT-DETR**, a second family (two-stage / transformer) for robustness.

If both show the gap (H1a) and the polarity cause (H1b), the conclusion is architecture-agnostic.
Adaptation methods (C3) implemented on the primary architecture; report the second as a
robustness check.

---

## 6. Statistical analysis plan

- >= 5 random seeds per training condition; report mean and 95% bootstrap CI of the metric.
- Differences between conditions tested via bootstrap CI of the difference (excludes 0 = supported).
- H1d uses a one-sided sign test across the small real set, plus per-image descriptive results
  (I will not over-test a tiny sample).
- No metric or threshold is changed after seeing results without a logged, dated amendment.
- Effect sizes reported alongside significance; I avoid "SOTA" language given small effective N.

---

## 7. Threats to validity -> where handled (the defense map)

| Reviewer objection | Where the design answers it |
|---|---|
| "Synthetic-only, says nothing about reality" | C4 real anchor (H1d) + scope statement framing claims as domain-shift, not field performance |
| "Polarity inversion is just textbook physics" | I say so; novelty is the *measured ML consequence* + the C2 causal control |
| "Gap is just 'synthetic looks different', not polarity" | C2 isolates sign at matched \|contrast\|; null control (Cnull) and anti-bone rule out magnitude/appearance |
| "Why ML over physics-based interpretation?" | Cbase physics baseline; ML must match/beat it while automating |
| "It's a YOLO quirk" | Two architecture families (§5) |
| "Synthetic data isn't realistic" | §3.2 fidelity validation against published forward models before use |
| "Cherry-picked results / moving goalposts" | This pre-registration + logged amendments |
| "Data leakage inflates numbers" | Split by original scene id; paired scene ids for C2 |
| "Infra detection isn't novel" | I agree and cite the public dataset; novelty is the transfer characterization |
| "Underpowered" | >=5 seeds, bootstrap CIs, effect sizes, honest small-N statement for H1d |

---

## 8. Reproducibility

- Env: `paleo-gpr-ml` conda env (`docs/notes/07_environment_setup.md`, `environment.lock.yml`).
- Configs: one YAML per condition under `configs/` (extend `gpr_synthetic.yaml`).
- Seeds fixed and recorded; gprMax input files + manifests versioned; results to `results/`.
- Compute: FDTD generation + detector training on the CUDA box (the Mac env is for dev/analysis).
- Every run logged per my standing rule (process, decisions, blockers).

---

## 9. Deliverables (the paper's figures/tables, planned now)

- **T1** condition x metric table (mAP, recall@FPR) with CIs, the headline evidence.
- **F1** the void/bone/anti-bone/null synthetic examples + the polarity inversion (extends note 08).
- **F2** transfer gap bar chart with CIs (H1a) across both architectures.
- **F3** polarity-control result (H1b): bone vs anti-bone, the causal figure.
- **F4** adaptation recovery (H1c): gap closed, vs DA baseline and physics baseline.
- **F5** real-anchor qualitative panel (H1d): detector on digitized fossil B-scans.
- **F6** synthetic-vs-published fidelity (triplet/hyperbola).

If T1 + F2 + F3 land, the paper's core claim is made. F4-F6 make it complete and defensible.

---

## 10. Milestones (gates, not dates)

1. [ ] This spec reviewed/frozen. Never formally frozen; every change after the first runs is
   dated in the amendment log (section 11), which is what a reader should check instead.
2. [x] gprMax running on CUDA box; fidelity check passes (§3.2). Passed on the full A1 set after
   the D4 windowing fix (2026-12-04, note 15).
   - 2026-12-03: first half done. gprMax 4.0.2 runs on the 5090 (OpenCL GPU backend, matches the
     CPU solver to ~6e-6). The fidelity check ran and **did not pass as written**: 800 MHz cells
     pass polarity and control magnitude, 400 MHz cells fail (target below tuning thickness), my
     hyperbola velocity readout is biased, and Schettino's + - + triplet turns out to be a low-eps
     bone signature, the opposite of the `bone` class. Details: `docs/notes/15_gprmax_on_5090.md`.
   - 2026-12-03, later the same day: amendment A1 (section 11) turns bone into an eps sweep. The
     gate has to be re-run against the amended criterion (porous point) before milestone 3.
3. [x] Controlled synthetic sets generated (void/bone/anti-bone/null), manifests logged. Done as
   the A1 permittivity sweep: 80 cells x 10 targets, `data/processed/synthetic/a1_full/manifest.csv`.
   - 2026-12-03: 32-model pilot simulated, merged, converted, with manifest and per-B-scan
     timing log. Full set held at the milestone 2 gate on purpose. Sized plan in note 15
     section 5 (about 80 min at pilot geometry, about 10 h for deeper scenes).
4. [x] Real-fossil digitized anchor collected + provenance logged (A8: 5 usable crops, log in
   `papers/sources.md`, calibration in `src/data/a8_crops.json`).
5. [x] Physics baseline implemented (Cbase, `src/models/run_cbase_sweep.py`).
6. [x] C0-C2 run on 2 architectures -> H1a, H1b decided (2026-12-06). On the A9 leak-free folds
   YOLOv8n gives H1a supported and mirror D box-confounded; RT-DETR-l (A10) gives the same
   verdicts, so by the registered rule the finding is architecture-agnostic.
7. [x] C3 adaptation run -> H1c decided. On A9 folds it is hit-only: flip augmentation recovers the
   column-hit gap but not the IoU 0.5 gap (it was "not supported" before the leak fix). The DA
   baseline was dropped (D5).
8. [x] C4 real anchor -> H1d decided (A8): detection not supported on published radargrams,
   dense-bone box placement untestable.
9. [ ] Tables/figures assembled; write-up. Tables and figures done (T1, F1 to F5 in
   `results/figures/paper/`, 2026-12-06); write-up pending.

Gate after step 6: if H1a or H1b is refuted, I pivot the paper's story honestly (the data
decides the narrative), not abandon it. The controls guarantee I learn something either way.

---

## 11. Amendment log

Every change after the 2026-06-10 freeze goes here, with date and reason, and gets reported in the
paper. Amended text is added next to the original in the section it changes. The original stays
in place.

### A1, 2026-12-03: the bone target becomes a permittivity sweep

**When:** before any detector training run. The only runs so far are the 32-model gprMax pilot and
its fidelity check (note 15). No detector has seen synthetic data.

**Why:** when I set up the fidelity check I reread Schettino et al. (2024) to match their + - +
triplet exactly. The triplet turns out to come from low-eps bone: the Ica whale bones read as
high-velocity (low eps) because their pores hold air and gypsum, and the triplet is that bone
plus a thin Mn-oxide layer under it. The same paper says iron-mineralized bone goes the other way
(high eps). My June spec treated fossil bone as a single high-eps class (7-12) and pinned the
triplet on it. That was a misreading. I simulated both cases and got + - + for porous bone and
- + - for eps 9 bone, so the physics backs this up (note 15, `gprmax_fidelity_schettino_triplet.png`).

**What changed:**
- Section 1: H1a, H1b and H1d restated for a sweep of signed r relative to each host (r = ±0.30,
  ±0.20, ±0.10, ±0.05, 0, plus void), with named points porous bone (r = +0.20), null (0) and
  mineralized bone (r = -0.20). H1b's prediction is now a sharp drop where r changes sign, tested
  on mirror pairs plus a shape fit. H1d now predicts porous real bone reads void-like.
- Section 2: conditions mapped onto sweep points. anti_bone is one of the mirror pairs.
- Section 3.2: hosts cut to dry sand (4) and limestone (8.4) for the main sweep, 10 values per
  host, 40 paired cells per host (800 B-scans, about 3.6 h CPU), splits by geometry cell across all
  sweep values, and the Schettino fidelity test moved to porous bone in Schettino's own setting.
- `configs/synthetic_controlled.yaml`: limestone 6 -> 8.4.

**What did not change:** the metrics (section 4), the 0.10 / 0.05 thresholds, >= 5 seeds,
bootstrap CIs, the H1c rule, the models (section 5) and the statistical plan (section 6).

**Options I looked at:** (a) keep `bone` as the high-eps class and add a separate `porous_bone`
class, (b) sweep eps across the host. I picked (b) with named anchors. It turns the anti_bone
control into a whole set of matched pairs, and the sharpness of the drop at r = 0 is a stronger
test of "polarity is the cause" than one pair.

**Still open after A1:** 400 MHz on 10 cm targets, and the hyperbola velocity readout (note 15).
The cell layout inside the 40 per host waits on the 400 MHz decision. (Both settled 2026-12-03 as
deviations D1 and D2 below.)

**Revision the same day, before any data under A1.** My first A1 draft (commit 67690c5) used
fixed absolute anchors (porous 2.5, fluorapatite 9, iron 15) and kept limestone at eps 6. Checking
the limestone value against the Garilli et al. (2023) PDF showed the paper gives no permittivity,
and its velocities (9.77 to 11.20 cm/ns) mean eps 7.2 to 9.4, so 6 was too low. At 8.4, fluorapatite
bone (9) sits at r = -0.017 in limestone, which is basically a null with an ambiguous sign. Absolute
anchors don't carry across hosts, so the sweep is now defined by r relative to each host, and
limestone is 8.4. Derivation and caveat in section 3.2. Nothing was simulated or trained on the
first draft.

**Integrity check on A1:** run 2026-12-03 on both versions, recorded in note 15 (section
"Amendment A1").

### Deviations D1 to D3, 2026-12-03: the fidelity gate's open decisions

Made after the results they act on, so logged as deviations. Full reasoning and numbers in note 15
("The three open gate decisions, made").

- **D1, 400 MHz.** Polarity and sweep gates count 800 MHz only. 400 MHz on 8 to 10 cm targets is
  kept, simulated and reported as the tuning-regime condition (target thickness near a quarter
  wavelength, first-arrival sign not observable). It is never gated and never counted as a
  polarity test. H1's polarity claims are 800 MHz claims. Reason: the thin-bed arc rule failed
  its held-out confirmation (12/14 decided, 1 wrong). The thickness sweep (h / lambda_in from 1/20
  to 2) is the next experiment, with the arc rule and its criterion frozen as of today.
- **D2, kinematics.** The full-space control (check 3b, same thresholds as check 3) gates
  kinematics. Check 3 on half-space cells is reported as the air-ground moveout bias (+15 to 24%
  in v), not gated, since H1 uses no velocity. A half-space travel-time model is required before
  any velocity or depth from these readouts is used on real data.
- **D3, check 4.** The Schettino check gates on waveform correlation >= 0.90 between each FDTD
  trace and an exact 1D layer-stack prediction (all multiples, driven by the run's own flat
  reference). All six variants stay in. The hand-written spike strings are kept as reports. Reason:
  the "- + -" written for the Mn variants was wrong (host, bone, Mn is two eps increases), and the
  spike readout makes side lobes. 0.90 was set after seeing the values (lowest 0.961).

**What did not change:** sections 1, 2 and 4 to 6, every threshold of checks 1 to 3, and the
decision rules for H1a to H1d.

### A2, 2026-12-04: grouped 5-fold cross-validation over geometry cells

Logged before any detector is trained on the A1 set, and before any detection metric exists.

**Change to section 6.** The synthetic conditions are evaluated by grouped 5-fold
cross-validation over geometry cells instead of one fixed train / val / test split.

- Folds are stratified by host and frequency, seed 42 (`fold_cells` in
  `src/data/build_synthetic_splits.py`). The table is `results/tables/a1_full_folds.csv`: 16 cells
  per fold, 6 or 7 per host at 800 MHz and 1 or 2 at 400 MHz.
- Round f tests fold f, uses fold f + 1 for validation and early stopping, and trains on the other
  three. All 10 sweep values of a cell stay in the same fold, as before.
- Each training seed gives one detector per round. Its out-of-fold predictions are pooled, so
  every cell is scored exactly once per seed by a model that never saw that geometry.
- The 95% CI is the cell-cluster bootstrap over all 80 cells (64 at 800 MHz), 10,000 resamples,
  averaged over >= 5 seeds per draw, with paired draws for differences
  (`src/models/transfer_stats.py`). Read it as covering test-cell sampling and seed variation.
  It does not separate variation between the fold models of one seed.

**Why.** The bootstrap unit has to be the cell, because one cell's images are paired across r.
A fixed 70 / 15 / 15 split leaves 5 test cells per host at 800 MHz, 10 in all for the polarity
condition. An interval over 10 clusters is too wide to test a 0.10 effect honestly, and it
would rest on which 10 geometries happened to be drawn. CV uses every cell as a test cell.

**Cost.** Five times the training runs per condition and seed. At pilot image sizes that's
hours on the 5090, not days.

**What did not change:** the metrics, the 0.10 and 0.05 thresholds, >= 5 seeds, 10,000 resamples,
the H1a to H1d decision rules, the H1b "sharp" reading, and H1d's sign test on real data (the
real set is not part of the CV). The fixed split (`split_cells`) stays in the code for quick
debugging runs only and is never reported.

### A3, 2026-12-04: label boxes fixed, and an IoU 0.3 sensitivity check

Logged before any detector is trained on the A1 set, and before any detection metric exists.

**Bug fixed.** `bbox_yolo` ignored gprMax's Ricker delay (peak at sqrt(2)/f, 1.77 ns at 800 MHz)
and used the centre depth instead of the target's top. On the first 15 cells the box held a
median 11% of a void's scattered energy and ended before the echo began. The fixed box is still
geometry only: top echo time, limb time at one depth of offset, the target base at host velocity,
and the source delay. So every sweep value of a cell gets the identical box and labels never
carry eps. After the fix (800 MHz, dry sand, the 15 cells merged so far) the box holds a median
74% of void energy, 74% for r > 0 and 70% for r < 0. Audit: `src/data/audit_label_boxes.py`,
`results/tables/label_box_audit_a1_full.csv`.

**Residual, and what I do about it.** On the r < 0 side the target's slow interior and lens
focusing push the base echo later as |r| grows. At r = -0.30 the late edge of 90% of the energy
runs up to 0.8 ns past the box. That's physics, not a label bug. But an IoU 0.5 match could
penalise bone for a taller response instead of for its polarity. So:

- Primary metric unchanged: AP at IoU 0.5 with the geometric box.
- **Pre-registered sensitivity check:** every H1a and H1b result is also computed at IoU 0.3
  (`ap50(..., iou_thr=0.3)`). If a result is supported at 0.5 but not at 0.3, or the other way
  round, it's reported as box-sensitive and not counted as support. The audit is re-run on the
  full set and reported with the results.

**What did not change:** everything else in sections 1 to 6, A1 and A2.

### A4, 2026-12-04: a column-hit check, and null images as negatives in every evaluation set

Logged before any detector is trained on the A1 set. It's prompted by running the non-ML baseline
(Cbase) through the metric pipeline, not by any detector result.

**What Cbase showed.** It ran on the 17 dry sand 800 MHz cells merged so far: background removal,
a Ricker matched filter, a diffraction stack at the host velocity, and the frozen polarity readout.
It localised every target within about 2 traces of the apex and read polarity right on all of
them, r = ±0.05 included. Even so:

- At IoU 0.5 it scored AP 0.44 on void and r > 0 and **0.00 on every r < 0 value**. At IoU 0.3:
  1.00 on r > 0 and 0.00 to 0.44 on r < 0.
- The reason is physics, not polarity. For r < 0 the strongest event is the lens-focused base
  echo, 1.5 to 2 ns after the top echo, so a data-driven box sits lower and runs taller than the
  geometric label. A3's agreement rule doesn't catch this: both IoU thresholds lean the same way,
  and towards supporting H1.
- Within one r value's images, AP only sees the ranking. A detector that scaled all its bone
  scores down 1000-fold kept full AP on bone.

**Changes.**

1. **Column-hit check.** A detection hits if its box contains the target's apex column and
   overlaps the label box in time (`ap50(..., iou_thr=HIT)`). Box height and which echo it
   sits on don't matter. IoU 0.5 stays the primary metric. An IoU 0.5 result counts as support
   for H1a, H1b or H1c only if the column-hit result agrees. If IoU supports and the column hit
   doesn't, the verdict is "box-confounded" and is reported as such, not as support.
2. **Null negatives.** Every per-r evaluation set (the curve, the mirror pairs, H1a, H1c) also
   holds the same cells' r = 0 images, so a detector's confidence on a target has to beat its
   firing on empty ground. A detector whose every detection ranks below its null firings bottoms
   out at AP = 0.5 with one null per target image, not 0. That floor is the same on both sides of
   r = 0, so differences stay comparable.

**Cbase under A4.** Polarity-blind: column-hit AP 1.00 at every r. Void-gated (reports only r > 0
readings): 1.00 for r > 0, 0.00 for r < 0, a step at r = 0. That's the physics picture H1 predicts
for a polarity-tuned reader, and it's what a learned void detector gets compared against.

**What did not change:** the primary metric, the thresholds, seeds, resamples, CV (A2) and the
decision rules.

### D4, 2026-12-04: a windowing bug in the gate readout, fixed before any training

The full A1 set failed the gate on 4 of 64 gated cells, all one geometry (limestone, depth
0.13 m, radius 0.05 m, every x), all on the rm030 variant. The cause was the readout, not the
simulation. The record ends while a strong multiple is still arriving, the Hilbert envelope
wrapped it to t = 0, and the forward half-amplitude search picked sample 0, so the top-echo
window held empty trace (correlation 0.0, sign abstain).

`_first_window` in `src/data/check_gprmax_fidelity.py` now zero-pads before the Hilbert transform
and walks back from the chosen peak to its half-amplitude point. Thresholds and gate rules are
unchanged. Every row of the sweep table was diffed against the pre-fix run: the 4 bug rows changed
(correlation 0.0 to -0.976, sign abstain to -1, amplitude in line with the mirror pair), 16 rows
moved in the fourth decimal, and no sign or verdict changed elsewhere. The gate then passed. No
detector had been trained, so nothing downstream saw the old readout. Details in note 15.

### A5, 2026-12-04: a sign-free input arm (envelope), registered before it is run

**Why now.** The first H1 readout (note 15) gives box-confounded verdicts at IoU 0.5 and a small
residual asymmetry at column hit (mirror D 0.061, H1a 0.075, intervals clear of zero, under the
0.10 minimum effect). The box diagnostic (`src/models/box_placement.py`) shows the void-trained
detector boxes the lens-focused base echo on dense targets. Two explanations remain for the
residual: reflection sign, or the weaker top echo and stronger base echo (echo geometry). An
input with no sign separates them. Our literature report recommends exactly this arm, and found no
GPR deep-learning study that has run it (`docs/research/gpr_readout_and_transfer/report.md`,
"Sim-only detectors collapse on real data, and polarity is an untested axis").

**What.** Every image is rebuilt as the instantaneous amplitude |hilbert| down each trace, after
the same time gain, zero-padded (`to_envelope_image`, `--representation envelope`). Two
conditions, trained and scored only on envelope images: `void_env` and `rm020_env`. Same folds,
seeds, epochs, augmentation, metrics, bootstrap and A4 verdict rule as the main arms. No flip arm
(a flip does nothing to an envelope).

**Pre-registered readings (column hit, 800 MHz, the arm's own D and H1a):**

- Residual is sign: envelope D and H1a both have point < 0.03 and a CI that includes 0.
- Residual is echo geometry: envelope D or H1a stays >= 0.03 with a CI clear of 0.
- Anything else: reported as inconclusive.

At IoU 0.5 I expect the envelope arm to stay box-confounded, because the base echo is the
strongest echo in the envelope too. If it isn't, that's reported as a miss of this prediction.

**What did not change:** the main H1 verdicts. They stay as pre-registered; A5 is an added
diagnostic, reported alongside them, never in their place.

### A6, 2026-12-04: label boxes that know the target's velocity, registered before it is run

**Why.** The main H1 verdicts are box-confounded (note 15). The box diagnostic shows the void-trained
detector boxes the lens-focused base echo of dense targets, and the A3 label box stops above that
echo, because A3 places the target base at the host velocity on purpose (geometry only, the same
box for every r in a cell). A reviewer can fairly ask whether the IoU cliff is a property of the
detector or of that label convention. A6 answers it.

**The base-echo model, checked first.** Base echo time = top echo time (host velocity, Ricker
delay sqrt(2)/f) + 2 x 2R x sqrt(eps_target) / c. On every 800 MHz cell
(`scripts/check_base_echo_model.py`) the strongest echo after the top lands within a median
0.03 to 0.10 ns of the prediction for r < 0 (90th percentile under 0.15 ns; the period is
1.25 ns). Base over top amplitude is 1.7 to 2.2 at |r| = 0.2 to 0.3: the lens, measured.

**What.**

1. Physics label boxes: same columns and top edge as A3; bottom edge 1.5 periods after the later
   of the limb (host velocity, as in A3) and the base echo above. Boxes now differ across r within
   a cell, by design. Voids get shorter boxes than under A3 (their inside is fast).
2. Re-score (exploratory): the existing 75 detectors' predictions scored against A6 boxes.
3. Retrain: `void` and `rm020` on A6 labels (images unchanged), 5 folds x 5 seeds each, same
   everything else. H1a and the mirror D at IoU 0.5, IoU 0.3 and column hit, A4 verdict rule.

**Pre-registered readings (retrained arm, IoU 0.5, 800 MHz):**

- The IoU cliff was the label convention: mirror D < 0.10, or its CI includes 0.
- The detector really mislocalizes dense targets: D >= 0.10 with a CI clear of 0.

The label audit is rerun for A6 boxes; in-box energy for r < 0 in limestone (0.72 under A3)
should rise. If it doesn't, the A6 boxes are wrong and the arm is reported as failed, not read.

**What did not change:** the main H1 verdicts stay as registered (A3 boxes). A6 is reported
alongside them.

**Result (2026-12-04, note 15).** Label audit gate passed (limestone r < 0 in-box energy 0.72 to
0.84). Retrained arm, IoU 0.5: mirror D 0.67 [0.63, 0.70], clear of 0 and over 0.10, so the
registered reading is "the detector really mislocalizes dense targets". Reported alongside: IoU 0.3 D
0.09 [0.05, 0.12], column hit D 0.017 [0.002, 0.031].

### A7, 2026-12-04: does the lens survive a real antenna? Registered before any antenna run

**Why.** Every A1 image comes from a 2D model with an ideal line source. The paper's central
physical claim (a dense target's strongest echo is its lens-focused base, and that is what moves
the void-trained detector's box) could be an artifact of that idealized source. gprMax ships 3D
models of two commercial antennas, a GSSI 1.5 GHz-like and a MALA 1.2 GHz-like, built from the
real hardware (case, shielding, absorber, bowties, feed resistances) and checked against measured
data by their authors. This check puts the same cylinder under them.

**Setup** (`src/data/antenna_check.py`, gprMax 4.0.2, OpenCL on the RTX 5090, 1 mm cells).

- Geometry: the A1 cells with the target top 13 cm deep and R = 5 cm, in limestone (eps 8.4) and
  dry sand (eps 4). The cylinder runs along y through the whole domain, as in 2D. The bowties
  are y-polarized, so the field along the cylinder axis is measured, as Ez was in 2D.
- Targets: null, void, rp020, rm020, rm030 (A1 permittivities).
- Sources: `gssi1500`, `mala1200`, and `dipole1500`, a 3D Hertzian dipole (y, Ricker 1.5 GHz,
  Tx/Rx 59 mm apart as in the GSSI model). The dipole is the control: it separates "3D" from
  "real antenna".
- Time window 12 ns, the A1 window. Scattered trace = target run minus null run, same position.

**Part 1, A-scans with the antenna centred over the apex. Fixed analysis rules.**

- Antenna time zero t_ant, per source and host, comes only from the void: the first scattered
  envelope peak of at least half the trace maximum (padded Hilbert, walk back as in D4), minus the
  geometric top time 2 sqrt(d^2 + (sep/2)^2) sqrt(eps_host) / c.
- Period T = 1 / f_peak, where f_peak is the peak of the void's scattered spectrum.
- Predicted times for r < 0: t_top = geometric top time + t_ant; t_base = t_top + 4R sqrt(eps_t) / c.
- Base over top: max envelope within T/2 of t_base over max envelope within T/2 of t_top.
- Base timing error: envelope maximum in [t_top + lens/2, t_top + 3 lens/2] minus t_base, in T.
- Top polarity: sign of the zero-lag correlation of the T-wide top window with the void's.

**Predictions (part 1).**

- P1, the lens survives: base over top > 1 for rm020 and rm030 in both hosts with both antennas.
  Read as "survives" if at least 7 of these 8 cases hold, "fails" if 4 or fewer, partial otherwise.
  The dipole is reported alongside; P1 is about the antennas.
- P2, the base-echo model holds: timing error within 0.25 T in at least 7 of 8.
- P3, polarity: rm020 and rm030 tops anticorrelate with the void top, rp020 correlates (12 cases
  over both antennas, both hosts; reported as a count).

**Part 2, B-scans through the detectors** (run after part 1, whatever it shows).

- Limestone only; `gssi1500` and `mala1200`; null, void, rm020, rm030; 32 traces at 12 mm,
  centred on the apex (span 0.37 m, as A1's 0.38 m). Moving-window domain per trace.
- Image: raw B-scan (direct coupling included, as in A1), sign set so that the null's
  largest-magnitude sample matches the sign of the A1 null's for the same cell at 800 MHz, then
  the A1 pipeline (t^2 gain, 99th-percentile clip, 416 px).
- The 25 main void-trained detectors (A3 labels, 5 folds x 5 seeds) each score each image.
  Per detector and image: the highest-confidence box that contains the apex column.
- P4, the box slides: for rm020 and rm030 the box's vertical centre is later than for the void,
  on the same antenna. Read per antenna as the median over the 25 detectors; reported with the
  25-detector spread. Supported if it holds for 4 of 4 (2 targets x 2 antennas).
- P5, detection: median column-hit score on every target image above the median on the null.

These detectors were trained at 800 MHz and 400 MHz; the antennas ring at 1 to 1.5 GHz with their
own coupling. A failure of P5 would be a frequency and antenna domain gap, reported as such, and
it would not count against P1 to P4. Part 2 is small (8 images, 25 detectors), so it's read
descriptively; no test.

**What did not change:** every registered verdict. A7 is a robustness check reported next to
them. The H1d rewrite that `docs/planning/h1d_real_anchor_plan.md` called A7 becomes A8.

**Result, part 1 (2026-12-04, note 15).** P1 8/8 (base over top 1.36 to 1.77 with the antennas,
1.13 to 1.48 with the 3D dipole), P2 8/8 (worst -0.14 T), P3 12/12. Reading: the lens survives.

**Result, part 2 (2026-12-04, note 15).** P5 6/6 (every target image above its null). P4 3/4, not
supported under the 4-of-4 rule: the GSSI-like antenna slides (24/25 and 23/25 detectors box the base
echo), the MALA-like antenna splits (14/25 and 8/25 on the base; the rest draw one tall box from top
to base). No detector boxes the top echo alone with either antenna.

**Part 2 on A9 detectors (2026-12-06).** Rescored with the 25 A9 void detectors, as the A9 rule
requires (`results/tables/a7_bscan_detect_a9.csv`). P5 6/6. P4 2/4, still not supported: the
GSSI-like antenna slides (21/25 and 23/25 detectors put the box centre later than the void's), and
with the MALA-like antenna 21 of 25 detectors draw one tall box from above the top echo to the
base on both dense targets, so the median centre lands earlier than the void's. Still no box on
the top echo alone (every box ends past the top/base midpoint).

### A8, 2026-12-05: H1d rewritten to test what the controlled study predicts. Registered before any crop is seen

**Why.** H1d as first registered asks whether a polarity-adapted detector beats the void-trained
one on real bone. The controlled study (note 15: main readout, A5, A6, A7) says polarity isn't the
lever: the void-trained detector finds dense targets and fails on box placement, because the
lens-focused base echo outshines the top. A7 adds that with a real antenna the failure can show
up as a box that's too tall as well as one that's too low. H1d now tests those predictions on
published radargrams. The plan, sources and licences are in `docs/planning/h1d_real_anchor_plan.md`.
No crop has been cut or looked at as data when this is written; only captions and licences were read.

**Crops.** From Schettino et al. 2024 (CC BY 4.0, committed with attribution) and Garilli et al. 2023
(Elsevier: crops stay local and gitignored, only derived numbers are committed). Every crop is
logged in `papers/sources.md` before any detector or Cbase sees it, with: figure, frequency,
processing (raw, gained, filtered, migrated, Hilbert), time and distance axes from the tick labels,
the authors' interpreted bone position (column and top time), and its side label from the authors'
own reading: r > 0 (bone with lower permittivity than its host, void-like, e.g. porous bone), r < 0
(bone with higher permittivity, denser in the radar sense), or "unread" if they give none. Migrated and Hilbert
figures are excluded from the detector and used only for cross-checks. For every bone crop, one
host-only crop of the same size from the same radargram, on a part with no anomaly marked by the
authors. Polarity reference: the sign of the direct wave or surface reflection in the same figure;
a figure with neither is "polarity-unreferenced".

**Pipeline.** Each crop is resampled to the A1 image grid (time per pixel and traces per pixel of
an A1 image at the closest frequency, 400 or 800 MHz), mapped to signed amplitude through the
figure's own colour bar or grey scale, then the A1 image steps (99th-percentile clip, 416 px). No
extra time gain on figures that are already gained. Detectors: the 25 main void-trained models
(A3 labels). Score per crop: median over the 25 of the highest confidence among boxes containing
the interpreted bone column.

**Predictions.**

1. **Detection.** Bone crops score above their paired host crops. Read: supported if the bone crop
   wins in at least 3 of 4 pairs and, with 5 or more pairs, a one-sided sign test gives p < 0.05.
2. **Box placement.** Using each detector's best in-column box, compared with the authors'
   interpreted bone top, in periods T of the figure's centre frequency:
   - r < 0 crops: the box does not start at the top. Either the box top is at least 0.5 T after
     the interpreted top (slid), or the box runs more than 1.5 T past the latest echo the authors
     assign to the bone (too tall). Reported per crop as the share of the 25 detectors doing either.
   - r > 0 crops: box top within 0.5 T of the interpreted top for the majority of detectors.
   If no r < 0 crop exists, the dense half is reported as untestable, not as support.
3. **Physics reading.** On polarity-referenced crops, Cbase's sign of the reflection at the bone
   top agrees with the authors' reading. Reported as a count; unreferenced crops are excluded.

**Limits, stated now.** Published figures are processed, compressed, and picked by their authors
because the bone is visible (selection bias toward detection, less so toward box placement).
Gains are unknown. N is tiny. Everything is read per crop and descriptively unless the rule
above says otherwise.

**What did not change:** the main H1a to H1c verdicts and A5 to A7.

**A8 addendum (2026-12-05), written after the figures were opened and calibrated, before any
detector or Cbase saw a crop.** Opening the figures settled things the registration left open:

- **Side labels from the authors.** Schettino et al. read the Site P4A bones as high-velocity
  intervals ("The fossil bones at Site P4A appear as high-velocity intervals"), so every Schettino
  crop is r > 0. Garilli et al. give no polarity or permittivity reading of the bone, so their
  crops are "unread". No crop has an author-read r < 0, so **the dense half of prediction 2 is
  untestable on these sources**, as the registration says to report it.
- **Annotations.** Author marks in saturated colour (yellow trace lines, red fitted hyperbolas,
  cyan crosshairs) are masked by saturation and filled by linear interpolation across distance
  from the nearest unmasked columns; rectangular label boxes are masked by their bounding box and
  filled the same way. White or black arrows and text can't be told apart from data, so any crop
  whose window they enter is excluded. That excludes all the Schettino T2 panels and the Fig 11
  and Fig 12 T1 panels; the exclusions and the calibration are in `src/data/a8_crops.json`.
  The Garilli crops keep a filled red curve along their hyperbola limbs; that is a limit on them.
- **Crops left:** 5 bone crops with 5 paired host crops: Schettino Fig 10 T1 (vertebral column,
  400 MHz, r > 0) and Garilli Fig 5's four B-scans (2 GHz, unread). Garilli Fig 4 paints the bone
  areas over in opaque cyan and is unusable.
- **Time axes.** Schettino panels give TWT directly. Garilli panels give depth; it's converted with
  the authors' own velocity, t = 2z/v, and their reported apex depth gives the bone top.
  Windows reaching past a panel's bottom are padded with zero amplitude.
- **Grid.** Schettino crops use the A1 400 MHz grid; Garilli's 2 GHz crops the A1 800 MHz grid (both
  12 ns by 0.38 m). Periods T for prediction 2 are nominal: 2.5 ns and 0.5 ns.
- **Prediction 3 (Cbase sign) on crops.** Only crops with a polarity reference count: here only
  S10_T1. The readout is the Ricker matched-filter sign (`detect_trace`) of the strongest event
  within T/2 of the authors' bone top on the bone column, relative to the matched-filter sign of
  the direct wave (strongest event in the first 1.5 T, median over the window's columns). The
  expected relative sign for r > 0 is taken from the A1 400 MHz dry sand void B-scans, read the
  same way, before the crop is read. N = 1, so it's reported as one observation.

**A8 result (2026-12-05, note 15).** P1 not supported: bone beats its paired host in 3 of 5 pairs
(sign test p = 0.50); median scores 0.006 to 0.10 against 0.7 to 0.9 on synthetic targets. P2 not
supported for the one r > 0 crop; the r < 0 half untestable (no author-read dense bone). P3
indeterminate (the A1 reference sign splits 4 to 4). A first run with mis-placed label-box masks gave
1 of 5 for P1; fixed and rerun, verdicts unchanged. H1d verdict: the controlled findings can't be
confirmed on published fossil radargrams, and the void-trained detector does not detect bone there.

**A8 on A9 detectors (2026-12-06).** Rerun with the 25 A9 void detectors, as the A9 rule requires:
P1 bone beats host 2 of 5 (p = 0.81), bone scores 0.004 to 0.09; P2 and P3 as before. H1d verdict
unchanged (`results/tables/a8_real_anchor_a9.csv`, figure F5).

### A9, 2026-12-05: folds grouped by geometry, a leak check. Registered before it is run

**Why.** The integrity check before drafting found that A2 folds the scenes, and a scene id
carries the target's lateral position and the frequency (`dry_sand_d010_r040_x19_f0800`).
Scenes with the same host, depth and radius differ only by a few cm of lateral shift or by
frequency, and under A2 they land in different folds: 62 of the 64 test cells at 800 MHz have such
a sibling in that round's training set. A detector can then see a near twin of a test geometry.
That inflates the in-domain baseline (void tested on void) more than the cross-domain score, so
it could inflate the gap. It's a leak a reviewer would catch, and it can't be checked after the
fact (only 2 test cells are clean).

**What.**

1. Folds over geometry groups (host, depth, radius: 16 groups, 8 per host), all positions and
   both frequencies of a group in one fold, dealt per host after a seeded shuffle (seed 42,
   `fold_geometry` in `src/data/build_synthetic_splits.py`,
   `results/tables/a1_full_folds_geom.csv`).
2. Retrain `void`, `rm020` and `void_flip` on these folds, everything else as in the main runs
   (5 folds x 5 seeds, A3 labels, same epochs and augmentation), suffix `_a9`.
3. Bootstrap clustered on the 16 groups (`analyze_transfer --cluster geometry`). This is wider
   than the 80-scene bootstrap, and honestly so: the groups are the independent units.
4. Separately, the main A2 predictions re-bootstrapped with the same 16-group clusters, which
   splits "the intervals were too narrow" from "the folds leaked".

**Pre-registered readings (800 MHz, A4 verdict rule).**

- The A2 verdicts hold if every H1a to H1c verdict on the A9 runs matches the main one and the
  IoU 0.5 and column-hit points for H1a and the mirror D move by less than 0.05 (half the
  minimum effect).
- Leakage mattered if any verdict changes or any of those points moves by 0.05 or more. Then A9
  replaces A2 as the reported protocol, and every downstream number is recomputed on A9 folds.

**A9 result (2026-12-05, note 15).** Re-bootstrapping the A2 predictions on 16 geometry clusters
widens the intervals and changes no verdict. Retrained on geometry folds (75 models), two verdicts
change: H1a box-confounded to **supported** (column hit 0.103 [0.058, 0.141], IoU 0.5 0.76) and H1c
not supported to **hit-only** (recovery at column hit 0.56 [0.29, 0.78]); H1b D stays
box-confounded, and its column-hit D falls to 0.024 [-0.022, 0.061]. The IoU 0.5 D moves by -0.11.
Reading: leakage mattered. A9 replaces A2 as the reported protocol; A5, A6 and the occlusion test
are recomputed on A9 folds.

**A9 downstream (2026-12-05, note 15).** On A9 folds with the 16-group bootstrap: the A5 envelope
arm keeps the main arm's verdicts (H1a supported, column hit 0.105 [0.046, 0.149]; mirror D
box-confounded, IoU 0.5 0.69, column hit 0.017 [-0.020, 0.051]). The A6 physics-label arm has H1a
**box-confounded** (column hit 0.042 [0.004, 0.079], under the 0.10 minimum effect; IoU 0.5 0.70)
and mirror D box-confounded (IoU 0.5 0.60, column hit 0.014). The occlusion test (exploratory,
seed 0) keeps its direction: masking the base echo hurts more than masking the top on 51/64
(r = -0.2) and 50/64 (r = -0.3) cells, one-sided sign test p = 9e-7 and 4e-6.

### A10, 2026-12-05: a second detector family. Registered before it is run

**Why.** Section 5 promised two architecture families so the finding can't be called a YOLO
quirk, and only YOLOv8n has run.

**What.** RT-DETR-l (ultralytics, COCO-pretrained `rtdetr-l.pt`, a transformer detector), on the
A9 folds, conditions `void` and `rm020` (the arms behind H1a, the mirror D and H1c), 5 folds x 5
seeds, the same epochs, image size, augmentation, labels, metrics and 16-group bootstrap as A9.
`void_flip` is left out to save GPU time: H1c's recovery already has `rm020`.

**Pre-registered reading.** The finding is architecture-agnostic if RT-DETR's verdicts for H1a
and the mirror D match YOLOv8n's on A9 folds (both box-confounded, or both not), and its box top
shift at r = -0.3 has the same sign. Otherwise it's reported as architecture-dependent.

**A10 result (2026-12-06, note 15).** RT-DETR-l, 50 models, 16-group bootstrap: H1a **supported**
(column hit 0.122 [0.069, 0.161], IoU 0.5 0.80), mirror D **box-confounded** (IoU 0.5 0.62,
column hit 0.017 [-0.003, 0.038]), box top shift at r = -0.3 of +0.63 (limestone) and +0.34 (dry
sand) box heights. Both verdicts match YOLOv8n's on A9 folds and the shift has the same sign:
the finding is architecture-agnostic. Null false positives per image at 0.25 are higher for
RT-DETR (2.98 against 0.25).

### Deviation D5, 2026-12-05: the domain-adaptation baseline (C3c) is dropped

C3c (DANN-style adversarial adaptation) was registered as a stretch condition for H1c and was never
run. The controlled study found that the void-trained detector already detects dense targets and
fails on box placement because of echo geometry (A5 to A7), so a feature-alignment method aimed at
domain appearance doesn't address the measured failure. H1c is reported on `rm020` (training on
the target domain) and `void_flip` only. Figure F4 drops its DA bar.

### Recall at 0.1 FP per image, 2026-12-06: the registered secondary metric, computed late

The integrity check caught that recall@FPR (section 4) was registered but never computed. It's now
`python -m src.models.analyze_transfer --suffix <arm> --cluster geometry --metric recall`, with a
batched bootstrap tested against the plain function. Tables: `results/tables/*_recall01*`. Column hit,
16-group bootstrap, 10,000 draws:

| arm | H1a | mirror D |
|---|---|---|
| A9 YOLOv8n | 0.31 [0.07, 0.40] | 0.20 [-0.05, 0.22] |
| A9 envelope | 0.23 [0.08, 0.33] | 0.06 [-0.08, 0.11] |
| A9 base-echo labels | 0.05 [-0.02, 0.16] | 0.03 [-0.06, 0.09] |
| A10 RT-DETR-l | 0.29 [0.14, 0.41] | 0.02 [-0.04, 0.10] |

Same reading as AP: a transfer gap at column hit, no sign effect whose interval clears zero, and the gap
goes away with base-echo labels. At IoU 0.5 recall is near zero for the void-trained detector, so
those differences (0.85 to 1.00) mostly measure the box slide. The 0.10 bar was set for AP, so I treat
these as a reading, not verdicts. H1c recovery on recall is 0.75 at column hit with an interval over
zero [-0.13, 0.89].

### P1, 2026-12-06: small-cluster check on the bootstrap. Post hoc, logged before it is run

With 16 geometry groups, a percentile cluster bootstrap can under-cover: the interval is built from
resamples of only 16 units, and a reviewer can fairly ask whether a verdict rests on that. This is a
post hoc robustness check, added after every registered verdict was in. **It cannot change any
registered verdict.** The verdicts stay as A4 and A9 define them; this only says whether a reading
would look different under other small-sample tools.

For each A9 arm in T1 (YOLOv8n main, envelope A5, base-echo labels A6, RT-DETR-l A10), H1a and mirror
D at IoU 0.5 and at column hit, AP, 800 MHz, the same selections as `analyze_transfer`:

1. Leave one group out: the point estimate with each of the 16 groups dropped in turn; report the
   minimum and maximum.
2. A group-level sign-flip test against 0. Within each group, swap which side of the difference its
   images count toward (the two detectors for H1a, the +|r| and -|r| targets for D). All 2^16 = 65,536
   flips, two-sided p. Under the null that the two sides are exchangeable within a group, this is
   exact and needs no large-sample argument.
3. BCa intervals (bias from the 10,000 bootstrap draws, acceleration from the leave-one-out values)
   next to the percentile ones.

A reading "changes" if the sign-flip p is above 0.05 where the percentile interval excluded 0 (or the
reverse), if BCa moves an interval across 0 or across the 0.10 bar, or if dropping one group takes
the point across 0.10. Result: `results/figures/paper/s_small_cluster_check.md`, note 15.

**P1 change, 2026-12-06, before any P1 number was seen.** The exact enumeration of all 65,536 flips
ran 2.5 hours without finishing its first arm (it shares the CPU with another job, and RT-DETR's
300 boxes per image make each flip costly). I stopped it with no output read, and the test now uses
10,000 random flips plus the identity, a valid Monte Carlo p with a standard error under 0.005 near
p = 0.05. Everything else in P1 is unchanged. A test checks the Monte Carlo p against the exact one on
a small case.

### A11, 2026-12-07: does the base echo need a round target? Registered before any run

**Why.** The paper's mechanism rests on one shape. Every A1 target is a circular cylinder, and a
circle is the shape most likely to focus. Fossil bone in cross-section is rarely a circle: a rib or
a flattened limb bone is closer to an ellipse lying on its side, and a vertebra is irregular. A
reviewer can fairly ask whether "the base echo is the strongest" is a property of dense targets or
of circles. This check puts dense targets of other shapes into the same 2D setup and reads them with
the A7 part 1 rules. It cannot change any registered verdict; it says how far the mechanism reaches.

**Setup** (`src/data/lens_shape_check.py`, gprMax 4.0.2, OpenCL on the RTX 5090).

- 2D, A1 physics: ideal line source, Ricker 800 MHz, Tx and Rx 0.04 m apart on the surface, centred
  over the target's topmost point, host sigma 0.005 S/m, lossless target, 12 ns window. Hosts dry
  sand (eps 4) and limestone (eps 8.4). Targets void, rm020 and rm030 (A1 permittivities), plus one
  null (no target) per host. One A-scan per model.
- Grid 1 mm, so the shapes are resolved better than A1's 2 mm. Domain 1.20 m wide, 0.30 m of
  ground, 0.04 m of air, target centred laterally.
- Every target's top is 0.08 m below the surface and its vertical thickness through the top is
  0.10 m, the A1 cell at 0.13 m depth with R = 0.05 m. So the predicted top and base times are the
  same for every shape; only the shape around the apex changes.
- Shapes, written as one #box per 1 mm row (cell centres inside the shape), except the reference:
  - `circle_cyl`: R = 0.05 m, written with #cylinder as in A1. The reference.
  - `circle_box`: the same circle written as rows. Rasterisation check only.
  - `ell2`: ellipse lying flat, semi-axes 0.10 m across and 0.05 m down (2:1).
  - `ell4`: ellipse lying flat, 0.20 m by 0.05 m (4:1). Its top is almost flat over the first
    Fresnel zone.
  - `tall`: ellipse standing up, 0.025 m by 0.05 m (1:2).
  - `blob1`, `blob2`, `blob3`: r(theta) = 0.05 (1 + sum over k = 2, 3, 4 of a_k cos(k theta + phi_k)),
    a_k uniform in [-0.12, 0.12] and phi_k uniform in [0, 2 pi), from `numpy.random.default_rng`
    with seeds 1, 2 and 3. Then rescaled about the top so the vertical thickness through the topmost
    point is 0.10 m. The antenna sits over the topmost point.
  - `slab`: a rectangle 0.80 m wide and 0.10 m thick. Flat, so nothing focuses. The negative
    control. Its corners are far enough out that their diffraction arrives after every base window;
    the code checks this from the geometry before it runs anything.

**Fixed readout.** The A7 part 1 rules, with the void of the same shape and host as the time
reference: t_ant from the void's first scattered envelope peak of at least half the maximum, minus
the geometric top time; T from the void's spectral peak; t_top = geometric top time + t_ant;
t_base = t_top + 2 H sqrt(eps_t) / c with H = 0.10 m; base over top = envelope maximum within T/2 of
t_base over envelope maximum within T/2 of t_top. Scattered trace = target run minus the host's null.

**Predictions.** A shape "keeps the lens" if base over top > 1 in at least 3 of its 4 dense cases
(2 hosts x rm020, rm030).

- S0, guard (the readout can say no): `slab` has base over top < 1 in at least 3 of 4. If S0 fails,
  S1 and S2 are not read, because then the readout can't tell a lens from no lens.
- S1, the lens is not a circle artifact: all six rounded shapes (`circle_cyl`, `ell2`, `tall`,
  `blob1` to `blob3`) keep the lens. Supported if all six do, refuted if two or more don't, partial
  if exactly one doesn't (and I name it).
- S2, flat targets: `ell4` is a question, not a prediction. I don't know which way it goes. If it
  keeps the lens, the mechanism reaches flattened bone. If it doesn't, the paper says the base echo
  needs a cross-section rounded on the scale of the wavelength.
- C1, rasterisation: `circle_box` base over top within 10% of `circle_cyl` in all 4 cases. If C1
  fails, the row-written shapes are not comparable to the reference, and S1 and S2 are reported as
  not decided.

**Reported, not tested:** base timing error in T and top polarity against the void (A7's P2 and P3)
for every shape; `circle_cyl` against the A1 range (1.7 to 2.2 at 2 mm); and a paraxial ray estimate
of base over top per shape, which I worked out while designing this and which already misses the
circle (0.89 to 1.05 against 1.7 to 2.2 in the full-wave runs). So ray optics is no guide at this
size, and I don't use it to set any bar.

**Scope.** 2D, ideal source, 800 MHz, one depth. No detectors and no B-scans: this is about the echo
the detectors box, not the detectors. If S1 holds, the paper's limitation "cylinders only" becomes
"cylinders and the shapes in A11". Result in note 15 and `results/tables/a11_lens_shape.csv`.

### A12, 2026-12-07: gprMax against the exact solution for a cylinder. Registered before any run

**Why.** Every lens number in the paper comes from one solver. A reviewer can ask whether a dense
cylinder's strong base echo is real physics or a gprMax artifact (grid dispersion, the staircased
circle, the source model). A circular cylinder under a line source has an exact answer, a Bessel and
Hankel series, so this checks gprMax against the physics itself, not against a second code with
its own errors. I had planned a second FDTD code (Meep), but it doesn't run on this machine without
Linux, and the exact solution is the stronger check anyway.

**Setup** (`src/data/exact_cylinder_check.py`).

- Full space: host everywhere, no ground surface, because the series is for a cylinder in an
  unbounded medium. Otherwise the A1 cell: R = 0.05 m, line source and receiver 0.04 m apart and
  0.08 m above the top of the cylinder, centred over it, Ricker 800 MHz, host sigma 0.005 S/m,
  lossless target. Hosts dry sand and limestone; targets void, rm020, rm030; scattered trace =
  target run minus null run. 12 ns.
- gprMax: 2D, 1 mm grid, #cylinder, hertzian_dipole z, domain 0.60 m x 0.60 m. The same models at
  2 mm, the A1 grid, are reported but not tested.
- Exact: TMz, e^{jwt}. The scattered Ez at the receiver for each frequency is
  -(w mu0 / 4) I(w) sum_n c_n H_n(k1 rho_s) H_n(k1 rho_r) e^{jn(phi_r - phi_s)}, with c_n from
  continuity of Ez and H_phi at rho = R, complex host k from sigma. I(w) is the FFT of gprMax's own
  Ricker samples at gprMax's dt, so both traces share time axis and source pulse. Back to time by
  inverse FFT.
- Readout: the A7 part 1 rules, each solver with its own void as the time reference.

**Code checks, before the comparison is read.** (1) Doubling the number of series terms changes the
trace by less than 1e-6 of its peak. (2) A target with the host's permittivity gives a zero
scattered trace. (3) Swapping source and receiver gives the same trace (reciprocity).

**Predictions.**

- V1, the waveforms agree: zero-lag normalised correlation between the gprMax and exact scattered
  traces >= 0.95 in all 6 cases (2 hosts x void, rm020, rm030).
- V2, the lens is real: exact base over top > 1 for rm020 and rm030 in both hosts (4 of 4).
- V3, gprMax gets its size right: gprMax base over top within 10% of the exact value in all 4 dense
  cases.

V1 and V3 together say gprMax's lens numbers are physics at this grid. V2 on its own says the
mechanism doesn't depend on any solver. If V2 fails, the paper's mechanism is wrong in full space and
I say so. If V1 or V3 fails at 1 mm, the 2 mm numbers say whether A1's grid makes it worse.

**Scope.** Full space, not a half space: the ground surface and the antenna's coupling to it are
not in the series. A7 already covers real antennas. Result in note 15 and
`results/tables/a12_exact_cylinder.csv`.

### A13, 2026-12-07: a real fossil bone in 3D. Registered before any run

**Why.** A11 asks whether the lens needs a circle; it still uses smooth made-up shapes in 2D. This
puts the scanned shape of a real fossil bone under a real antenna model in 3D, read with the A7
rules, so the paper can say what happens with an actual bone and not just a cylinder.

**The bone.** USNM V18254, a vertebra of the mosasaur *Plioplatecarpus primaevus* (holotype, NMNH
Paleobiology), from the Smithsonian 3D programme, CC0. The 150k-face OBJ, scale in metres,
`Plioplatecarpus_primaevus_Russell__1967-150k-4096-obj_std.zip`, sha256 `53f925e1...5d4f71`,
downloaded 2026-12-07 with the user's approval. It is watertight (every edge is used by exactly two
faces), 9.3 x 11.0 x 8.9 cm, 189 cm^3. The mesh is only a shape: the bone is filled with one
permittivity, as the A1 cylinder is. Its internal structure is not modelled.

**Setup** (`src/data/real_bone_check.py`, gprMax 4.0.2, OpenCL on the RTX 5090, 1 mm cells, the
A7 domain rules with the across-profile span widened to fit the bone).

- Voxels: a 1 mm cell is bone if its centre is inside the mesh (ray parity along z). Code check:
  voxel volume within 2% of the mesh volume.
- Orientation from the principal axes of the voxel centres, each axis signed so its largest
  component is positive. The smallest axis is always vertical, so the bone lies flat as it would
  in sediment. `along`: longest axis along y, the dipole and bowtie polarisation, as A7's cylinder
  axis. `across`: longest axis along x, across the profile.
- Placement: the antenna midpoint over the bone's x-y centroid. The bone is moved down so the
  highest bone cell within 1 cm of the vertical line under the midpoint is 0.13 m below the
  surface, A7's top depth.
- Targets: void, rm020, rm030 (A1 permittivities) of this shape, plus one null per host. Hosts dry
  sand and limestone. Sources: `gssi1500` and `dipole1500` from A7.
- Readout: the A7 part 1 rules, with the void of the same shape, orientation, host and source as
  the time reference. On the vertical line under the midpoint, d_top is the top depth (0.13 m),
  h_b the total bone length and h_g the length of any gaps between the first and last bone cell
  (the neural canal, for example). t_base = t_top + 2 (h_b sqrt(eps_t) + h_g sqrt(eps_h)) / c.

**Predictions.**

- B1, the lens holds for a real bone: base over top > 1 with `gssi1500` for rm020 and rm030 in both
  hosts and both orientations (8 cases). Read as A7's P1: "holds" if at least 7, "fails" if 4 or
  fewer, partial otherwise. `dipole1500` is reported alongside.
- Reported, not tested: base timing error in T and top polarity against the void, per case.

**Pictures, reported only.** A wavefield movie from x-z slice snapshots through the antenna
(limestone, rm030 and void, `along`, `dipole1500`), a B-scan across the bone with `gssi1500`
(limestone, null, void and rm030, `along`, 32 traces at 12 mm as in A7 part 2), and a 3D view of the
bone in the ground. None of these is tested.

**Scope.** One bone, one fill permittivity, two orientations, one depth. Result in note 15 and
`results/tables/a13_real_bone.csv`.

**A13 correction, 2026-12-07, before any bone model ran.** The setup says d_top on the line under
the midpoint is "0.13 m". It isn't: the placement rule puts the highest bone cell within 1 cm of
that line at 0.13 m, and on the line itself the top is 0.139 m (`along`) and 0.138 m (`across`).
The readout uses the line under the midpoint for d_top, h_b and h_g, as the rule says; the
"(0.13 m)" was my mistake in the text. On that line h_b is 0.035 m and 0.036 m with no gaps, much
thinner than the A1 cylinder's 0.10 m, so this bone tests a thin, flat target. The voxel check
passed: 189.24 cm^3 against the mesh's 189.29 cm^3 (-0.03%).

**A13 result, 2026-12-07.** B1 fails: base over top > 1 in 2 of 8 `gssi1500` cases (0.24 to 1.33)
and 2 of 8 with `dipole1500` (0.24 to 1.15). Every dense top still flips sign against the void (16 of
16). The base timing error is large and always positive, +0.29 to +1.04 T: the strongest late echo
comes later than the line under the antenna predicts (3.5 cm of bone there), from the thicker
centrum around it. So the registered window often sat on a trough.

**A13 exploratory, post hoc, labelled. It does not change B1.** With the window freed (the largest
envelope peak more than one period after the top, over the top window maximum), the late echo
exceeds the top in 6 of 8 `gssi1500` cases, 0.76 to 1.35, arriving 1.1 to 1.7 ns after the top.
Reading: this real vertebra, thin under the antenna and irregular, gives a late echo about as
strong as its top, not the clear base-dominated return of a 10 cm cylinder (A7, 1.36 to 1.77). The
paper's mechanism is shown for rounded targets on the scale of the A1 cylinder (A11, A12); for a
real, thinner bone it is mixed, and the simple base-time model doesn't place the echo.
