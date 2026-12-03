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

> **Amendment A1 (2026-12-03), supersedes the H1a, H1b and H1d rows above.** Reason and the
> full log entry are in section 11. Short version: Peredo's whale bones are *low*-eps (porous,
> air and gypsum filled) and read with void-like polarity, while iron-mineralized bone is high-eps.
> So "fossil bone" isn't one polarity. The bone target becomes a permittivity sweep across the
> host value, with signed reflection coefficient r (r > 0 void-like, r < 0 inverted) as the
> variable. The prediction H1 makes is that transfer drops **sharply where r changes sign**, not
> gradually as |r| shrinks. Metrics, the 0.10 / 0.05 thresholds, seeds and CIs are unchanged.
>
> Named anchor points on the sweep (absolute eps, the same materials in every host):
>
> | anchor | eps | r in dry sand (4) | r in limestone (6) | what it stands for |
> |---|---|---|---|---|
> | void | 1 | +0.333 | +0.420 | air cavity, the training source domain |
> | porous bone | 2.5 | +0.117 | +0.215 | Peredo's Ica whale bone (air/gypsum in the pores) |
> | null | = host | 0 | 0 | no contrast, negative control |
> | fluorapatite bone | 9 | -0.200 | -0.101 | the pre-amendment `bone` class, kept for continuity |
> | iron-mineralized bone | 15 | -0.319 | -0.225 | goethite/hematite-filled bone, Dinosaur Ridge style (eps ~12-19) |
>
> | ID | Claim (amended) | Supported if | Refuted if |
> |----|-------|--------------|------------|
> | **H1a** | The gap exists for high-eps bone | at the iron-mineralized anchor, mAP(iron->iron ceiling) - mAP(void->iron) >= **0.10**, CI excludes 0. Same rule reported at fluorapatite bone as a secondary. | drop < 0.05 or CI includes 0 |
> | **H1b** | Polarity is the cause, and the drop is sharp at the sign change | (primary) over the mirror pairs of porous, fluorapatite and iron bone (3 per host, 6 total; the void / mirror-void pair is reported separately because its + side is the training domain itself), the void-trained pooled difference D = mean[mAP(+\|r\|) - mAP(-\|r\|)] >= **0.10**, CI excludes 0. (shape, reported with a pre-set reading) fitting mAP = a + b+ \|r\| [r>0] + b- \|r\| [r<0] per host, "sharp" means b+ CI excludes 0 and b- CI includes 0 or b- <= 0.25 b+ | D's CI includes 0, i.e. the curve is symmetric in r (contrast, not sign). "Gradual" shape = b+ and b- CIs overlap. |
> | **H1c** | The gap is closable | unchanged, measured on the H1a gap at the iron-mineralized anchor | unchanged |
> | **H1d** | Real bone sorts by polarity | each digitized crop gets a side label (r > 0 or r < 0) from the Cbase filter plus the source paper's own reading, logged in `papers/sources.md` **before** any detector sees it. Porous / r > 0 crops (Peredo P4A): void-like, so polarity-aware adaptation gives no gain (one-sided sign test for adapted > baseline not significant at p < 0.1). r < 0 crops: adapted > baseline, one-sided sign test p < 0.1. | adapted > baseline on r > 0 crops (sign test p < 0.1), or adapted <= baseline on r < 0 crops. If no r < 0 real crops exist, that half is reported as untestable, not as support. |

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

> **Amendment A1 (2026-12-03).** The conditions keep their names, but "bone" and "anti-bone" now
> mean points on the sweep (section 1 table):
> - C0b and C3a use the **iron-mineralized anchor** as the target domain (the fluorapatite anchor
>   is run alongside as a secondary).
> - C1 tests the void-trained detector on **every sweep value**, which gives the full
>   mAP vs signed-r curve.
> - C2 is the set of **mirror pairs** (equal \|r\|, opposite sign). The old anti_bone is the
>   mirror of fluorapatite bone, so it's still in there. The void / mirror-void pair and the
>   ±0.05 pair are reported but not part of the H1b primary rule.
> - C3b/C3c adapt towards the r < 0 side and are scored at the iron anchor plus the whole r < 0
>   side.
> - Cnull is the null point of the sweep.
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
- **Fidelity validation (required before use):** reproduce Peredo's bone polarity triplet and a
  Garilli-style hyperbola in the synthetic output; report the match. Do not use sims that
  fail this check.

> **Amendment A1 (2026-12-03), supersedes the dielectric, size and fidelity bullets above.**
>
> - **Hosts:** dry sand (4) and limestone (6) for the main sweep. Wet sand and clay move to a
>   later extension. Wet sand (15-25) puts the iron anchor almost on the null, and the mirror of
>   void in it would need eps ~80, which a 2 mm grid can't resolve.
> - **Sweep values per host (11):** the 5 anchors, the mirror of each non-null anchor (same \|r\|,
>   opposite sign), and r = ±0.05 either side of the host to pin down the crossing.
>
>   | host | target eps, ordered by r from +0.42 to -0.42 |
>   |---|---|
>   | dry sand (4) | 1.00 void, 1.07 mirror-iron, 1.78 mirror-fluorapatite (old anti_bone), 2.50 porous, 3.27 (r +0.05), 4.00 null, 4.89 (r -0.05), 6.40 mirror-porous, 9.00 fluorapatite, 15.00 iron, 16.00 mirror-void |
>   | limestone (6) | 1.00 void, 2.40 mirror-iron, 2.50 porous, 4.00 mirror-fluorapatite (old anti_bone), 4.91 (r +0.05), 6.00 null, 7.33 (r -0.05), 9.00 fluorapatite, 14.40 mirror-porous, 15.00 iron, 36.00 mirror-void |
>
>   Two near-duplicates (1.00 vs 1.07 in sand, 2.40 vs 2.50 in limestone) fall out of the
>   construction. I'm keeping both, they're a free consistency check.
> - **Size:** 40 paired geometry cells per host, every cell simulated at all 11 values, so
>   2 x 11 x 40 = **880 B-scans**, with 80 void scenes for training (the old plan had ~75 per type).
>   At the measured 16.1 s per B-scan (note 15, CPU, pilot geometry) that's about **4 h**. It fits
>   inside the note 15 envelope (about 80 min for row A plus about 10 h for row B). How the 40
>   cells split over depth, frequency, x position and radius waits on the open 400 MHz question.
> - **Splits:** by geometry cell. All 11 sweep values of a cell go to the same split, so a test
>   geometry is never seen in training at any eps. Without this a void-trained detector could be
>   scored on bone in a geometry it already learned as a void.
> - **Fidelity criterion:** the Peredo comparison now tests the **porous-bone anchor** (2.5), not
>   the old bone class: a porous slab, with and without a 1 cm Mn-oxide layer, has to give
>   Peredo's + - + sign sequence, and the high-eps anchors (9, 15) have to give the mirror - + -.
>   The polarity check covers every sweep value with \|r\| >= 0.10: the correlation with void
>   must have the sign of r, and each mirror pair's amplitude ratio must be in [0.8, 1.25]. The
>   ±0.05 points are reported, not gated. The pilot check ran porous bone at eps 2.2 (Peredo's
>   worked example) and got + - +. It gets re-run at 2.5 when the gate is re-run.
> - **Still open, not decided by A1:** what to do with 400 MHz on 10 cm targets (tuning), and the
>   hyperbola velocity readout (note 15).

### 3.3 Real-fossil anchor (digitized, H1d)
Small test-only set digitized from B-scan figures in Garilli (theropod), Peredo (whale),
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

1. [ ] This spec reviewed/frozen.
2. [ ] gprMax running on CUDA box; fidelity check passes (§3.2).
   - 2026-12-03: first half done. gprMax 4.0.2 runs on the 5090 (OpenCL GPU backend, matches the
     CPU solver to ~6e-6). The fidelity check ran and **did not pass as written**: 800 MHz cells
     pass polarity and control magnitude, 400 MHz cells fail (target below tuning thickness), my
     hyperbola velocity readout is biased, and Peredo's + - + triplet turns out to be a low-eps
     bone signature, the opposite of the `bone` class. Details: `docs/notes/15_gprmax_on_5090.md`.
   - 2026-12-03, later the same day: amendment A1 (section 11) turns bone into an eps sweep. The
     gate has to be re-run against the amended criterion (porous point) before milestone 3.
3. [ ] Controlled synthetic sets generated (void/bone/anti-bone/null), manifests logged.
   - 2026-12-03: 32-model pilot simulated, merged, converted, with manifest and per-B-scan
     timing log. Full set held at the milestone 2 gate on purpose. Sized plan in note 15
     section 5 (about 80 min at pilot geometry, about 10 h for deeper scenes).
4. [ ] Real-fossil digitized anchor collected + provenance logged.
5. [ ] Physics baseline implemented (Cbase).
6. [ ] C0-C2 run on 2 architectures -> H1a, H1b decided.
7. [ ] C3 adaptation run -> H1c decided.
8. [ ] C4 real anchor -> H1d decided.
9. [ ] Tables/figures assembled; write-up.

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

**Why:** when I set up the fidelity check I reread Peredo et al. (2024) to match their + - +
triplet exactly. The triplet turns out to come from low-eps bone: the Ica whale bones read as
high-velocity (low eps) because their pores hold air and gypsum, and the triplet is that bone
plus a thin Mn-oxide layer under it. The same paper says iron-mineralized bone goes the other way
(high eps). My June spec treated fossil bone as a single high-eps class (7-12) and pinned the
triplet on it. That was a misreading. I simulated both cases and got + - + for porous bone and
- + - for eps 9 bone, so the physics backs this up (note 15, `gprmax_fidelity_peredo_triplet.png`).

**What changed:**
- Section 1: H1a, H1b and H1d restated for a sweep over target eps across the host value, with
  named anchors (porous bone 2.5, null = host, fluorapatite bone 9, iron-mineralized bone 15).
  H1b's prediction is now a sharp drop where r changes sign, tested on mirror pairs plus a shape fit.
  H1d now predicts porous real bone reads void-like.
- Section 2: conditions mapped onto sweep points. anti_bone is one of the mirror pairs.
- Section 3.2: hosts cut to dry sand and limestone for the main sweep, 11 values per host, 40 paired
  cells per host (880 B-scans, about 4 h CPU), splits by geometry cell across all sweep values,
  and the Peredo fidelity test moved to the porous anchor.

**What did not change:** the metrics (section 4), the 0.10 / 0.05 thresholds, >= 5 seeds,
bootstrap CIs, the H1c rule, the models (section 5) and the statistical plan (section 6).

**Options I looked at:** (a) keep `bone` as the high-eps class and add a separate `porous_bone`
class, (b) sweep eps across the host. I picked (b) with named anchors. It turns the anti_bone
control into a whole set of matched pairs, and the sharpness of the drop at r = 0 is a stronger
test of "polarity is the cause" than one pair.

**Still open after A1:** 400 MHz on 10 cm targets, and the hyperbola velocity readout (note 15).
The cell layout inside the 40 per host waits on the 400 MHz decision.

**Integrity check on A1:** run 2026-12-03, recorded in note 15 (section "Amendment A1").
