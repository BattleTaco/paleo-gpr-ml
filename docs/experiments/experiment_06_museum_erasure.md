# Experiment 06, Erasing the Museum from the Embedding (pre-registered)

**Date**: 2026-12-04
**Status**: Pre-registration. Written before any eraser has been fit on the probe set and before
any probe in this experiment has run.
**Data**: experiment 04's frozen full-view embeddings, unchanged: `_emb/dinov2_full_probe.npz`
(SHA-256 `2017883467fc032e2bae752a111d15c37e5904c37a772f5b9599a62defa4ce87`) and
`_emb/siglip2_full_probe.npz` (`2a7509580cafefcc9fd7ebc97b06a595813d6c1b20c8c2cb7ca7efe0688ca563`).
3407 photos, 3392 specimen groups, 15 classes, 6 museums.
**Rule I hold myself to**: thresholds and analysis below are fixed now. Any change made after
seeing results is logged in section 8 with a date and reason, and reported with the results.

What I have already seen: all of experiments 04 and 05 (notes 16 and 18). G is 0.286 (DINOv2)
and 0.321 (SigLIP 2) on these exact vectors. Blanking the photo edges didn't raise A_out, and the
museum stays readable from the middle of the photo. Nothing in this design has been run.

---

## 0. Purpose

Experiments 04 and 05 kept finding the museum in the embedding and couldn't remove it from the
pixels. This one removes it from the embedding instead: find the linear directions that tell
museums apart within a class, erase them, and see whether the class probe then does better on a
museum it never saw.

It doesn't need to know what the museum signal is made of (backdrop, lighting, props, camera or
collection content). If A_out rises, the shortcut is at least partly linear and removable, which
is a usable fix. If it doesn't, the class probe on unseen museums isn't held back by the linear
museum directions, which narrows where the gap comes from.

---

## 1. The eraser

**LEACE** (Belrose et al. 2023, "LEACE: Perfect linear concept erasure in closed form"). Given
embeddings X and a concept Z, it finds the smallest change to X, in the least-squares sense, that
makes Cov(X', Z) = 0, so no linear predictor of Z does better than a constant on the data it was
fit to. Closed form: with W = Σ_XX^(-1/2) (whitening) and P the orthogonal projection onto the
column space of W Σ_XZ,

    x' = x - W⁺ P W (x - μ)

Implemented in numpy in `src/vision/museum_erasure.py`, no package. Eigenvalues of Σ_XX under
1e-6 times the largest are treated as zero (pseudo-inverse). The constant shift from μ is kept as
written; it doesn't matter to a probe with an intercept.

**The concept: museum within class.** Erasing plain museum identity would also erase class
information, because museums hold different class mixes. So I fit the eraser on within-class
residuals:

- X_c = x minus the mean x of its class (class means from the fitting data)
- Z = one-hot of the (class, museum) cell, minus the mean one-hot of its class

Σ_XX and Σ_XZ come from X_c and Z. The eraser then removes the directions along which museum
varies **inside** a class. (Corrected 2026-12-04, section 8: I first wrote that it leaves the
directions separating class means alone. That isn't guaranteed. The eraser is applied to raw
vectors, and where a museum direction overlaps a class-mean direction, the class part along it
goes too.) Its rank
is at most the number of (class, museum) cells minus the number of classes in the fitting data.
The eraser is applied to the raw x; the class is never needed at test time.

**Leak-free fitting.** The eraser is always fit on the training part only: inside each A_in fold
on that fold's training photos, inside each leave-one-museum-out fold on the five training
museums. The held-out museum is never used to fit anything.

**Control: random erasure of the same rank.** To check that a gain doesn't just come from
throwing away dimensions, I also erase r random directions in the whitened space (r = the LEACE
rank of that fold), in the same form x - W⁺ Q W (x - μ) with Q a projection onto r random
orthonormal directions. Five random draws (seeds 0 to 4) per fold, results averaged.

---

## 2. Hypotheses and pre-registered decision rules

Probe, A_in, A_out, G and the P1 statistic exactly as in experiment 04 section 2, on the vectors
named above. CI is a 95% percentile bootstrap over specimen groups, 10,000 resamples, one draw
shared by raw, erased and random, so all differences are paired.

| ID | Claim | Supported if | Refuted if |
|----|-------|--------------|------------|
| **L1** | The eraser removes within-class museum information (manipulation check) | P1 statistic after erasure < **0.10**, eraser fit inside each fold | P1 after erasure >= **0.20** |
| **L2** | Erasing it helps on an unseen museum | **A_out(erased) - A_out(raw) >= 0.03**, paired CI excludes 0, **and** A_out(erased) - A_out(random) >= **0.02** | gain < 0.01 or its CI includes 0 |
| **L3** | Not one model's quirk | L2's gain has the same sign on both backbones | the signs differ |

Between the bars is inconclusive, reported with the numbers. L1 and L2 are decided per backbone.

**If L1 is not supported** (P1 stays at 0.10 or above), the eraser didn't remove what it was meant
to, and L2 is reported but marked as resting on an incomplete erasure.

**Reported with every result, no bar:** A_in and G after erasure and after random erasure, the
change in A_in, per-museum A_out, per-class recall out, the eraser rank per fold, and the kNN check.

**Reading the outcomes.** L1 and L2 supported: the museum shortcut is linear and removing it
lifts transfer, so erasure is a cheap fix worth carrying forward. L1 supported, L2 refuted: the
museum is gone from the linear view, yet the probe does no better on new museums, so the gap
comes from something the museum directions don't capture (for example, each museum holding
different fossils within a class). The decision bars are 0.03 and 0.02, on the same scale as the
drops in experiments 04 (P3) and 05 (E2).

---

## 3. Data and freeze

No new embeddings. The two files and hashes above are the input; `museum_erasure.py` checks the
hashes before running. Probe set, groups, eligible museums and eligible P1 classes are
experiment 04's.

---

## 4. Statistical analysis plan

- A_in: 5-fold StratifiedGroupKFold over specimen groups, fold seeds 0 to 4, eraser refit in
  every fold. A_out: leave one museum out, eraser refit for each held-out museum. P1: museum
  predicted within each eligible class, same 5 folds by 5 seeds, with the eraser fit on every probe
  photo outside that test fold (all classes) and applied before the within-class museum probe.
- Bootstrap: 10,000 resamples of specimen groups within each museum (within class and museum for
  P1), seed 2026, on fixed out-of-fold predictions.
- Three claims per backbone, each with its own bar. No pooling over backbones.

### Exploratory, labelled, not part of L1 to L3

- Plain LEACE on museum identity (no within-class centring), to show how much class it takes with it.
- Which classes gain or lose the most after erasure.

---

## 5. Code checks before the real run

Done on synthetic data and recorded in section 8 before the probe touches the real vectors:

1. After fitting, the cross-covariance of the erased fitting data with Z is zero (to 1e-8 relative).
2. On synthetic data where a museum offset sits in a few directions and class sits in others,
   erasure takes within-class museum accuracy to chance and keeps class accuracy.
3. The eraser is idempotent (erasing twice changes nothing).
4. Random erasure has the requested rank.

---

## 6. Threats to validity

| Objection | Answer |
|---|---|
| "It erases class too" | It can. Fitting on within-class residuals targets museum-within-class directions, but class-mean differences that overlap them are removed with them (corrected 2026-12-04, section 8). That is why the A_in change and the random-rank control are reported |
| "Any dimension cut helps a small-data probe" | Random erasure of the same rank, same whitening, is a required comparison in L2 |
| "The eraser saw the test museum" | Never: refit on training museums in every fold |
| "Linear erasure misses nonlinear museum cues" | Yes, and the probe is linear too, so it's the cue the probe can use. kNN is reported as a nonlinear check |
| "Bars picked after experiment 05" | Same scale as P3 and E2, fixed here before any eraser was fit |

---

## 7. Milestones (gates, not dates)

1. [x] Code checks (section 5) pass, recorded in section 8.
2. [x] L1 to L3 decided, results in a note, `research-integrity-check` run.

---

## 8. Freeze record and amendment log

| Date | What | Why |
|---|---|---|
| 2026-12-04 | Pre-registration written | Before any eraser was fit on the probe set |
| 2026-12-04 | **Code checks done** (section 5), `tests/test_museum_erasure.py`, synthetic data only (class in 3 dims, museum in 2, 40-d noise): cross-covariance after erasure under 1e-8 of before; within-class museum accuracy from above 0.6 to under 0.40 (chance 0.33) with class accuracy above 0.9; eraser idempotent; random eraser has the requested rank; LEACE rank = cells minus classes (6). Wording fix in section 4: the P1 eraser is fit on every probe photo outside the test fold, which is what 'the whole training fold' meant | Before any eraser touched the real vectors |
| 2026-12-04 | **Milestone 2 done: L1 supported, L2 refuted on both backbones, L3 supported by the rule (both gains negative).** Eraser rank 51 to 57 per leave-one-museum-out fold, 62 to 66 per A_in fold. L1: P1 after erasure 0.000 [0.000, 0.000] on both. L2: A_out raw to erased, DINOv2 0.472 to 0.454, gain -0.019 [-0.032, -0.005], vs random -0.012 [-0.023, -0.002]; SigLIP 2 0.444 to 0.436, gain -0.008 [-0.025, 0.007], vs random -0.001 [-0.015, 0.014]. A_in change -0.019 and -0.033. L3: both gains negative, so the signs agree; what they agree on is that erasure did not help. **L1's zero is mechanical, stated so it isn't overread**: LEACE makes every museum's mean equal within each class on the fit data, so a balanced linear probe trained on erased data has nothing to fit and predicts one museum for every photo, which gives exactly 1/k. L1 shows the eraser did its job on the data it was fit to, not that museum is gone from new photos. Exploratory check added after seeing L1, not part of any decision: within-class museum prediction with kNN (k = 10, cosine), fold seed 0, eraser fit the same way. Excess over chance raw to erased: DINOv2 0.462 to 0.307, SigLIP 2 0.623 to 0.298. Museum stays readable from the neighbourhood structure after linear erasure. Full output `results/logs/exp06_erasure.log`, `results/experiment_06/`, note 19 | Result, decided by the section 2 rules as written. The kNN check was added after the run and is labelled exploratory |
| 2026-12-04 | **Review fixes, no result changed.** (1) `museum_erasure.py` now checks file order, labels, museums and groups in the frozen archive against `_groups/groups.csv`, not just the vector hash; both archives pass. (2) Per-class recall on scored held-out-museum photos is now exported for raw, erased and random (random averaged over its 5 draws), as section 2 asked for. (3) The post-hoc kNN museum check is now a versioned command (`--explore-knn`) writing `results/experiment_06/explore_knn_museum.json`, still labelled exploratory and outside L1 to L3. Rerun with these changes: every field of both backbone JSONs and L3.json is identical to the first run, and the kNN numbers match (0.307 and 0.298 after erasure). (4) Correction to section 1 and section 6: I had written that within-class fitting leaves class-mean directions alone. That isn't guaranteed when the eraser is applied to raw vectors, because class-mean differences that overlap a museum direction are removed with it. Wording fixed in both places and in note 19 | Copilot review on PR #5. (4) changes a claim, not a rule or a number |
