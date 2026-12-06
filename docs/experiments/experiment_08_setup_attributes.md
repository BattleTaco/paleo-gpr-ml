# Experiment 08, Which Part of the Setup? Named Photo Attributes Inside a Genus (pre-registered)

**Date**: 2026-12-04
**Status**: Pre-registration. Written before any setup attribute is annotated. No annotator has
run and I have not looked at the experiment 07 photos as a set (I have seen the experiment 05
preview grids of pilot photos, which show that museums photograph differently, and nothing else).
**Rule I hold myself to**: thresholds and analysis below are fixed now. Any change made after
seeing results is logged in section 9 with a date and reason, and reported with the results.

What I have already seen: experiments 04 to 07 (notes 16, 18, 19, 20). Inside one genus the
museum is read at balanced accuracy 0.93 (DINOv2) and 0.98 (SigLIP 2), as well as inside a class
once the number of museums is accounted for. So the museum signal isn't the genus mix. It is
photo setup, or content below genus level. This experiment names candidate setup features, has
them labelled blind, and asks how much of the museum signal they carry.

---

## 0. Purpose

"Setup" so far has been a leftover: whatever the genus doesn't explain. Here I make it concrete.
Six setup attributes a person could check on a photo (background, scale bar, colour chart, label
in frame, how much of the frame the fossil fills, one view or several) are labelled on every photo
of the experiment 07 analysis set by two AI annotators that don't see the museum, the genus or the
file name. Then three questions:

1. Do the named attributes alone tell the museums apart inside a genus?
2. Inside a genus, among photos with the **same** attribute profile, can the embedding still tell
   the museums apart? If yes, the museum signal goes beyond what I named.
3. Does a genus probe trained so that setup and genus are less tied together transfer better to
   an unseen museum?

---

## 1. Hypotheses and pre-registered decision rules

**Normalised P1.** Experiment 07 showed that excess over chance (balanced accuracy minus 1/k)
can't be compared across cells with different numbers of museums k, because its ceiling is
1 - 1/k. Every P1 here is normalised: (balanced accuracy - 1/k) / (1 - 1/k), averaged over cells.
It is 0 at chance and 1 when every museum is named correctly. Written P1n.

CI: 95% percentile bootstrap over specimen groups, 10,000 resamples, seed 2026, strata given in
section 5.

| ID | Claim | Supported if | Refuted if |
|----|-------|--------------|------------|
| **G0** | Gate, per attribute: the two annotators agree and the consensus matches a reference | Cohen's kappa(A, B) >= **0.60** on the analysis set **and** consensus matches the reference on >= **85%** of the reference sample (photos with consensus) | either bar missed: the attribute is dropped |
| **S1** | The named attributes alone tell museums apart inside a genus | P1n_attr >= **0.40**, CI excludes 0 | < 0.20 or CI includes 0 |
| **S2** | The attributes carry most of the embedding's museum signal | R = P1n_attr / P1n_emb >= **0.60**, CI lower bound > 0.30 | R < 0.30 |
| **S3** | The embedding still tells museums apart at matched setup | P1n_matched >= **0.40**, CI excludes 0 | < 0.20 or CI includes 0 |
| **S4** | Setup-balanced training transfers better | A_out gain >= **0.03**, paired CI excludes 0 | < 0.01 or CI includes 0 |
| **S5** | Not one model's quirk | S2, S3 and S4 get the same verdict on both backbones | they differ |

Between the bars is inconclusive, reported with the numbers. S1 is decided once (it uses no
backbone); S2 to S4 per backbone. If fewer than **3** attributes pass G0, S1 to S5 are not decided
and the experiment is reported as a measurement failure.

- **P1n_attr**: museum predicted within each eligible genus from the attributes only (one-hot of
  each passing attribute's consensus value, "unknown" as its own level), logistic regression,
  same cells, folds and seeds as experiment 07's P1_genus.
- **P1n_emb**: the same on the embedding, i.e. experiment 07's P1_genus recomputed as P1n on the
  same cells and photos. Shares bootstrap draws with P1n_attr, so R is paired.
- **P1n_matched**: museum predicted from the embedding inside **matched cells**: (genus, setup
  profile) where the profile is the tuple of all passing attributes' consensus values (photos with
  any "unknown" left out). A matched cell counts if at least 2 museums each have at least **10**
  specimen groups in it. If fewer than **15** matched cells qualify, S3 is "not testable" and I
  report how cleanly the profiles separate museums (that is itself an answer: museums can't be
  compared at equal setup because they never use the same one).
- **S4 A_out gain**: genus probe as in experiment 07's M3, with sample weights in training that
  give every (genus, setup profile) cell the same total weight within its genus, minus the
  unweighted probe. Same LOMO folds, same scored photos, paired bootstrap.

**Reading the outcomes.** S1 and S2 supported, S3 refuted: the museum signal is mostly the setup
I named. S1 supported, S3 supported: the attributes are part of it, but the embedding finds more
at equal setup (unnamed setup such as lighting or camera, or content below genus). S1 refuted: the
named attributes don't tell museums apart and the signal is elsewhere. S4 says whether knowing the
setup helps a probe, which is the practical question.

Why these bars: 0.40 and 0.20 on P1n are 0.20 and 0.10 on experiment 04's P1 scale for two
museums (P1n = 2 x P1 when k = 2), so they're the same bars as before on the scale that works.
R of 0.60 is "most"; under 0.30 is "a minor part". The S4 bars are experiment 06's L2 bars scaled
down: a 0.03 rise in A_out would be the first removal attempt that helped at all. The matched-cell
group minimum is 10, not 20, because matching on profile splits each genus cell several ways;
fixed now, not tuned on counts.

---

## 2. Data

The experiment 07 analysis set as frozen there: 3757 photos, 3728 specimen groups, 47 genera, six
museums (manifest SHA-256 `48ffe854...95cfb1`, embedding hashes in experiment 07 section 9). No new
download. The attribute labels are new data and are frozen and hashed before any probe sees them.

---

## 3. Attributes and annotators

### 3.1 The six attributes (definitions go to every annotator word for word)

| Attribute | Values |
|---|---|
| background | light (white, cream, light grey); dark (black, dark grey); coloured (blue, green or another clearly saturated colour); natural (wood, cloth, rock, tray, foam or any textured surface) |
| scale | yes (ruler, scale bar or scale cube in the photo); no |
| colour_chart | yes (colour or grey card); no |
| label | yes (a paper label, tag or card in the photo; numbers written on the fossil itself don't count); no |
| fill | large (the fossil fills about a quarter of the frame or more); small |
| views | one (one fossil, one view); several (more than one fossil, or the same fossil shown more than once) |

### 3.2 Annotators

All annotators see only anonymised copies: random ids, longest side 768 px, no class, genus,
museum, file name or URL (same blinding as `annotate_consensus.py`). The id to file key is kept
in a file no annotator reads.

- **A: Qwen3-VL-8B** (`0c351dd`), greedy decoding, asked for all six attributes as JSON with the
  definitions above. Unparseable answers count as "unknown" for that attribute.
- **B: zero-shot prompt-probe ensemble, Meta Perception Encoder + SigLIP v1** (same models and
  revisions as the experiment 04 audit). One prompt set per value, value with the highest mean
  ensemble probability wins. SigLIP 2 is left out because it is one of the two backbones probed
  here; DINOv2 isn't a text model.
- **Consensus**: the value where A and B agree; "unknown" where they don't.
- **Reference**: Claude, blind, on a **200-photo sample** stratified by museum (seed 8), with the
  same definitions. Used only for G0, never as a label.

---

## 4. Backbones and probe

DINOv2-large (`47b73ee`) and SigLIP 2 so400m (`e8e4872`), the frozen experiment 07 vectors.
Logistic regression (L2, C = 1.0, balanced class weights), fold seeds 0 to 4, StratifiedGroupKFold
over specimen groups. Everything as in experiment 07 except P1 is normalised.

---

## 5. Statistical analysis plan

- Bootstrap strata: genus and museum for P1n_attr, P1n_emb and R (one shared draw); genus, profile
  and museum for P1n_matched; museum for A_out (one shared draw for weighted and unweighted).
- Kappa and reference agreement are plain point values (G0 is a gate, not an estimate).
- Exploratory, labelled, not part of S1 to S5: which single attribute separates museums best
  (P1n from each passing attribute alone); a weight-permutation control for S4 (the same weights
  shuffled within genus); attribute distribution per museum.
- No pooling over backbones.

---

## 6. Code checks before the real run

On synthetic data, recorded in section 9 before the probe sees real labels:

1. Museum fully determined by one attribute: P1n_attr near 1, R near 1, P1n_matched near 0 (or S3
   not testable when no two museums share a profile).
2. Museum planted as an embedding offset that is independent of the attributes: P1n_attr near 0,
   P1n_matched high.
3. P1n is 0 at chance and 1 at perfect prediction for k = 2 and k = 5.
4. Equal sample weights in S4 reproduce the unweighted probe exactly (gain 0, CI [0, 0]).
5. Consensus is "unknown" wherever A and B differ; kappa matches a hand-worked example.

---

## 7. Threats to validity

| Objection | Answer |
|---|---|
| "AI annotators make mistakes" | G0 drops any attribute that fails the agreement and reference bars; disagreements become "unknown", not a guess |
| "Annotator B is a vision model like the backbones" | It uses PE and SigLIP v1, not the probed SigLIP 2 or DINOv2, and only for six coarse attributes |
| "Six attributes is an arbitrary list" | Yes. S3 is there for exactly that: what is left at equal named setup is what the list misses |
| "Matching on profile leaves few cells" | Feasibility rule fixed in section 1; too few cells is reported as a finding |
| "Claude as reference isn't ground truth" | It is a third blind opinion used only as a gate; a hand-labelled check by me can replace it later and would be logged |
| "Bars picked after experiment 07" | P1n bars are the old P1 bars rescaled for two museums; written before any attribute exists |

---

## 8. Milestones (gates, not dates)

1. [x] Code checks (section 6) pass.
2. [x] Blind copies made, annotators A and B run on all 3757 photos, reference sample done.
3. [x] G0 decided per attribute, labels frozen and hashed.
4. [x] S1 to S5 not decided (G0 failed, measurement failure as section 1 says), results note, `research-integrity-check` run.

---

## 9. Freeze record and amendment log

| Date | What | Why |
|---|---|---|
| 2026-12-04 | Pre-registration written | Before any attribute was annotated |
| 2026-12-04 | **Code checks done** (section 6), `tests/test_setup_probe.py`, synthetic data, 8 genera x 2 museums: (1) museum set by one attribute that the embedding also sees: P1n_attr above 0.95, R above 0.9, S3 not testable (no two museums share a profile); (2) museum as an embedding offset with random attributes: P1n_attr within 0.15 of 0, 16 matched cells, P1n_matched above 0.6; (3) P1n is exactly 1 at perfect prediction and 0 for a constant guess, k = 2 and 5; (4) equal cells give weights of exactly 1 and an S4 gain and CI of exactly 0; (5) consensus is unknown wherever A and B differ, kappa 0.5 on a hand-worked 4-photo example, and the gate drops an attribute under the kappa bar even at full reference agreement. Clarification of check 1: as first written it didn't say the embedding sees the attribute; if it doesn't, P1n_emb is near 0 and R is undefined, which isn't the case the check is about. The test plants the attribute in the embedding. `src/vision/setup_attributes.py`, `src/vision/setup_probe.py`. `annotate_consensus.py` refactored so both use one model loader (`load_probe_model`), behaviour unchanged | Before any attribute exists |
| 2026-12-04 | **Reference annotator made stronger** (section 3.2), before any reference label or annotator output was looked at. The reference is Claude Sonnet, blind, run as **two independent passes** over the 200 sample photos (each pass in four batches of 50, separate sessions that see only `_setup/blind/<id>.jpg` and the definitions, never the key, the other pass or annotators A and B). Where the two passes differ on any attribute, a **third independent pass** labels that photo, and the reference value is the one two passes share; if all three differ, the reference is "unknown" for that attribute and the photo is left out of that attribute's reference agreement (it is neither a hit nor a miss). Pass 1 and 2 agreement and kappa per attribute are reported. `refmerge` command and `majority` added to `src/vision/setup_attributes.py`, `gate` changed to leave reference "unknown" out, test added (69 passed). I didn't use a newer Qwen as the reference: it would share a model family with annotator A, and the reference should be independent of both annotators | Michael asked for the strongest reference we can get; one Claude pass can still slip, two passes with a tiebreak catch most slips and say how reliable the reference itself is |
| 2026-12-04 | **Annotators and reference done.** A (Qwen) and B (PE + SigLIP v1) on all 3757 blind copies, `results/logs/exp08_annotate.log`; Qwen had no unparseable answers. Reference: pass 1 and 2 on 200, 55 photos differed on at least one attribute and went to pass 3; no reference value ended unknown. Pass 1 and 2 kappa: background 0.71, scale 1.00, colour_chart 0.74, label 0.90, fill 0.80, views 0.97. SHA-256: `annot_qwen.csv` `041aaf5c...1d56e`, `annot_clipens.csv` `c87575cc...56e2e`, `annot_reference.csv` `eb2f4515...41ecf` (copy in `results/experiment_08/`) | Freeze before the gate |
| 2026-12-04 | **G0 result: no attribute passes, S1 to S5 not decided** (measurement failure, as section 1 fixes). Kappa(A, B) / reference agreement: background 0.20 / 0.88, scale 0.40 / 1.00, colour_chart 0.01 / 1.00, label 0.25 / 0.71, fill 0.19 / 0.60, views 0.45 / 1.00. Every attribute fails the kappa bar; label and fill also fail the reference bar. `attributes.csv` SHA-256 `d6a91f0c062242e74736f18736651c3b154e85dd52c0e24c7218a3ff2dab7a05`, `results/experiment_08/gate.json`, `results/logs/exp08_gate.log`. The probe (`setup_probe.py`) was not run | Pre-registered stop |
| 2026-12-04 | **Exploratory, after the gate failed**: each annotator alone against the reference (`results/logs/exp08_gate_explore.log`). Qwen agreement / kappa: background 0.70 / 0.43, scale 0.995 / 0.96, colour_chart 0.96 / 0.76, label 0.67 / 0.39, fill 0.56 / 0.26, views 0.96 / 0.92. Ensemble B: 0.57 / 0.31, 0.86 / 0.23, 0.21 / 0.02, 0.61 / 0.24, 0.57 / 0.27, 0.74 / 0.50. Annotator B is the weak link on every attribute; Qwen and the reference agree well on scale, colour_chart and views only. Not used to decide anything here | Says why the gate failed and what a rerun would need |
