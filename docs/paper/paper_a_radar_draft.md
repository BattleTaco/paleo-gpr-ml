# The detector finds the bone and boxes the wrong echo: a controlled study of void-to-fossil transfer in GPR object detection

**Michael Ramirez** (sole author, independent researcher). ORCID 0009-0009-6923-1062. **[TODO: contact email for
the corresponding author.]**

**Draft 1, 2026-12-06.** Built from the plan in `docs/paper/outline.md` (section 2). Every number
here comes from a table or note in this repository, and the source is named next to it. Nothing
in this draft is a new result. Places where I still owe something are marked **[TODO]**.

**Review against the outline and the integrity checklist (2026-12-06).** Every number checked
against T1, T1b, the S table, `transfer_curve_*_a9_geomclust.csv` and note 15 (A7, A8, A9): all
match. Changes in this pass: the abstract now carries the one-group caveat on the column-hit gap
(outline 6.1), section 12 says what the smallest sign-flip p means, the CC BY crop is marked as
changed, an ORCID TODO is added, and every reference has its title. Still open: the
Zenodo DOI and data deposit, and ORCID. (Since closed: data DOI 10.5281/zenodo.24913603, code DOI
10.5281/zenodo.24914376, and ORCID 0009-0009-6923-1062, added 2026-12-06. The two IEEE DOIs were resolved later the same day,
from IEEE Xplore and the Crossref record, and F6 was redrawn from the cached gate runs.)

---

## Abstract

Ground-penetrating radar (GPR) can image buried fossil bone, but there is no labelled fossil GPR
to train a detector on. The labelled data that does exist is voids and utilities, and a void
reflects with the opposite sign to bone that is denser than its host. I tested whether that sign
flip is what breaks transfer. In 800 gprMax B-scans I swept the target's reflection coefficient
from void-like to denser than the host in two hosts, holding geometry fixed, and trained 225
detectors (YOLOv8n and RT-DETR-l, 5-fold cross-validation grouped by geometry, 5 seeds) under a
protocol registered in git before each run, with every later change dated. A void-trained
detector loses 0.10 [0.06, 0.14] AP to a detector trained on dense targets when a detection only
has to hit the target's column, right at the bar I registered (it falls to 0.09 without one of the
16 geometry groups), and 0.76 [0.66, 0.82] when the box has to match at IoU 0.5. A
sign control with equal strength and opposite sign differs by 0.02 [-0.02, 0.06] at column hit.
The loss comes from echo geometry instead: a dense cylinder focuses energy onto its base, and the
detector boxes the base echo. That holds without sign information in the input and with a second
detector family. Under 3D models of two commercial antennas the lens survives and no detector
boxes the top echo alone, though with one antenna the failure shows as a box that is too tall
rather than too deep. On five crops from published
fossil radargrams the detector scored bone no higher than bare host, and none of those bones is
denser than its host, so the dense-bone prediction is untested on field data. I release the
generator, the sweep, the prediction files behind every table and the full amendment log.

---

## 1. Introduction

GPR has found fossil bone in the field. Schettino et al. (2024) mapped a whale skeleton in the Ica
Desert at 400 MHz, and Garilli et al. (2023) imaged theropod bones in limestone at 2 GHz. In both
cases a person read the radargrams. A detector that flagged likely bone in a survey would save
that reading time, but it would need labelled training data, and there is no labelled fossil GPR
set. The closest labelled data is from infrastructure: voids, pipes and intact ground (Mojahid et
al. 2025). So the practical question is whether a detector trained on voids transfers to bone.

There is a physical reason to expect it won't. The reflection coefficient at the top of a target
is r = (sqrt(eps_h) - sqrt(eps_t)) / (sqrt(eps_h) + sqrt(eps_t)), for host permittivity eps_h and
target permittivity eps_t. An air void (eps 1) has r > 0 in any soil. Mineralized bone can be
denser than its host, which makes r < 0, and then the top echo comes back with the opposite sign.
A 1D forward model I ran before any learning showed that flip cleanly (note 08). My hypothesis was
that a void-trained detector keys on the sign, and so fails on dense bone because of it.

Two facts complicate that before any detector is trained. First, fossil bone is not one polarity:
Schettino et al. read their whale bones as porous and lower in permittivity than the sand around
them, so r > 0, the same side as a void. Second, a dense target changes more than its sign. I
found that the strongest echo from a dense cylinder is not its top but its base, because the
cylinder focuses the wave onto its own far side. So I set up the study to separate the two: a
sweep of signed r with geometry held fixed, mirror pairs of equal strength and opposite sign, and
a detection check that does not depend on where the box ends.

Contributions:

1. A controlled benchmark that varies only the target's reflection coefficient, with mirror pairs
   of equal |r| and opposite sign, gated against published physics before any training.
2. A test, registered before the runs, showing that the sign is not what costs a void-trained
   detector its dense targets. Echo geometry is.
3. The mechanism, a lens-focused base echo, shown with a physics baseline, a sign-free input, two
   detector families and two antenna models.
4. A real-data check that came back negative, and a statement of what data would settle it.
5. A worked example of a leak in cross-validation that changed two verdicts (amendment A9), kept
   in the paper rather than hidden.

## 2. Related work

**GPR detection.** CNN detectors have been applied to hyperbolas in B-scans at least since Pham and
Lefèvre (2018), who also mixed gprMax simulations into training, and archaeological prospection has
started to use learned models (Küçükdemirci and Sarris 2022). The studies I found train and test on
the same kind of target. I'm asking
what happens when the target's physics changes between training and use.

**Simulation and transfer.** gprMax (Warren et al. 2016) is the standard FDTD tool for GPR and the
usual source of synthetic training data. Domain randomization (Tobin et al. 2017) and adversarial
domain adaptation (Ganin et al. 2016) are the common answers to a sim-to-real gap. Both assume the
gap is in appearance. Section 8 explains why I dropped the adversarial baseline: here the failure
is box placement on the right target.

**Fossil GPR.** Schettino et al. (2024) and Garilli et al. (2023) are the two published fossil
studies with radargrams clear enough to crop. Neither reports a bone denser than its host, which
turns out to matter (section 9).

**Shortcuts and leakage.** A model can learn a cue that predicts the label in training and fails
elsewhere (Geirhos et al. 2020). Leakage between train and test splits is a known source of wrong
results in ML-based science (Kapoor and Narayanan 2023), and grouped validation is the usual fix
when samples share structure (Roberts et al. 2017). My first folds leaked near-duplicate scenes,
and section 5.4 reports what fixing it changed.

## 3. Physics

### 3.1 Sign and strength

I set the target by its signed reflection coefficient relative to the host, not by an absolute
permittivity: eps_t = eps_h ((1 - r) / (1 + r))^2. That way r = -0.2 means the same contrast in
any host. The sweep is r = +0.30, +0.20, +0.10, +0.05, 0, -0.05, -0.10, -0.20, -0.30, plus an air
void (r = +0.33 in dry sand, +0.49 in limestone). r = 0 is a null target with no contrast. The
mirror pairs r = ±0.10, ±0.20, ±0.30 have equal strength and opposite sign, and they are the
control for polarity (experiment_03, amendment A1).

### 3.2 The lens

For r < 0 the cylinder is optically denser than its surroundings, and it acts as a lens. The
wavefield simulation in `results/figures/showcase/wavefield_lens.gif` shows it: at about 3.8 ns a
dense cylinder (eps 29 in limestone, depth 0.13 m, radius 0.05 m) pulls the pulse into a focus on
its base, while a void spreads it. At 7 ns the dense target is still returning a base echo larger
than its top echo (note 15, "Watching the lens"). In 2D the base echo is 1.7 to 2.2 times the top
echo for dense targets. The top echo still flips sign as predicted. So two things change at r = 0:
the sign of the top echo, and which echo is strongest. A detector could fail on dense bone for
either reason, and the design has to tell them apart.

**[F1]** `results/figures/paper/f1_examples.png`: B-scans across r, the scattered trace at the
apex for a void and for r = -0.3, and the sign curve.

## 4. Simulated data

### 4.1 The sweep

Two hosts, dry sand (eps 4) and limestone (eps 8.4). Limestone is set from the velocities Garilli
et al. (2023) report. Each host has 40 cells: 32 at 800 MHz (depths 0.10, 0.13, 0.16 and 0.20 m
to the centre, radii 0.04 and 0.05 m, four lateral positions) and 8 at 400 MHz. Each cell gets all
10 targets, for 800 B-scans in total (`configs/synthetic_a1_full.yaml`, note 15). The grid is
regular, so every cell can be rebuilt from the config and the pairing across r is exact. A
geometry group is host, depth and radius: 16 groups at 800 MHz, each holding four lateral shifts
of the same scene.

400 MHz is reported and never gated. At that frequency the 8 to 10 cm targets are below the
tuning thickness and the polarity readout breaks down (deviation D1). The paper's claims are at
800 MHz.

### 4.2 The fidelity gate

Before training I required the simulations to reproduce known physics (experiment_03, section
3.2). The gate failed the first time, in three ways that are worth reporting:

- My hyperbola fit missed the velocity by 10 to 17%. A model-free check showed the simulator was
  right and the fit was biased by the air-ground interface, so no velocity from the fit is used in
  any result (D2).
- The + - + triplet I had planned to reproduce from Schettino et al. comes from low-permittivity
  bone on a manganese oxide layer, not from dense bone. That reading is what turned the bone class
  into the r sweep (A1).
- On the full set, four limestone cells failed because a strong late multiple wrapped around in
  the Hilbert envelope and moved the measurement window. Padding the trace fixed the ruler; I
  diffed all 720 rows against the earlier run and only the four broken rows changed sign or
  verdict (note 15, "The full set failed the gate").

After those fixes the gate passed on the full set: signs and mirror-pair ratios at 800 MHz,
kinematics, and an exact 1D comparison.

**Figure 6** (`results/figures/paper/f6_fidelity.png`, drawn by
`src/visualization/plot_f6_fidelity.py` from the cached gate runs). Check 4 of the gate: a 4 cm
bone slab at 30 cm in eps 4.5 sediment at 400 MHz, the Schettino et al. (2024) setting, for three
bone permittivities, alone and on 1 cm of Mn oxide. Solid: gprMax trace minus the empty run.
Dashed: the exact 1D layered response, multiples included, driven by the same run's flat
reflection. Both are scaled by the gprMax peak. The gate is the correlation inside the shaded
6 to 11.5 ns window, r >= 0.90; all six pass (0.961 to 0.990). I set 0.90 after seeing the
numbers, so it is a sanity check with margin. The FDTD peaks run about 1.2 to 1.3 times the 1D
ones because the slab is finite in width; full-width twins bring the ratio to 0.96 to 1.03
(note 17). The spike strings are reports only. For iron-mineralized bone on Mn oxide the
hand-written triplet I started with was wrong: two permittivity increases in a row give - - +
and then the thin Mn layer rings, and the 1D model reads - - + - like the FDTD run (note 15, D3).

## 5. Detectors and protocol

### 5.1 Detectors

YOLOv8n (Ultralytics 8.4.226, 3M parameters) and RT-DETR-l (Zhao et al. 2024, about 32M
parameters, COCO-pretrained), both single class. Training settings are in the configs and are the
same across arms.

### 5.2 Conditions

- **void**: trained on air voids, tested everywhere. This is the transfer arm.
- **rm020**: trained and tested at r = -0.2. This is the ceiling a detector reaches when it has
  seen dense targets.
- **void_flip**: trained on voids with random sign flips of the trace amplitude. This is the cheap
  adaptation (H1c).

Each condition is 5 folds by 5 seeds. With the A5 envelope arm, the A6 label arm and the RT-DETR
arm, that is 225 detectors on the reported folds.

### 5.3 Labels and the column-hit check

Labels are boxes from the top echo through one host-velocity period past the base (A3). A box
that slides down to the base echo fails IoU 0.5 against that label even when the detector found
the target, so the registered rule (A4) also scores a **column hit**: the box contains the apex
column and overlaps the label in time. Every per-r evaluation set also contains the same cells'
null images as negatives, so a detector has to rank its targets above its own firing on empty
ground.

The verdict for each estimate combines the two: **supported** if IoU 0.5 and column hit both meet
the rule, **box-confounded** if only IoU 0.5 does, **hit-only** if only column hit does, and
**not supported** if neither does.

### 5.4 Folds and uncertainty

The first folds grouped by scene. A scene id includes the lateral position, so the same geometry
shifted by 4 cm could sit in training and test: 62 of 64 test cells at 800 MHz had such a twin.
Amendment A9 folds whole geometry groups, and every number in this paper is on those folds. A9
changed two verdicts (H1a from box-confounded to supported, H1c from not supported to hit-only)
and is reported in full in section 10.

Each estimate is a seed mean (over 5 seeds, each pooling its 5 out-of-fold predictions), with a
95% percentile interval from a cluster bootstrap over the 16 geometry groups, 10,000 draws.

### 5.5 Decision rules

Registered in `docs/experiments/experiment_03_transfer.md` before training, with amendments dated
in its section 11:

- **H1a**, the gap exists: AP(rm020-trained) minus AP(void-trained), both on r = -0.2, at least
  0.10 with an interval above 0.
- **H1b**, polarity is the cause: mirror D, the void-trained AP(+|r|) minus AP(-|r|) averaged over
  |r| = 0.1, 0.2, 0.3, at least 0.10 with an interval above 0.
- **H1c**, the gap can be closed: void_flip recovers at least half the H1a gap, interval above 0.
- **H1d**, it holds on real data: rewritten in A8 (section 9).

Primary metric AP at IoU 0.5; secondary, recall at 0.1 false positives per image.

## 6. Results: the gap and the sign control

**[T1]** `results/figures/paper/t1_h1_by_arm.md`. **[F2]** `f2_h1a_by_arm.png`. **[F3]**
`f3_mirror_d_by_arm.png`.

The void-trained detector's AP at IoU 0.5 falls from 0.93 at r = +0.3 to 0.19 to 0.28 at
r = -0.2, depending on the host. Its column-hit AP stays at 0.81 to 0.93 (`transfer_vs_r_*_a9.png`).
It still finds most dense targets. It puts the box in the wrong place.

Main arm, YOLOv8n, 800 MHz (T1):

| | IoU 0.5 | column hit | verdict |
|---|---|---|---|
| H1a gap | 0.759 [0.659, 0.823] | 0.103 [0.058, 0.141] | supported |
| mirror D | 0.597 [0.546, 0.630] | 0.024 [-0.022, 0.061] | box-confounded |

There is a transfer gap at detection level of about 0.1 at column hit, clearly above zero and
right at the bar I set (section 12 shows that one geometry group decides whether it clears 0.10). The sign
control does not account for it. At equal strength, flipping the sign costs 0.02 at column hit,
with an interval that includes zero. At IoU 0.5 the mirror difference is large (0.60), but that
difference is about box placement, which the column hit separates out.

The box diagnostic says where the boxes go. At r = -0.3 the void-trained box starts 0.57 box
heights below the true top in limestone and 0.38 in dry sand (note 15, A9).

## 7. Results: what causes it

Four checks, each registered before it ran, ask whether something other than echo geometry could
explain the box slide.

**Sign-free input (A5).** I rebuilt every image as its envelope, which has no sign at all, and
retrained. H1a at column hit is 0.105 [0.046, 0.149] and mirror D 0.017 [-0.020, 0.051], the same
verdicts as the signed input. The box slides at least as far (top shift at r = -0.3 of 0.62 box
heights in limestone, 0.53 in dry sand). A detector that cannot see polarity fails on dense
targets the same way, so polarity is not what it uses.

**Labels drawn from the target's own velocity (A6).** The A3 box ends above the lens-focused base
echo on a dense target, so perhaps the cliff is my label convention. A6 boxes run past the base
echo predicted from the target's velocity, and I retrained on them. The IoU 0.5 gap stays at 0.70
and mirror D at 0.60: the detector still mislocalizes dense targets with physically correct
labels. But the column-hit H1a falls to 0.042 [0.004, 0.079], under the bar, so H1a becomes
box-confounded on this arm. The detection-level gap depends partly on how the boxes are drawn.
The mislocalization does not.

**Occlusion (exploratory).** For each fold's void-trained detector (seed 0), I zeroed a band of
rows half a period either side of the top echo, or of the base echo, on its own held-out cells.
On dense targets, masking the base hurts more than masking the top in 51 of 64 cells at r = -0.2
(one-sided sign test p = 9e-7) and 31 of 32 limestone cells at r = -0.3 (p = 8e-9). Masking the
top costs nothing (median drop -0.004). The detector's confidence on a dense target comes from the
base echo. This test was not in the registered plan and uses one seed, so I treat it as
supporting evidence only.

**A second detector family (A10).** RT-DETR-l, a transformer with ten times the parameters, gives
H1a at column hit 0.122 [0.069, 0.161] (supported) and mirror D 0.017 [-0.003, 0.038]
(box-confounded), the same verdicts. Its box top shift at r = -0.3 is 0.63 in limestone and 0.34
in dry sand. By the registered rule the finding is architecture-agnostic. RT-DETR fires more on
empty ground (2.98 false positives per null image at confidence 0.25, against 0.25 for YOLOv8n),
which does not enter the AP differences.

**A real antenna model (A7).** The lens could be a property of the 2D line source. Under 3D models
of a GSSI 1.5 GHz-like and a MALA 1.2 GHz-like antenna, the base echo beats the top on every dense
case (base over top 1.36 to 1.77, 8 of 8), the base echo sits within 0.25 periods of the predicted
time (8 of 8), and the top echo flips sign for r < 0 and not for r > 0 (12 of 12). 3D softens the
lens a little (2D gave 1.7 to 2.2); the antenna does not. I also passed 3D antenna B-scans through
the 25 void-trained detectors. Every target scored above its antenna's null (6 of 6). The
registered box-slide prediction held for one antenna of the two (2 of 4 cells): with the MALA-like
antenna most detectors drew one tall box from above the top to past the base. No detector, with
either antenna, boxed the top echo alone.

**Recall at 0.1 false positives per image (secondary metric).** **[T1b]**
`results/figures/paper/t1b_recall_by_arm.md`. This was registered and then not computed until the
final integrity check caught it. It agrees with AP: at column hit H1a is 0.31 [0.07, 0.40] for
YOLOv8n and 0.29 [0.14, 0.41] for RT-DETR-l, mirror D has an interval over zero on every arm, and
with A6 labels the gap is 0.05 [-0.02, 0.16]. The 0.10 bar was set for AP, so T1b carries no
verdicts.

## 8. Results: adaptation

**[F4]** `f4_h1c_recovery.png`.

Flip augmentation recovers 0.56 [0.29, 0.78] of the column-hit gap and makes IoU 0.5 worse
(recovery -0.11 [-0.22, -0.03]). Verdict: hit-only. I do not read that as polarity mattering after
all, since the mirror control says sign alone costs nothing. A likelier reading is that flipped
voids resemble dense targets in other ways, such as a strong late echo. That is a guess and I have
not tested it.

I registered an adversarial domain-adaptation baseline (Ganin et al. 2016) and dropped it before
running it (deviation D5). It aligns feature distributions between domains, and the failure here
is not a feature mismatch: the detector finds the target and places the box on the wrong echo.

## 9. Results: real fossil radargrams

**[F5]** `f5_real_anchor.png`.

After the controlled results, H1d was rewritten (A8, before any figure was cropped) to test what
the study predicts: dense bone (r < 0) should show the box slide, porous bone (r > 0) should not.
Opening the figures settled half of it before any detector ran. Schettino et al. read their whale
bones as porous (r > 0), and Garilli et al. give no polarity or permittivity reading. No published
crop has an author-read r < 0, so the dense-bone prediction is untestable on published data.

Annotations covered most bones. Five usable bone crops remained, each paired with a host-only crop
from the same panel: Schettino Fig. 10 (CC BY 4.0) and four Garilli B-scans with the fitted
overlays masked (Elsevier; reported as scores only, pixels not reproduced). The 25 void-trained
detectors on A9 folds scored bone above host in 2 of 5 pairs (sign test p = 0.81), with bone
scores of 0.004 to 0.09 against 0.89 on their own synthetic voids. A detector trained only on
clean gprMax B-scans does not find bone in processed field figures. That agrees with the one study
I found that measures the gap directly: a YOLOv5 detector trained only on gprMax B-scans scored
mAP@0.5 of 0.031 ± 0.037 on a held-out real site, against 0.357 ± 0.089 for training on real data
(Kang et al. 2025, Table 6; the real test set is 11 images). It means
the controlled findings cannot be checked against field data yet.

## 10. A leak that changed two verdicts

My first folds grouped by scene, and A9 caught that near-twins straddled train and test. Two
questions were registered separately. Did the intervals need widening? Re-bootstrapping the old
predictions on geometry groups widened them (H1a at column hit [0.054, 0.093] to [0.045, 0.105])
and changed no verdict. Did the leak move the estimates? Yes. On geometry-grouped folds H1a at
column hit rose from 0.075 to 0.103 and became supported; mirror D at column hit fell from 0.061 to
0.024 and lost its interval above zero; H1c went from not supported to hit-only. If anything the
leak overstated the sign effect: with a near twin in training, the void-trained detector found
dense targets it had effectively seen.

I kept the A2 results in the record (note 15) and report A9 throughout. Every change to the
protocol, with the commit that registered it and what it changed, is in S3
(`results/figures/paper/s3_amendments.md`). Leakage of this kind is
easy to miss when a scene id looks like a unit and isn't.

## 11. Physics baseline

The physics baseline (Cbase) has no learned parameters: background removal, a Ricker matched
filter, a Hilbert envelope and a diffraction stack at the host velocity. It reads polarity
correctly on 576 of 576 images at 800 MHz. Scored through the same pipeline, a void-gated version
that reports only r > 0 readings gives AP 1.00 for r > 0 and 0.00 for r < 0, a clean step at
r = 0. That step is what H1 predicted for a learned detector. At column hit the learned detector
does not show it (mirror D 0.02); at IoU 0.5 it shows a drop across r = 0, but section 7 traces that
to box placement, not sign. Building Cbase is also how I found the lens: the stack locks onto the base echo for every
r < 0 target, which collapsed its IoU and led to the column-hit rule (A4).

## 12. Small-cluster check on the bootstrap (post hoc)

**[S-table]** `results/figures/paper/s_small_cluster_check.md` (PR #18).

With 16 groups, a percentile bootstrap can under-cover. After all verdicts were in I added a
check, logged before it ran (experiment_03, P1): leave one group out, a group-level sign-flip test
(10,000 random flips, so the smallest p it can report is about 0.0002), and BCa intervals. It cannot change a registered verdict, and it doesn't
change any reading.

Every percentile interval that excludes zero has a sign-flip p of 0.048 or less; every one that
includes zero has p of 0.16 or more. BCa moves no interval across zero; the bootstrap
distributions are skewed, and BCa shifts the intervals slightly up (H1a at column hit [0.069,
0.157] against [0.058, 0.141]), so the percentile intervals were the conservative ones. Mirror D
does not depend on any one group: at IoU 0.5 it stays between 0.58 and 0.70 with any group
dropped, and at column hit it never rises above 0.04.

The one thing the check flags is the size of the detection-level gap. On the main and envelope
arms, H1a at column hit is 0.103 and 0.105, and dropping one group (limestone, 20 cm depth, 5 cm
radius) takes it to 0.093 and 0.087. The gap is clearly above zero (p = 0.0002 and 0.0014), but
whether it clears the 0.10 bar depends on that group. RT-DETR-l stays above the bar with any group
dropped (0.112 to 0.135).

## 13. Discussion

A void-trained detector is better at finding dense targets than its IoU suggests. Its column-hit AP
at r = -0.2 is 0.81 to 0.93 depending on the host, so as a "look here" flag it transfers. What
does not transfer is box placement, and that matters if the box is used to estimate depth or
size: on a dense target it starts about half a box height too deep.

The sign, which I set out to test as the cause, is not what costs the detector. Taking the sign
away (A5) changes nothing, and the mirror pairs differ by 0.02. The cost comes from where the echo
energy sits. A dense cylinder makes its base echo the strongest, and a detector trained on voids
boxes the strongest echo.

Two practical points follow. Labels for dense targets should cover the base echo (A6), which
shrinks the detection gap to 0.04, although the box still sits too deep. And the evaluation should
separate "found the target" from "boxed it correctly", because IoU alone would have reported a
gap of 0.76 and hidden that the target was found.

Closing the real-data question needs raw field data over bone with a known, higher permittivity
than its host, and some real clutter in training. None of the published cases has that.

## 14. Limitations

- **Synthetic data.** Every controlled result is from gprMax. The real anchor is five crops from
  published figures, JPEG-compressed and annotated, and it came back negative.
- **Scope of the sweep.** Two hosts (dry sand and limestone), cylinders only, 800 MHz. Wet sand and
  clay were moved to a later extension in A1. 400 MHz is below the tuning thickness for these
  targets (D1); a thickness sweep is registered and not run.
- **The detection-level gap depends on labels.** With base-echo labels (A6) the column-hit H1a is
  0.04, under the bar. The mislocalization holds under both labelings; the size of the detection
  gap does not.
- **Few independent units.** 16 geometry groups. A post hoc check (section 12) changes no reading,
  but the column-hit gap clears the 0.10 bar only with all 16 groups in.
- **2D.** The main sweep is 2D. A7 checks the lens in 3D with two antenna models, on one geometry.
- **Exploratory pieces.** The occlusion test uses one seed per fold and was not registered.
- **Registration.** Every experiment was registered in a public git repository before it ran, and
  every later change is dated in the amendment log. This is not a third-party registry, and the
  spec was never formally frozen (experiment_03, milestone 1).
- **One author.**

## 15. Statements

**Code availability.** github.com/BattleTaco/paleo-gpr-ml, MIT licence. The version used for this
paper is release v1.0-paper-a, archived on Zenodo as doi:10.5281/zenodo.24914376
(doi:10.5281/zenodo.24914375 always resolves to the latest version).

**Data availability.** The data are archived on Zenodo, doi:10.5281/zenodo.24913603 (version
v1.0-paper-a; doi:10.5281/zenodo.24913602 always resolves to the latest version). The synthetic set
can also be regenerated from the configs. The deposit is packaged by `python scripts/build_zenodo_bundle.py`: the gprMax inputs, manifest, training images and
labels and fold assignment (22 MB), the 225 prediction files behind every table (56 MB), and seed-0
weights for every fold of every reported arm (889 MB), with checksums. The deposit is released under CC BY 4.0
(the model weights also carry the Ultralytics AGPL-3.0 terms). The Schettino et al. (2024) crops are CC BY 4.0 and
shown with attribution. The Garilli et al. (2023) crops are reported as scores only.

**Competing interests.** None. **Funding.** None.

**Use of AI tools.** I used an AI coding assistant (Claude, Anthropic) to write and run analysis
code and to draft notes, pre-registrations and parts of this text, under my direction. I designed
the experiments, set every decision rule before the runs, checked the results and the text, and
take full responsibility for the content.

**Compute.** About 33 hours on one desktop (RTX 5090), most of it CPU FDTD: 21.5 h for the A1
sweep, 6.8 GPU hours of detector training across 400 runs including superseded ones (outline,
section 7.6).

---

## References

- Ganin, Y. et al. 2016. Domain-adversarial training of neural networks. JMLR 17(59), 1 to 35.
- Garilli, V. et al. 2023. Ground penetrating radar to detect dinosaur bones within a Cretaceous
  hard limestone in Sicily. Cretaceous Research 150, 105582. doi:10.1016/j.cretres.2023.105582.
- Geirhos, R. et al. 2020. Shortcut learning in deep neural networks. Nature Machine Intelligence
  2(11), 665 to 673. doi:10.1038/s42256-020-00257-z.
- Jocher, G., Chaurasia, A. and Qiu, J. Ultralytics YOLOv8, software, version 8.4.226.
- Kang, M., Kaji, S., Lee, S.-Y., Kim, T., Ryu, H.-H. and Choi, S. 2025. Shape-aware topological
  representation for pipeline hyperbola detection in GPR data. IEEE Sensors Journal.
  doi:10.1109/JSEN.2025.3642308. arXiv:2506.06311 (numbers from v3, 2026-01-11, Table 6).
- Kapoor, S. and Narayanan, A. 2023. Leakage and the reproducibility crisis in machine-learning-based
  science. Patterns 4(9), 100804. doi:10.1016/j.patter.2023.100804.
- Küçükdemirci, M. and Sarris, A. 2022. GPR data processing and interpretation based on artificial
  intelligence approaches: future perspectives for archaeological prospection. Remote Sensing
  14(14), 3377. doi:10.3390/rs14143377.
- Mojahid, A., El Ouai, D., El Amraoui, K., El-Hami, K. and Aitbenamer, H. 2025. Intelligent
  recognition of subsurface utilities and voids: a ground penetrating radar dataset for deep
  learning applications. Data in Brief 59, 111338. doi:10.1016/j.dib.2025.111338.
- Pham, M.-T. and Lefèvre, S. 2018. Buried object detection from B-scan ground penetrating radar
  data using Faster-RCNN. IGARSS 2018, 6804 to 6807. doi:10.1109/IGARSS.2018.8517683.
- Roberts, D. R. et al. 2017. Cross-validation strategies for data with temporal, spatial,
  hierarchical, or phylogenetic structure. Ecography 40(8), 913 to 929. doi:10.1111/ecog.02881.
- Schettino, A. et al. 2024. Detection of vertebrate skeletons by ground penetrating radars: an
  example from the Ica Desert Fossil-Lagerstätte. Remote Sensing 16(20), 3858.
  doi:10.3390/rs16203858.
- Tobin, J. et al. 2017. Domain randomization for transferring deep neural networks from
  simulation to the real world. IROS 2017, 23 to 30. doi:10.1109/IROS.2017.8202133.
- Warren, C., Giannopoulos, A. and Giannakis, I. 2016. gprMax. Computer Physics Communications 209,
  163 to 170. doi:10.1016/j.cpc.2016.08.020.
- Zhao, Y. et al. 2024. DETRs beat YOLOs on real-time object detection. CVPR 2024, 16965 to 16974.
  arXiv:2304.08069.
