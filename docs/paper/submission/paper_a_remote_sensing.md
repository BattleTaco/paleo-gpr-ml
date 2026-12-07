# The Detector Finds the Bone and Boxes the Wrong Echo: A Controlled Study of Void-to-Fossil Transfer in GPR Object Detection

**Michael Ramirez**

Independent Researcher, Golden Valley, MN 55416, USA; galvis14306@gmail.com;
ORCID 0009-0009-6923-1062

Article type: Article. Submitted to *Remote Sensing*.

---

## Highlights

**What are the main findings?**

- A detector trained on simulated voids still finds most targets that are denser than their host,
  but it boxes their base echo instead of their top.
- At equal reflection strength, flipping the sign of the reflection costs the detector almost
  nothing. A lens-focused base echo explains the loss.

**What are the implications of the main findings?**

- Labels and scoring for dense buried targets should separate finding the target from placing its
  box, or a large mislocalization reads as a missed target.
- Raw field radargrams over bone denser than its host are needed before a void-trained detector
  can be trusted on such bone in a fossil survey.

## Abstract

Ground-penetrating radar (GPR) can image buried fossil bone, but there is no labelled fossil GPR
to train a detector on. The labelled data that does exist is voids and utilities, and a void
reflects with the opposite sign to bone that is denser than its host. I tested whether that sign
flip is what breaks transfer. In 800 B-scans simulated with gprMax, a finite-difference
time-domain (FDTD) solver, I swept the target's reflection coefficient from void-like to denser
than the host in two hosts, holding geometry fixed, and trained 225 detectors (YOLOv8n and
RT-DETR-l, 5-fold cross-validation grouped by geometry, 5 seeds) under a protocol registered in
git before each run, with every later change dated. Scored by average precision (AP), a
void-trained detector loses 0.10 [0.06, 0.14] AP to a detector trained on dense targets when a
detection only has to hit the target's column, right at the bar I registered (it falls to 0.09
without one of the 16 geometry groups), and 0.76 [0.66, 0.82] when the box has to match at an
intersection over union (IoU) of 0.5. A sign control with equal strength and opposite sign differs
by 0.02 [-0.02, 0.06] at column hit. The loss comes from echo geometry instead: a dense cylinder
focuses energy onto its base, and the detector boxes the base echo. That holds without sign
information in the input and with a second detector family. Under 3D models of two commercial
antennas the lens survives and no detector boxes the top echo alone, though with one antenna the
failure shows as a box that is too tall rather than too deep. The base echo also leads for
flattened and irregular dense shapes and matches the exact series solution for a cylinder, but a
scanned fossil vertebra, thin under the antenna, returns a late echo only about as strong as its
top. On five crops from published fossil
radargrams the detector scored bone no higher than bare host, and none of those bones is denser
than its host, so the dense-bone prediction is untested on field data. I release the generator,
the sweep, the prediction files behind every table and the full amendment log.

**Keywords:** ground-penetrating radar; fossil detection; object detection; domain shift;
gprMax; reflection polarity; sim-to-real transfer; pre-registration

---

## 1. Introduction

GPR has found fossil bone in the field. Schettino et al. [1] mapped a whale skeleton in the Ica
Desert at 400 MHz, and Garilli et al. [2] imaged theropod bones in limestone at 2 GHz. In both
cases a person read the radargrams. A detector that flagged likely bone in a survey would save
that reading time, but it would need labelled training data, and there is no labelled fossil GPR
set. The closest labelled data is from infrastructure: voids, pipes and intact ground [3]. So the
practical question is whether a detector trained on voids transfers to bone.

There is a physical reason to expect it won't. The reflection coefficient at the top of a target
is r = (sqrt(eps_h) - sqrt(eps_t)) / (sqrt(eps_h) + sqrt(eps_t)), for host permittivity eps_h and
target permittivity eps_t. An air void (eps 1) has r > 0 in any soil. Mineralized bone can be
denser than its host, which makes r < 0, and then the top echo comes back with the opposite sign.
A 1D forward model I ran before any learning showed that flip cleanly (Note 08). My hypothesis was
that a void-trained detector keys on the sign, and so fails on dense bone because of it.

Two facts complicate that before any detector is trained. First, fossil bone is not one polarity:
Schettino et al. [1] read their whale bones as porous and lower in permittivity than the sand
around them, so r > 0, the same side as a void. Second, a dense target changes more than its sign.
I found that the strongest echo from a dense cylinder is not its top but its base, because the
cylinder focuses the wave onto its own far side. So I set up the study to separate the two: a
sweep of signed r with geometry held fixed, mirror pairs of equal strength and opposite sign, and
a detection check that does not depend on where the box ends.

CNN detectors have been applied to hyperbolas in B-scans at least since Pham and Lefèvre [4], who
also mixed gprMax simulations into training, and archaeological prospection has started to use
learned models [5]. The studies I found train and test on the same kind of target. I'm asking what
happens when the target's physics changes between training and use. gprMax [6] is the standard
FDTD tool for GPR and the usual source of synthetic training data. Domain randomization [7] and
adversarial domain adaptation [8] are the common answers to a sim-to-real gap. Both assume the gap
is in appearance; Section 3.3 explains why I dropped the adversarial baseline. Schettino et al. [1]
and Garilli et al. [2] are the two published fossil studies with radargrams clear enough to crop.
Neither reports a bone denser than its host, which turns out to matter (Section 3.4). Finally, a
model can learn a cue that predicts the label in training and fails elsewhere [9], leakage between
train and test splits is a known source of wrong results in ML-based science [10], and grouped
validation is the usual fix when samples share structure [11]. My first folds leaked
near-duplicate scenes, and Section 3.5 reports what fixing it changed.

The contributions are:

1. A controlled benchmark that varies only the target's reflection coefficient, with mirror pairs
   of equal |r| and opposite sign, gated against published physics before any training.
2. A test, registered before the runs, showing that the sign is not what costs a void-trained
   detector its dense targets. Echo geometry is.
3. The mechanism, a lens-focused base echo, shown with a physics baseline, a sign-free input, two
   detector families, two antenna models, other target shapes and the exact solution for a
   cylinder, and its limit on a scanned fossil bone.
4. A real-data check that came back negative, and a statement of what data would settle it.
5. A worked example of a leak in cross-validation that changed two verdicts (amendment A9), kept
   in the paper rather than hidden.

## 2. Materials and Methods

### 2.1. Reflection Sign and Strength

I set the target by its signed reflection coefficient relative to the host, not by an absolute
permittivity: eps_t = eps_h ((1 - r) / (1 + r))^2. That way r = -0.2 means the same contrast in
any host. The sweep is r = +0.30, +0.20, +0.10, +0.05, 0, -0.05, -0.10, -0.20, -0.30, plus an air
void (r = +0.33 in dry sand, +0.49 in limestone). r = 0 is a null target with no contrast. The
mirror pairs r = ±0.10, ±0.20, ±0.30 have equal strength and opposite sign, and they are the
control for polarity (amendment A1, Table A2).

### 2.2. The Dense-Target Lens

For r < 0 the cylinder is optically denser than its surroundings, and it acts as a lens. A
wavefield simulation (Video S1) shows it: at about 3.8 ns a dense cylinder (eps 29 in limestone,
depth 0.13 m, radius 0.05 m) pulls the pulse into a focus on its base, while a void spreads it. At
7 ns the dense target is still returning a base echo larger than its top echo (Note 15). In 2D the
base echo is 1.7 to 2.2 times the top echo for dense targets, and the exact series solution for a
dielectric cylinder gives the same ratios (A12, Section 3.2). The top echo still flips sign as
predicted. So two things change at r = 0: the sign of the top echo, and which echo is strongest. A
detector could fail on dense bone for either reason, and the design has to tell them apart
(Figure 1).

![Figure 1](../../../results/figures/paper/f1_examples.png)

**Figure 1.** Synthetic B-scans across the signed reflection coefficient r, the scattered trace at
the apex for an air void and for r = -0.3, and the sign of the top echo against r.

### 2.3. Simulated Data

Two hosts, dry sand (eps 4) and limestone (eps 8.4). Limestone is set from the velocities Garilli
et al. [2] report. Each host has 40 cells: 32 at 800 MHz (depths 0.10, 0.13, 0.16 and 0.20 m to
the centre, radii 0.04 and 0.05 m, four lateral positions) and 8 at 400 MHz. Each cell gets all 10
targets, for 800 B-scans in total. The grid is regular, so every cell can be rebuilt from the
configuration file and the pairing across r is exact. A geometry group is host, depth and radius:
16 groups at 800 MHz, each holding four lateral shifts of the same scene.

400 MHz is reported and never gated. At that frequency the 8 to 10 cm targets are below the tuning
thickness and the polarity readout breaks down (deviation D1). The paper's claims are at 800 MHz.
A registered thickness sweep later mapped where that readout fails (Appendix F): over target
thickness from 0.05 to 2 wavelengths inside the target, the frozen rule never called the sign
wrong, and it abstained on 64 of 192 points, mostly the thinnest.

### 2.4. The Fidelity Gate

Before training I required the simulations to reproduce known physics. The gate failed the first
time, in three ways that are worth reporting:

- My hyperbola fit missed the velocity by 10 to 17%. A model-free check showed the simulator was
  right and the fit was biased by the air-ground interface, so no velocity from the fit is used in
  any result (D2).
- The + - + triplet I had planned to reproduce from Schettino et al. [1] comes from
  low-permittivity bone on a manganese oxide layer, not from dense bone. That reading is what
  turned the bone class into the r sweep (A1).
- On the full set, four limestone cells failed because a strong late multiple wrapped around in
  the Hilbert envelope and moved the measurement window. Padding the trace fixed the ruler; I
  diffed all 720 rows against the earlier run and only the four broken rows changed sign or
  verdict (Note 15).

After those fixes the gate passed on the full set: signs and mirror-pair ratios at 800 MHz,
kinematics, and an exact 1D comparison (Figure 2).

![Figure 2](../../../results/figures/paper/f6_fidelity.png)

**Figure 2.** Check 4 of the fidelity gate: a 4 cm bone slab at 30 cm in eps 4.5 sediment at
400 MHz, the setting of Schettino et al. [1], for three bone permittivities, alone and on 1 cm of
Mn oxide. Solid: gprMax trace minus the empty run. Dashed: the exact 1D layered response,
multiples included, driven by the same run's flat reflection. Both are scaled by the gprMax peak.
The gate is the correlation inside the shaded 6 to 11.5 ns window, r ≥ 0.90; all six pass (0.961
to 0.990). I set 0.90 after seeing the numbers, so it is a sanity check with margin. The FDTD peaks
run about 1.2 to 1.3 times the 1D ones because the slab is finite in width; full-width twins bring
the ratio to 0.96 to 1.03 (Note 17). The spike strings are reports only. For iron-mineralized bone
on Mn oxide the hand-written triplet I started with was wrong: two permittivity increases in a row
give - - + and then the thin Mn layer rings, and the 1D model reads - - + - like the FDTD run
(Note 15, D3).

### 2.5. Detectors

YOLOv8n (Ultralytics 8.4.226, 3M parameters) [12] and RT-DETR-l (about 32M parameters,
COCO-pretrained) [13], both single class. Training settings are in the configuration files and
are the same across arms.

### 2.6. Training Conditions

- **void**: trained on air voids, tested everywhere. This is the transfer arm.
- **rm020**: trained and tested at r = -0.2. This is the ceiling a detector reaches when it has
  seen dense targets.
- **void_flip**: trained on voids with random sign flips of the trace amplitude. This is the cheap
  adaptation (H1c).

Each condition is 5 folds by 5 seeds. With the A5 envelope arm, the A6 label arm and the RT-DETR
arm, that is 225 detectors on the reported folds.

### 2.7. Labels and the Column-Hit Check

Labels are boxes from the top echo through one host-velocity period past the base (A3). A box that
slides down to the base echo fails IoU 0.5 against that label even when the detector found the
target, so the registered rule (A4) also scores a **column hit**: the box contains the apex column
and overlaps the label in time. Every per-r evaluation set also contains the same cells' null
images as negatives, so a detector has to rank its targets above its own firing on empty ground.

The verdict for each estimate combines the two: **supported** if IoU 0.5 and column hit both meet
the rule, **box-confounded** if only IoU 0.5 does, **hit-only** if only column hit does, and **not
supported** if neither does.

### 2.8. Folds and Uncertainty

The first folds grouped by scene. A scene id includes the lateral position, so the same geometry
shifted by 4 cm could sit in training and test: 62 of 64 test cells at 800 MHz had such a twin.
Amendment A9 folds whole geometry groups, and every number in this paper is on those folds. A9
changed two verdicts (H1a from box-confounded to supported, H1c from not supported to hit-only) and
is reported in full in Section 3.5.

Each estimate is a seed mean (over 5 seeds, each pooling its 5 out-of-fold predictions), with a
95% percentile interval from a cluster bootstrap over the 16 geometry groups, 10,000 draws.

### 2.9. Pre-Registration and Decision Rules

The protocol, hypotheses and decision rules were registered in a public git repository before
training: https://github.com/BattleTaco/paleo-gpr-ml/blob/v1.0-paper-a/docs/experiments/experiment_03_transfer.md
(archived in [14]). Amendments are dated in its section 11, and Table A2 lists every one with the
commit that registered it. The project notes cited as Note N are in the same archive, under
`docs/notes/`.

- **H1a**, the gap exists: AP(rm020-trained) minus AP(void-trained), both on r = -0.2, at least
  0.10 with an interval above 0.
- **H1b**, polarity is the cause: mirror D, the void-trained AP(+|r|) minus AP(-|r|) averaged over
  |r| = 0.1, 0.2, 0.3, at least 0.10 with an interval above 0.
- **H1c**, the gap can be closed: void_flip recovers at least half the H1a gap, interval above 0.
- **H1d**, it holds on real data: rewritten in A8 (Section 3.4).

Primary metric AP at IoU 0.5; secondary, recall at 0.1 false positives per image.

### 2.10. Software and Use of Generative AI

Simulations used gprMax [6]; detectors used Ultralytics 8.4.226 [12]. The full environment is
frozen in `requirements-5090.lock.txt` in the archived code [14]. I used an AI coding assistant,
Claude Code (Anthropic) with Claude Opus 5.5 (`claude-opus-5-5`), to write and run analysis code and to
draft notes, pre-registrations and parts of this text, under my direction. I designed the
experiments, set every decision rule before the runs, and checked the results and the text.

## 3. Results

### 3.1. The Gap and the Sign Control

The void-trained detector's AP at IoU 0.5 falls from 0.93 at r = +0.3 to 0.19 to 0.28 at r = -0.2,
depending on the host. Its column-hit AP stays at 0.81 to 0.93 (Appendix C, Figures A1 and A2). It still finds
most dense targets. It puts the box in the wrong place.

**Table 1.** Transfer gap (H1a), sign control (mirror D) and recovery (H1c) by arm, at 800 MHz on
geometry-grouped folds. AP differences with 95% cluster-bootstrap intervals over 16 geometry
groups. IoU 0.3 is reported for sensitivity.

| Arm | Estimate | IoU 0.5 | IoU 0.3 | Column hit | Verdict |
|---|---|---|---|---|---|
| YOLOv8n, A3 labels (main) | H1a gap | 0.759 [0.659, 0.823] | 0.281 [0.149, 0.402] | 0.103 [0.058, 0.141] | supported |
| YOLOv8n, A3 labels (main) | mirror D | 0.597 [0.546, 0.630] | 0.250 [0.161, 0.323] | 0.024 [-0.022, 0.061] | box-confounded |
| YOLOv8n, A3 labels (main) | H1c recovery | -0.107 [-0.223, -0.028] | -0.912 [-1.959, -0.442] | 0.555 [0.291, 0.775] | hit-only |
| YOLOv8n, envelope input (A5) | H1a gap | 0.929 [0.871, 0.958] | 0.653 [0.433, 0.774] | 0.105 [0.046, 0.149] | supported |
| YOLOv8n, envelope input (A5) | mirror D | 0.687 [0.629, 0.747] | 0.403 [0.319, 0.459] | 0.017 [-0.020, 0.051] | box-confounded |
| YOLOv8n, physics labels (A6) | H1a gap | 0.697 [0.575, 0.754] | 0.057 [0.011, 0.097] | 0.042 [0.004, 0.079] | box-confounded |
| YOLOv8n, physics labels (A6) | mirror D | 0.600 [0.502, 0.654] | 0.050 [0.000, 0.090] | 0.014 [-0.024, 0.047] | box-confounded |
| RT-DETR-l, A3 labels (A10) | H1a gap | 0.802 [0.681, 0.871] | 0.376 [0.209, 0.520] | 0.122 [0.069, 0.161] | supported |
| RT-DETR-l, A3 labels (A10) | mirror D | 0.617 [0.521, 0.691] | 0.334 [0.241, 0.419] | 0.017 [-0.003, 0.038] | box-confounded |

On the main arm (YOLOv8n, A3 labels) there is a transfer gap at detection level of about 0.1 at
column hit, clearly above zero and right at the bar I set (Section 3.7 shows that one geometry
group decides whether it clears 0.10). The sign control does not account for it. At equal
strength, flipping the sign costs 0.02 at column hit, with an interval that includes zero. At IoU
0.5 the mirror difference is large (0.60), but that difference is about box placement, which the
column hit separates out (Figures 3 and 4).

![Figure 3](../../../results/figures/paper/f2_h1a_by_arm.png)

**Figure 3.** Transfer gap H1a by arm and detector, at IoU 0.5 and at column hit, with 95%
intervals over geometry groups. The solid line is zero and the dashed line the registered
minimum effect, 0.10.

![Figure 4](../../../results/figures/paper/f3_mirror_d_by_arm.png)

**Figure 4.** Sign control (mirror D, equal |r| and opposite sign) by arm and detector. The
column-hit points sit on zero in every arm. The solid line is zero and the dashed line the
registered minimum effect, 0.10.

The box diagnostic says where the boxes go. At r = -0.3 the void-trained box starts 0.57 box
heights below the true top in limestone and 0.38 in dry sand (Note 15).

### 3.2. What Causes It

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
box-confounded on this arm. The detection-level gap depends partly on how the boxes are drawn. The
mislocalization does not.

**Occlusion (exploratory).** For each fold's void-trained detector (seed 0), I zeroed a band of
rows half a period either side of the top echo, or of the base echo, on its own held-out cells. On
dense targets, masking the base hurts more than masking the top in 51 of 64 cells at r = -0.2
(one-sided sign test p = 9e-7) and 31 of 32 limestone cells at r = -0.3 (p = 8e-9). Masking the
top costs nothing (median drop -0.004). The detector's confidence on a dense target comes from the
base echo. This test was not in the registered plan and uses one seed, so I treat it as supporting
evidence only.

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
either antenna, boxed the top echo alone (Appendix D, Figures A3 and A4).

**Other shapes (A11).** A circle is the shape most likely to focus. In the 2D setup, with every
target 10 cm thick through its top, the base echo beats the top in all four dense cases for flat
ellipses at 2:1 (1.22 to 1.41) and 4:1 (1.04 to 1.63), an upright 1:2 ellipse, and three irregular
blobs drawn from fixed seeds (1.20 to 2.39). A flat slab, the registered control, gives 0.72 to 0.73,
so the readout does report no lens when there is none (Video S2).

**The exact solution (A12).** A dielectric cylinder under a line source has an exact Bessel and
Hankel series solution. In a full space, gprMax's scattered traces match it with a correlation of
at least 0.9998, and gprMax's base over top is within 0.3% of the exact value in every dense case
(exact 1.36 to 1.77); at the 2 mm grid of the main sweep it is within 0.4% (Appendix E, Figure A5).
The lens is physics, not a solver artifact.

**A real fossil bone (A13).** I buried the Smithsonian's CC0 scan of a mosasaur vertebra (USNM
V18254) [17], voxelised at 1 mm, 13 cm deep under the GSSI-like antenna and the 3D dipole, in both hosts
and two orientations. The registered prediction failed: the base echo beat the top in 2 of 8
antenna cases (0.24 to 1.33), against a bar of 7. Under the antenna this bone is only 3.5 cm thick,
and its strong late echo comes from the thicker body around that line, 0.3 to 1 period later than
the base time the rule predicts, so the registered window often missed it. Read post hoc, the
largest late echo is 0.76 to 1.35 times the top. The top echo still flips sign in all 16 cases. So
for this bone the late echo is about as strong as the top, not clearly stronger (Appendix E,
Figures A6 and A7, Video S3).

**Recall at 0.1 false positives per image (secondary metric).** This was registered and then not
computed until the final integrity check caught it. It agrees with AP (Table 2): at column hit H1a
is 0.31 [0.07, 0.40] for YOLOv8n and 0.29 [0.14, 0.41] for RT-DETR-l, mirror D has an interval over
zero on every arm, and with A6 labels the gap is 0.05 [-0.02, 0.16]. The 0.10 bar was set for AP,
so Table 2 carries no verdicts.

**Table 2.** The same estimates as Table 1 in recall at 0.1 false positives per image, the
registered secondary metric. Reported as readings only.

| Arm | Estimate | IoU 0.5 | IoU 0.3 | Column hit |
|---|---|---|---|---|
| YOLOv8n, A3 labels (main) | H1a gap | 0.969 [0.916, 1.000] | 0.619 [0.328, 0.762] | 0.309 [0.072, 0.400] |
| YOLOv8n, A3 labels (main) | mirror D | 0.679 [0.526, 0.791] | 0.449 [0.202, 0.519] | 0.201 [-0.049, 0.220] |
| YOLOv8n, A3 labels (main) | H1c recovery | -0.013 [-0.060, 0.013] | -0.308 [-1.103, -0.104] | 0.747 [-0.127, 0.886] |
| YOLOv8n, envelope input (A5) | H1a gap | 1.000 [1.000, 1.000] | 0.891 [0.609, 0.978] | 0.228 [0.075, 0.334] |
| YOLOv8n, envelope input (A5) | mirror D | 0.622 [0.494, 0.729] | 0.447 [0.312, 0.531] | 0.060 [-0.076, 0.112] |
| YOLOv8n, physics labels (A6) | H1a gap | 0.847 [0.753, 0.947] | 0.059 [-0.012, 0.200] | 0.053 [-0.022, 0.162] |
| YOLOv8n, physics labels (A6) | mirror D | 0.706 [0.612, 0.777] | 0.068 [-0.017, 0.160] | 0.029 [-0.062, 0.091] |
| RT-DETR-l, A3 labels (A10) | H1a gap | 0.872 [0.781, 0.963] | 0.569 [0.325, 0.756] | 0.294 [0.137, 0.406] |
| RT-DETR-l, A3 labels (A10) | mirror D | 0.509 [0.417, 0.694] | 0.300 [0.193, 0.468] | 0.023 [-0.036, 0.103] |

### 3.3. Adaptation

Flip augmentation recovers 0.56 [0.29, 0.78] of the column-hit gap and makes IoU 0.5 worse
(recovery -0.11 [-0.22, -0.03]) (Figure 5). Verdict: hit-only. I do not read that as polarity
mattering after all, since the mirror control says sign alone costs nothing. A likelier reading is
that flipped voids resemble dense targets in other ways, such as a strong late echo. That is a
guess and I have not tested it.

![Figure 5](../../../results/figures/paper/f4_h1c_recovery.png)

**Figure 5.** Share of the H1a gap recovered by training on sign-flipped voids (H1c), main arm, at
IoU 0.5 and at column hit, with 95% intervals over geometry groups. 1 closes the gap, 0 does
nothing and below 0 makes it worse.

I registered an adversarial domain-adaptation baseline [8] and dropped it before running it
(deviation D5). It aligns feature distributions between domains, and the failure here is not a
feature mismatch: the detector finds the target and places the box on the wrong echo.

### 3.4. Real Fossil Radargrams

After the controlled results, H1d was rewritten (A8, before any figure was cropped) to test what
the study predicts: dense bone (r < 0) should show the box slide, porous bone (r > 0) should not.
Opening the figures settled half of it before any detector ran. Schettino et al. [1] read their
whale bones as porous (r > 0), and Garilli et al. [2] give no polarity or permittivity reading. No
published crop has an author-read r < 0, so the dense-bone prediction is untestable on published
data.

Annotations covered most bones. Five usable bone crops remained, each paired with a host-only crop
from the same panel: Schettino et al. [1] Figure 10 (CC BY 4.0) and four Garilli et al. [2] B-scans
with the fitted overlays masked (Elsevier; reported as scores only, pixels not reproduced). The 25
void-trained detectors on A9 folds scored bone above host in 2 of 5 pairs (sign test p = 0.81),
with bone scores of 0.004 to 0.09 against 0.89 on their own synthetic voids (Figure 6). A detector
trained only on clean gprMax B-scans does not find bone in processed field figures. That agrees
with the one study I found that measures the gap directly: a YOLOv5 detector trained only on gprMax
B-scans scored mAP@0.5 of 0.031 ± 0.037 on a held-out real site, against 0.357 ± 0.089 for
training on real data ([15], Table 6; the real test set is 11 images). It means the controlled
findings cannot be checked against field data yet.

![Figure 6](../../../results/figures/paper/f5_real_anchor.png)

**Figure 6.** Scores of the 25 void-trained detectors on bone crops and paired host-only crops
from published fossil radargrams. The Schettino et al. [1] crop is shown with attribution under CC
BY 4.0, cropped and rescaled. The Garilli et al. [2] crops are reported as scores only.

### 3.5. A Leak That Changed Two Verdicts

My first folds grouped by scene, and A9 caught that near-twins straddled train and test. Two
questions were registered separately. Did the intervals need widening? Re-bootstrapping the old
predictions on geometry groups widened them (H1a at column hit [0.054, 0.093] to [0.045, 0.105])
and changed no verdict. Did the leak move the estimates? Yes. On geometry-grouped folds H1a at
column hit rose from 0.075 to 0.103 and became supported; mirror D at column hit fell from 0.061 to
0.024 and lost its interval above zero; H1c went from not supported to hit-only. If anything the
leak overstated the sign effect: with a near twin in training, the void-trained detector found
dense targets it had effectively seen.

I kept the A2 results in the record (Note 15) and report A9 throughout. Every change to the
protocol, with the commit that registered it and what it changed, is in Table A2. Leakage of this
kind is easy to miss when a scene id looks like a unit and isn't.

### 3.6. Physics Baseline

The physics baseline (Cbase) has no learned parameters: background removal, a Ricker matched
filter, a Hilbert envelope and a diffraction stack at the host velocity. It reads polarity
correctly on 576 of 576 images at 800 MHz. Scored through the same pipeline, a void-gated version
that reports only r > 0 readings gives AP 1.00 for r > 0 and 0.00 for r < 0, a clean step at
r = 0. That step is what H1 predicted for a learned detector. At column hit the learned detector
does not show it (mirror D 0.02); at IoU 0.5 it shows a drop across r = 0, but Section 3.2 traces
that to box placement, not sign. Building Cbase is also how I found the lens: the stack locks onto
the base echo for every r < 0 target, which collapsed its IoU and led to the column-hit rule (A4).

### 3.7. Small-Cluster Check on the Bootstrap (Post Hoc)

With 16 groups, a percentile bootstrap can under-cover. After all verdicts were in I added a
check, logged before it ran (experiment 03, P1): leave one group out, a group-level sign-flip test
(10,000 random flips, so the smallest p it can report is about 0.0002), and bias-corrected and
accelerated (BCa) intervals (Appendix A, Table A1). It cannot change a registered verdict, and it doesn't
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

## 4. Discussion

A void-trained detector is better at finding dense targets than its IoU suggests. Its column-hit AP
at r = -0.2 is 0.81 to 0.93 depending on the host, so as a "look here" flag it transfers. What does
not transfer is box placement, and that matters if the box is used to estimate depth or size: on a
dense target it starts about half a box height too deep.

The sign, which I set out to test as the cause, is not what costs the detector. Taking the sign
away (A5) changes nothing, and the mirror pairs differ by 0.02. The cost comes from where the echo
energy sits. A dense cylinder makes its base echo the strongest, and a detector trained on voids
boxes the strongest echo. That holds for rounded targets of other shapes (A11), but the one
scanned fossil bone I tested gave a late echo only about as strong as its top (A13), so how often
real dense bone produces a dominant base echo is open.

Two practical points follow. Labels for dense targets should cover the base echo (A6), which
shrinks the detection gap to 0.04, although the box still sits too deep. And the evaluation should
separate "found the target" from "boxed it correctly", because IoU alone would have reported a gap
of 0.76 and hidden that the target was found.

Closing the real-data question needs raw field data over bone with a known, higher permittivity
than its host, and some real clutter in training. None of the published cases has that.

### 4.1. Limitations

- **Synthetic data.** Every controlled result is from gprMax. The real anchor is five crops from
  published figures, JPEG-compressed and annotated, and it came back negative.
- **Scope of the sweep.** Two hosts (dry sand and limestone), cylinders, 800 MHz. Wet sand and
  clay were moved to a later extension in A1. A11 adds ellipses, irregular blobs and a slab in 2D,
  and A13 one scanned vertebra in 3D, where the registered lens prediction failed. 400 MHz is below
  the tuning thickness for these targets (D1); the thickness sweep (Appendix F) finds the polarity
  rule abstains there rather than calling the sign wrong.
- **The detection-level gap depends on labels.** With base-echo labels (A6) the column-hit H1a is
  0.04, under the bar. The mislocalization holds under both labelings; the size of the detection
  gap does not.
- **Few independent units.** 16 geometry groups. A post hoc check (Section 3.7) changes no reading,
  but the column-hit gap clears the 0.10 bar only with all 16 groups in.
- **2D.** The main sweep is 2D. A7 checks the lens in 3D with two antenna models on one cylinder,
  and A13 on one scanned bone with its interior filled uniformly.
- **Exploratory pieces.** The occlusion test uses one seed per fold and was not registered.
- **Registration.** Every experiment was registered in a public git repository before it ran, and
  every later change is dated in the amendment log. This is not a third-party registry, and the
  specification was never formally frozen.
- **One author.**

## 5. Conclusions

In a controlled gprMax sweep, a detector trained on voids loses its dense targets to box placement,
not to reflection sign. Mirror pairs of equal strength and opposite sign differ by 0.02 AP at
column hit, a sign-free input gives the same verdicts, and a second detector family agrees. The
loss follows a lens-focused base echo that survives in 3D antenna models, holds for flattened and
irregular rounded shapes, and matches the exact solution for a cylinder. In the one scanned fossil
bone I simulated, the late echo was about as strong as the top rather than clearly stronger. Whether
the same happens over real bone denser than its host is untested in the field, because no
published radargram has such a case.

---

## Supplementary Materials

The following supporting information is archived with the code [14]:

- **Video S1:** Wavefield of a pulse meeting a dense cylinder and an air void, showing the lens
  (`results/figures/showcase/wavefield_lens.gif`).
- **Video S2:** The same dense target as a circle, a flat 4:1 ellipse, an irregular blob and a flat
  slab, side by side (A11; `results/figures/showcase/wavefield_shapes.gif`).
- **Video S3:** A pulse meeting the scanned fossil vertebra, void-filled and dense, in 3D (A13;
  `results/figures/showcase/wavefield_vertebra.gif`).
- **Notes:** The project notes cited as Note N (`docs/notes/`).

## Author Contributions

Conceptualization, M.R.; methodology, M.R.; software, M.R.; validation, M.R.; formal analysis,
M.R.; investigation, M.R.; data curation, M.R.; writing, original draft preparation, M.R.;
writing, review and editing, M.R.; visualization, M.R.; project administration, M.R. The author
has read and agreed to the published version of the manuscript.

## Funding

This research received no external funding.

## Institutional Review Board Statement

Not applicable.

## Informed Consent Statement

Not applicable.

## Data Availability Statement

The original data presented in the study are openly available in Zenodo at
https://doi.org/10.5281/zenodo.24913603 (version v1.0-paper-a) [16]: the gprMax inputs, manifest,
training images, labels and fold assignment, the 225 prediction files behind every table, and
seed-0 weights for every fold of every reported arm, with checksums, under CC BY 4.0 (the model
weights also carry the Ultralytics AGPL-3.0 terms). The code is openly available at
https://github.com/BattleTaco/paleo-gpr-ml under the MIT licence, archived as release v1.0-paper-a
at https://doi.org/10.5281/zenodo.24914376 [14]. The synthetic set can also be regenerated from the
configuration files. The crop from Schettino et al. [1] is CC BY 4.0 and shown with attribution;
the crops from Garilli et al. [2] are reported as scores only. The code and results for the
thickness sweep and amendments A11 to A13 are in the same repository. The vertebra mesh used in A13
is the Smithsonian 3D Digitization program's scan of USNM V18254, released under CC0 [17].

## Acknowledgments

During the preparation of this study, the author used Claude Code (Anthropic)
with Claude Opus 5.5 (`claude-opus-5-5`) for the purposes of writing and running analysis code and drafting notes,
pre-registrations and parts of the text. The author has reviewed and edited the output and takes
full responsibility for the content of this publication.

## Conflicts of Interest

The author declares no conflicts of interest.

## Abbreviations

| | |
|---|---|
| AP | average precision |
| BCa | bias-corrected and accelerated (bootstrap interval) |
| FDTD | finite-difference time-domain |
| GPR | ground-penetrating radar |
| IoU | intersection over union |

## Appendix A. Small-Cluster Check on the Bootstrap

Section 3.7 summarises this check. Table A1 gives every estimate it covers: H1a and mirror D on
each A9 arm, at IoU 0.5 and at column hit. The check was added after all verdicts were in and was
logged before it ran (experiment 03, P1); it cannot change a registered verdict.

**Table A1.** Small-cluster check for H1a and mirror D on every arm (800 MHz, A9 folds, 16
geometry groups). Point estimate; percentile and bias-corrected and accelerated (BCa) 95%
intervals from 10,000 group-bootstrap draws; the range of the estimate with any one group left
out; the p value of a group-level sign-flip test with 10,000 random flips (smallest reportable p
about 0.0002); and whether any of these changes the reading.

| arm | estimate | metric | point | percentile 95% | BCa 95% | drop one group, range | sign-flip p | reading changes? |
|---|---|---|---|---|---|---|---|---|
| YOLOv8n, A3 labels (main) | H1a | IoU 0.5 | 0.759 | [0.659, 0.823] | [0.694, 0.854] | 0.735 to 0.771 | 0.0002 | no |
| YOLOv8n, A3 labels (main) | H1a | column hit | 0.103 | [0.058, 0.141] | [0.069, 0.157] | 0.093 to 0.110 | 0.0002 | one group drop takes it under 0.10 |
| YOLOv8n, A3 labels (main) | mirror D | IoU 0.5 | 0.597 | [0.546, 0.630] | [0.563, 0.645] | 0.588 to 0.606 | 0.0002 | no |
| YOLOv8n, A3 labels (main) | mirror D | column hit | 0.024 | [-0.022, 0.061] | [-0.022, 0.061] | 0.014 to 0.037 | 0.3219 | no |
| YOLOv8n, envelope input (A5) | H1a | IoU 0.5 | 0.929 | [0.871, 0.958] | [0.890, 0.967] | 0.919 to 0.936 | 0.0002 | no |
| YOLOv8n, envelope input (A5) | H1a | column hit | 0.105 | [0.046, 0.149] | [0.063, 0.167] | 0.087 to 0.117 | 0.0014 | one group drop takes it under 0.10 |
| YOLOv8n, envelope input (A5) | mirror D | IoU 0.5 | 0.687 | [0.629, 0.747] | [0.628, 0.746] | 0.673 to 0.702 | 0.0002 | no |
| YOLOv8n, envelope input (A5) | mirror D | column hit | 0.017 | [-0.020, 0.051] | [-0.014, 0.056] | 0.010 to 0.027 | 0.4587 | no |
| YOLOv8n, physics labels (A6) | H1a | IoU 0.5 | 0.697 | [0.575, 0.754] | [0.622, 0.776] | 0.679 to 0.721 | 0.0002 | no |
| YOLOv8n, physics labels (A6) | H1a | column hit | 0.042 | [0.004, 0.079] | [0.012, 0.098] | 0.022 to 0.048 | 0.0480 | no |
| YOLOv8n, physics labels (A6) | mirror D | IoU 0.5 | 0.600 | [0.502, 0.654] | [0.533, 0.674] | 0.578 to 0.626 | 0.0002 | no |
| YOLOv8n, physics labels (A6) | mirror D | column hit | 0.014 | [-0.024, 0.047] | [-0.017, 0.055] | -0.001 to 0.025 | 0.5615 | no |
| RT-DETR-l, A3 labels (A10) | H1a | IoU 0.5 | 0.802 | [0.681, 0.871] | [0.721, 0.897] | 0.778 to 0.827 | 0.0002 | no |
| RT-DETR-l, A3 labels (A10) | H1a | column hit | 0.122 | [0.069, 0.161] | [0.084, 0.178] | 0.112 to 0.135 | 0.0002 | no |
| RT-DETR-l, A3 labels (A10) | mirror D | IoU 0.5 | 0.617 | [0.521, 0.691] | [0.537, 0.705] | 0.595 to 0.637 | 0.0002 | no |
| RT-DETR-l, A3 labels (A10) | mirror D | column hit | 0.017 | [-0.003, 0.038] | [-0.002, 0.039] | 0.012 to 0.022 | 0.1633 | no |

## Appendix B. Changes to the Registered Protocol

Table A2 lists every change to the experiment 03 protocol in the order it was made. The full text
of each entry is in section 11 of the pre-registration (archived in [14]). The commit is the first
one that contains the entry, so its timestamp is when the change was fixed in the public
repository; "Written before" says which data existed at that point. Every entry that changed how a
result is computed was committed before the data it governs existed, except two: the recall entry,
which adds a registered metric that had been left out, and P1, which is post hoc by label.

**Table A2.** Changes to the experiment 03 protocol: the amendments A1 to A13, deviations D1 to
D5, the thickness sweep, the late recall metric and the post hoc check P1, with the registering commit, what data
existed when each was written, and its effect on the reported verdicts.

| ID | Registered (commit, date) | Written before | What changed | Effect on reported verdicts |
|---|---|---|---|---|
| A1 | 67690c5, 2026-12-03 | the full synthetic set | The bone class becomes a sweep of signed r relative to the host, with mirror pairs ±0.1, ±0.2, ±0.3 as the sign control. Prompted by Schettino et al.'s bone being low-eps | Defines H1a, H1b and H1d as reported |
| D1 to D3 | 45772f2, 2026-12-03 | the full synthetic set | 400 MHz reported but not gated (tuning regime); hyperbola velocity reported as biased, kinematics gated on a full-space control; Schettino check against an exact 1D prediction | 400 MHz out of every claim |
| A2 | 3d02006, 2026-12-04 | any training | Grouped 5-fold CV over scene cells, 5 seeds | Replaced by A9 |
| A3 | c923d9a, 2026-12-04 | any training | Label boxes fixed (top echo through one host period past the base); IoU 0.3 reported for sensitivity | Label convention for the main arms |
| A4 | 9521983, 2026-12-04 | any training | Column-hit check that must agree with IoU 0.5; null images as negatives in every set; the four verdict categories | Defines "box-confounded" and "hit-only" |
| D4 | 9d91ac0, 2026-12-04 | any training | Hilbert wrap-around bug in the gate readout fixed; all 720 rows diffed, only the 4 broken rows changed | Gate passes on the full set |
| A5 | fa696b2, 2026-12-04 | any envelope image | Sign-free envelope input arm | Same verdicts as the signed input |
| A6 | f4ad71f, 2026-12-04 | any physics label | Labels drawn from the target's own velocity, detectors retrained | H1a at column hit falls to 0.04 (box-confounded) on this arm |
| A7 | e6a556b, 2026-12-04 | any antenna run | 3D GSSI-like and MALA-like antenna models | Lens holds 8 of 8; box slide 2 of 4 cells |
| A8 | 4d13096, 2026-12-05 | any crop | H1d rewritten to test the controlled predictions on published radargrams | Detection not supported; dense half untestable |
| A9 | 8a2d639, 2026-12-05 | any retraining | Folds and bootstrap grouped by geometry (16 groups) after a leak check | H1a to supported, H1c to hit-only; A9 is the reported protocol |
| A10 | 8a2d639, 2026-12-05 | any RT-DETR run | Second detector family, RT-DETR-l | Same verdicts as YOLOv8n |
| D5 | 8a2d639, 2026-12-05 | any DA run | Adversarial domain-adaptation baseline (C3c) dropped | None; reason in the entry |
| Recall | 6f27234, 2026-12-06 | (computed late) | The registered secondary metric, recall at 0.1 FP per image, had not been computed; added as T1b | None; T1b carries no verdicts |
| Sweep | 3691399, 2026-12-04 | any sweep model | Thickness sweep of the frozen polarity rule over h / lambda_in 0.05 to 2, separate registration | D1 explained: no wrong call outside the predicted band; 64 of 192 abstain |
| A11 | 21b2755, 2026-12-07 | any shape model | Lens check on ellipses, blobs and a slab control (2D) | Lens holds for every rounded shape; slab shows none |
| A12 | 748e591, 2026-12-07 | any full-space run | gprMax against the exact series solution for a cylinder | Agreement within 0.3%; lens in the exact solution |
| A13 | 2dea56d, 2026-12-07 | any bone model | A scanned fossil vertebra in 3D; top depth corrected in 961161a before any run | Lens prediction fails, 2 of 8 |
| P1 | 5461c1b, 2026-12-06 | the P1 run | Post hoc small-cluster check (leave one group out, sign-flip test, BCa) | None by design; flags that the column-hit H1a clears 0.10 only with all 16 groups |

## Appendix C. Void-Trained AP Against Signed r

Figures A1 and A2 show the curve behind Section 3.1: the void-trained detector's AP at every
target strength and sign, at IoU 0.5 and at column hit. The 400 MHz panels are the tuning regime,
reported but not gated (deviation D1); Appendix F maps where the polarity readout fails.

![Figure A1](../../../results/figures/transfer_vs_r_iou05_a9.png)

**Figure A1.** AP at IoU 0.5 of the void-trained YOLOv8n against the signed reflection coefficient
r (r > 0 is the void side), on the A9 folds, for both hosts at 800 MHz (left) and 400 MHz (right).
Points are the AP over 5 folds and 5 seeds; the shaded band is a 95% bootstrap interval over
scene cells. The dotted line marks r = 0.

![Figure A2](../../../results/figures/transfer_vs_r_hit_a9.png)

**Figure A2.** The same as Figure A1 at column hit. The detector still finds most dense targets
(r < 0) while its AP at IoU 0.5 falls.

## Appendix D. The Lens and the Box Under 3D Antenna Models

Section 3.2 summarises the antenna check (amendment A7). Figure A3 shows the lens in the raw
traces and Figure A4 shows where the void-trained detectors put their boxes, both in the limestone
host.

![Figure A3](../../../results/figures/a7_antenna_ascans_limestone.png)

**Figure A3.** Scattered A-scans over the target apex (target minus empty ground), limestone host,
for a GSSI 1.5 GHz-like antenna, a MALA 1.2 GHz-like antenna and a 3D dipole at 1.5 GHz as the
control (columns), from the void (r = +0.49) to the bone-like target (r = -0.3) (rows). Traces in
a column share one scale. Dashed lines mark the top and base echo times predicted from the
void-calibrated antenna delay, and "base/top" is the ratio of the two echo amplitudes. For both
dense targets the base echo is the stronger, and the top echo has the opposite sign to the void's.

![Figure A4](../../../results/figures/a7_antenna_bscans_limestone.png)

**Figure A4.** B-scans from the two antenna models (rows) for the void and the two dense targets
(columns), limestone host, with the boxes the 25 void-trained YOLOv8n detectors drew. Each orange
bar beside an image is one detector's highest-confidence box containing the apex column, drawn
as its time span; dashed lines are the predicted top and base echo times. With the MALA-like
antenna most detectors draw one tall box from above the top echo to past the base. No detector
boxes the top echo alone.

## Appendix E. The Lens Against the Exact Solution and on a Real Bone

Section 3.2 summarises amendments A11 to A13. Figure A5 compares gprMax with the exact series
solution, Figure A6 shows the scanned vertebra as the simulation sees it, and Figure A7 shows
B-scans over it.

![Figure A5](../../../results/figures/paper/s_a12_exact_cylinder.png)

**Figure A5.** Scattered field at the receiver for a cylinder of radius 0.05 m in a full space,
gprMax at 1 mm (black) over the exact Bessel and Hankel series (grey), for a void and the two
dense targets in both hosts. Both use gprMax's own Ricker samples. The curves overlap in every
panel; for the dense targets the later, larger pulse is the base echo.

![Figure A6](../../../results/figures/showcase/a13_bone_scene.png)

**Figure A6.** The mosasaur vertebra USNM V18254 (Smithsonian 3D, CC0) as 1 mm cells, buried 13 cm
deep under the antenna footprint in the gprMax model of amendment A13.

![Figure A7](../../../results/figures/a13_bscan.png)

**Figure A7.** B-scans over the vertebra in limestone with the GSSI-like 1.5 GHz antenna, 32 traces
at 12 mm along the bone's long axis (3D gprMax, 1 mm cells). Left: the dense bone as recorded,
with the direct wave at the top. Middle and right: the void-filled and dense bone (r = -0.30) with
the empty-ground scan subtracted, on one grey scale. The bar marks where the bone lies under the
line. The void gives one hyperbola. The dense bone gives a top hyperbola of the opposite polarity
and a second hyperbola 1.65 ns later from the thicker body of the bone, 1.3 times the top's envelope
at the apex, followed by ringing inside the bone. Reported only; no check reads this figure.

## Appendix F. Where the Polarity Readout Fails: Thickness Sweep

Deviation D1 put 400 MHz out of every claim because the polarity readout failed there. A separate
registration fixed the rule, the criterion and a predicted failure band before any model ran: no
wrong sign call outside h / lambda_in = 1/8 to 1/2, where top and base echoes overlap. Two hosts,
r = ±0.1 and ±0.2, 400 and 800 MHz and 12 thicknesses from 0.05 to 2 gave 192 points. The rule made
no wrong call anywhere: 128 points decided, all correct, and 64 abstained, from the thinnest targets
up to 0.52 (Figure A8). The one known wrong call, the point that failed in D1, lies inside the
predicted band. A grid check at half or double the cell size changed no call.

![Figure A8](../../../results/figures/thickness_sweep_fractions.png)

**Figure A8.** Fraction of the 16 points at each thickness (both hosts, both frequencies, four r)
where the frozen polarity rule decides, is correct, and is wrong, against target thickness over the
wavelength inside the target. The shaded band is the registered prediction for where the rule could
fail.

## References

1. Schettino, A.; et al. Detection of Vertebrate Skeletons by Ground Penetrating Radars: An
   Example from the Ica Desert Fossil-Lagerstätte. *Remote Sens.* **2024**, *16*, 3858.
   https://doi.org/10.3390/rs16203858.
2. Garilli, V.; et al. Ground Penetrating Radar to Detect Dinosaur Bones within a Cretaceous Hard
   Limestone in Sicily. *Cretac. Res.* **2023**, *150*, 105582.
   https://doi.org/10.1016/j.cretres.2023.105582.
3. Mojahid, A.; El Ouai, D.; El Amraoui, K.; El-Hami, K.; Aitbenamer, H. Intelligent Recognition of
   Subsurface Utilities and Voids: A Ground Penetrating Radar Dataset for Deep Learning
   Applications. *Data Brief* **2025**, *59*, 111338. https://doi.org/10.1016/j.dib.2025.111338.
4. Pham, M.-T.; Lefèvre, S. Buried Object Detection from B-Scan Ground Penetrating Radar Data Using
   Faster-RCNN. In Proceedings of the IGARSS 2018, Valencia, Spain, 22 to 27 July 2018;
   pp. 6804-6807. https://doi.org/10.1109/IGARSS.2018.8517683.
5. Küçükdemirci, M.; Sarris, A. GPR Data Processing and Interpretation Based on Artificial
   Intelligence Approaches: Future Perspectives for Archaeological Prospection. *Remote Sens.*
   **2022**, *14*, 3377. https://doi.org/10.3390/rs14143377.
6. Warren, C.; Giannopoulos, A.; Giannakis, I. gprMax: Open Source Software to Simulate
   Electromagnetic Wave Propagation for Ground Penetrating Radar. *Comput. Phys. Commun.* **2016**,
   *209*, 163-170. https://doi.org/10.1016/j.cpc.2016.08.020.
7. Tobin, J.; et al. Domain Randomization for Transferring Deep Neural Networks from Simulation to
   the Real World. In Proceedings of the IROS 2017, Vancouver, BC, Canada, 24 to 28 September 2017;
   pp. 23-30. https://doi.org/10.1109/IROS.2017.8202133.
8. Ganin, Y.; et al. Domain-Adversarial Training of Neural Networks. *J. Mach. Learn. Res.*
   **2016**, *17*, 1-35.
9. Geirhos, R.; et al. Shortcut Learning in Deep Neural Networks. *Nat. Mach. Intell.* **2020**,
   *2*, 665-673. https://doi.org/10.1038/s42256-020-00257-z.
10. Kapoor, S.; Narayanan, A. Leakage and the Reproducibility Crisis in Machine-Learning-Based
    Science. *Patterns* **2023**, *4*, 100804. https://doi.org/10.1016/j.patter.2023.100804.
11. Roberts, D.R.; et al. Cross-Validation Strategies for Data with Temporal, Spatial,
    Hierarchical, or Phylogenetic Structure. *Ecography* **2017**, *40*, 913-929.
    https://doi.org/10.1111/ecog.02881.
12. Jocher, G.; Chaurasia, A.; Qiu, J. Ultralytics YOLOv8, version 8.4.226. Software. Available
    online: https://github.com/ultralytics/ultralytics (accessed on 7 December 2026).
13. Zhao, Y.; et al. DETRs Beat YOLOs on Real-Time Object Detection. In Proceedings of the CVPR
    2024, Seattle, WA, USA, 16 to 22 June 2024; pp. 16965-16974.
14. Ramirez, M. paleo-gpr-ml, release v1.0-paper-a. Zenodo, 2026.
    https://doi.org/10.5281/zenodo.24914376.
15. Kang, M.; Kaji, S.; Lee, S.-Y.; Kim, T.; Ryu, H.-H.; Choi, S. Shape-Aware Topological
    Representation for Pipeline Hyperbola Detection in GPR Data. *IEEE Sens. J.* **2025**.
    https://doi.org/10.1109/JSEN.2025.3642308. Numbers from arXiv:2506.06311v3, Table 6.
16. Ramirez, M. Synthetic GPR sweep, prediction files and detector weights for "The detector
    finds the bone and boxes the wrong echo", version v1.0-paper-a. Zenodo, 2026.
    https://doi.org/10.5281/zenodo.24913603.
17. Smithsonian Institution. *Plioplatecarpus primaevus* Russell, 1967: B: Vertebra (USNM V18254),
    3D model, CC0. Smithsonian 3D Digitization. Available online:
    https://3d.si.edu/object/3d/plioplatecarpus-primaevus-russell-1967-b-vertebra:c336a44b-01f3-4e23-bef9-1033fc1bbb4f
    (accessed on 7 December 2026).
