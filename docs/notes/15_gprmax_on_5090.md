# gprMax on the 5090, the first simulated B-scans, and the fidelity check

**Date**: 2026-12-03
**Code**: `src/data/run_gprmax_models.py` (batch runner + merge + timing log),
`src/data/check_gprmax_fidelity.py` (fidelity check), `src/data/process_gprmax_output.py`
(now reads gprMax 4 `.h5` output), `tests/test_check_gprmax_fidelity.py`
**Figures**: `results/figures/gprmax_fidelity_<scene>.png` (8 scene cells),
`results/figures/gprmax_fidelity_schettino_triplet.png`
**Tables**: `results/tables/gprmax_fidelity.csv`, `results/tables/gprmax_fidelity_summary.json`
**Feeds**: experiment_03 milestones 2 and 3, figure F6.

---

## Short version

- gprMax runs on the 5090. GPU output matches the CPU solver to about 6e-6 relative error.
- For my current 2D models the CPU is faster than the GPU, by about 4x per B-scan, because the
  grid is tiny and kernel launch overhead dominates. The GPU only pays off on much bigger grids
  (numbers below).
- All 32 pilot models are simulated, merged, and converted to images plus YOLO labels.
- **The fidelity gate did not pass as written.** At 800 MHz the physics looks right: bone is
  polarity-inverted against void in all 4 cells and the anti_bone control matches bone's
  amplitude (ratio 0.94 to 1.00). At 400 MHz the 10 cm target is too small compared to the
  wavelength and the polarity readout breaks down in 2 of 4 cells. My hyperbola fit also misses
  the velocity by 10 to 17%, though a model-free check shows the simulator's velocity is right
  and the fit is what's biased.
- **The bigger finding came from rereading Schettino.** The + - + triplet I planned to reproduce
  comes from *low*-permittivity porous bone sitting on a manganese oxide layer, not from an
  isolated eps 7-12 bone. My synthetic set assumes fossil bone is the high-eps case. That
  assumption needs to be revisited before I scale anything up. Details in "What Schettino actually
  says" below.

## 1. Getting gprMax installed

The runbook (note 12) said to build gprMax from source and add pycuda for the GPU. On this box
that path is blocked:

- No C compiler (no Visual Studio Build Tools) and no CUDA toolkit (no `nvcc`). I'm not an admin
  in this session, so I can't install either.
- pycuda only ships as source on PyPI (`pycuda-2026.1.tar.gz`), so it needs both MSVC and the
  CUDA toolkit to build, and at runtime it compiles kernels with `nvcc`, which again needs MSVC.

Two things changed since June that made this easy anyway:

1. **gprMax 4.0.2 is on PyPI with prebuilt wheels**, including `cp313-win_amd64`. No source build,
   no compiler. It installs straight into the repo `.venv` (Python 3.13.6), so I didn't need a
   separate env. The install only added packages (Cython, numpy-stl, humanize, terminaltables,
   pyopencl, pytools), nothing in the existing env changed version.
2. **gprMax 4 has an OpenCL backend.** NVIDIA's driver ships OpenCL (`OpenCL.dll`), and pyopencl
   has Windows wheels. OpenCL compiles kernels inside the driver, so no `nvcc` and no MSVC.
   pyopencl sees `NVIDIA CUDA / OpenCL 3.0 CUDA 13.5.78 / RTX 5090, 170 compute units`.

```
.venv/Scripts/python -m pip install "gprMax[opencl]==4.0.2"
python -m gprMax model.in -opencl          # GPU
python -m gprMax model.in                  # CPU (OpenMP)
```

I added the pin to `requirements-cuda.txt`. If I ever want the CUDA backend (`-gpu`), the route
is: install VS 2022 Build Tools (C++ workload) and the CUDA 13 toolkit as admin, then
`pip install "gprMax[cuda]"`. I don't think it's worth it for now, for the reason in section 3.

Things that changed in gprMax 4 that bit me or will bite the notebook:

- Output files are `.h5`, not `.out`. Same layout inside (`rxs/rx1/Ez`, attrs `dt`).
- The merge tool moved to `gprMax.toolboxes.Utilities.outputfiles_merge` (the notebook still
  calls `tools.outputfiles_merge`). I call `merge_files()` from Python in the runner.
- My `.in` files work unchanged.
- The `#geometry_view` line in every model gets written once per trace, so 96 copies of the same
  file per B-scan. The runner strips it unless I pass `--keep-geometry`.

## 2. Running the pilot

```
python -m src.data.generate_gprmax_models --config configs/synthetic_controlled.yaml
python -m src.data.run_gprmax_models --backend cpu --workers 6 --threads 4
python -m src.data.run_gprmax_models --backend opencl --workers 2 --only dry_sand_d010_f0800 \
    --out-dir data/processed/synthetic/controlled_gpu
python -m src.data.check_gprmax_fidelity
python -m src.data.process_gprmax_output
```

32 models (2 hosts x 2 depths x 2 freqs x 4 target types), 96 traces each, all returned 0 and
merged. Per-B-scan wall time is logged in `run_log.csv` next to the outputs.

**GPU vs CPU agreement.** I ran the `dry_sand_d010_f0800` cell (all four target types) on the GPU
as well and compared it with the CPU run. Max relative difference is 5e-6 on the raw B-scans and
6e-5 on the scattered field (target minus null). Both are single precision, so that's rounding.
On a single A-scan the correlation between the two was 0.99999999999. The OpenCL path gives the
same physics as the CPU solver.

## 3. Timing, and why the GPU loses on my current models

| setup | per B-scan (96 traces) |
|---|---|
| CPU, 1 model at a time, 16 threads | 42 s |
| CPU, 1 model, 4 threads | about the same per trace as 16 threads |
| **CPU, 6 models at once x 4 threads** | **85 s each, 16.1 s effective** (32 models in 514 s) |
| GPU (OpenCL), 1 model at a time | 159 s |
| GPU, 2 models at once | 366 to 376 s each, ~185 s effective |

The pilot grid is 250 x 170 cells (2D, 2 mm). Each time step is about 42k cells, which is nothing
for a 5090. A GPU step costs about 0.6 ms, almost all of it kernel launches and Python overhead,
while the CPU does a step in about 0.15 ms. Running two GPU jobs at once didn't help either.
`--geometry-fixed` made no difference.

To see where the GPU starts to win I timed one A-scan at bigger grid sizes:

| model | cells | time steps | CPU, 16 threads | GPU (OpenCL) | GPU speedup | GPU vs CPU max rel diff |
|---|---|---|---|---|---|---|
| pilot 2D (0.50 x 0.34 m, 2 mm) | 42.5k | 2545 | 0.39 s | 1.51 s | 0.26x | 3.9e-6 |
| bigger 2D (1.0 x 1.64 m, 2 mm) | 410k | 5301 | 3.06 s | 2.73 s | 1.1x | 3.6e-6 |
| fine 2D (1.0 x 1.64 m, 1 mm) | 1.64M | 10601 | 22.6 s | 5.38 s | 4.2x | 7.9e-6 |
| small 3D (0.50 x 0.34 x 0.20 m, 2 mm) | 4.25M | 3117 | 36.7 s | 3.34 s | 11x | 2.8e-4 |

The GPU sits at about 0.5 ms per step from 42k all the way to 1.6M cells, so it's overhead-bound
until the grid is past a million cells or so. The crossover for 2D is somewhere around 0.4M cells.
Running 6 CPU models at once on the bigger 2D grid gave 2.46 s per A-scan effective (6 in 14.8 s),
only a bit better than 16 threads on one model, because at that size the CPU is memory-bound.
The 3D model also agrees between GPU and CPU (2.8e-4, single precision over more steps).

So for the 2D controlled set the plan is CPU, many models in parallel. The GPU is for 3D or very
fine grids.

## 4. The fidelity check

### How I set it up

Every scene has a `null` twin with identical geometry and target eps equal to the host. So
`target - null` is the field scattered by the target alone, with the direct wave cancelled
exactly. That's the cleanest thing the paired design gives me, and every check runs on it.

The thresholds below were written into the script before I saw any fitted numbers. They are my
own working version of "report the match" in experiment_03 section 3.2. The pre-registration
doesn't give numbers, so these are not part of it.

1. **Polarity**: anti_bone must read positive and bone negative, relative to void, in every cell.
   Void is the anchor because air in sand or limestone has r > 0 for sure. Readout is the
   correlation of the first arrival at the apex trace with void's, at the best lag within a
   quarter period.
2. **Control magnitude**: anti_bone / bone top-reflection envelope in [0.8, 1.25].
3. **Hyperbola**: pick the first arrival in every trace, fit the buried-cylinder travel time
   (x0, center depth zc, velocity v, wavelet delay). Pass if v is within 5% of c / sqrt(eps_host),
   zc within 1 cm, x0 within 4 mm.
4. **Schettino triplet**: see the next section.

**A readout bug I hit and fixed, logged so I don't repeat it.** My first version compared each
target's first lobe to a reference pulse from a flat interface (host over air), and the fit
worked in seconds. Both were wrong. The flat interface pulse has a different phase from a curved
target's diffraction in 2D, so the "first lobe" landed on side lobes and polarity came out
random across cells. The fit in seconds had residuals around 1e-9, so the optimizer stopped at
its starting guess (every fit returned exactly 0.8 x the true velocity and 15 cm depth). The
figures made both obvious. I switched to the void anchor and to metres plus nanoseconds. The
thresholds did not change. The flat-interface pair is still in there as a sign check (host over
air vs host over eps 9 correlate at -1.000 in all 8 cells).

### Results (all 8 cells)

| cell | bone vs void | anti_bone vs void | anti/bone amp | void/bone amp (theory) |
|---|---|---|---|---|
| dry_sand d10 400 MHz | **+0.78** | +1.00 | **0.80** | 1.07 (1.67) |
| dry_sand d10 800 MHz | -0.98 | +0.98 | 0.94 | 1.57 (1.67) |
| dry_sand d20 400 MHz | -0.73 | +1.00 | **0.66** | 0.87 (1.67) |
| dry_sand d20 800 MHz | -0.97 | +0.97 | 1.00 | 1.69 (1.67) |
| limestone d10 400 MHz | **+0.85** | +0.99 | 1.11 | 3.11 (4.16) |
| limestone d10 800 MHz | -0.98 | +0.97 | 0.96 | 3.86 (4.16) |
| limestone d20 400 MHz | -0.75 | +0.99 | 1.01 | 2.80 (4.16) |
| limestone d20 800 MHz | -0.98 | +0.97 | 0.98 | 4.09 (4.16) |

(d10 and d20 are the target center depths, 10 and 20 cm. The 0.80 in the first row is 0.795, just
under the threshold.)

**800 MHz: passes.** Bone is inverted against void at about -0.98 in all four cells, anti_bone
agrees with void at about +0.97, and the control is magnitude-matched within 6%. The void/bone
amplitude ratio also lands close to the reflection coefficient ratio (1.57 to 1.69 against 1.67
in sand, 3.86 to 4.09 against 4.16 in limestone), so the scattered amplitudes follow the 1D
physics from note 08.

**400 MHz: fails.** In sand a 10 cm diameter target is about a quarter of a 400 MHz wavelength
(37 cm). The top and bottom reflections overlap into one long composite pulse (you can see it in
`gprmax_fidelity_dry_sand_d010_f0400.png`, where bone's scattered field is a 4-lobe packet). The
leading lobe still looks inverted by eye, but the first-arrival pulse as a whole correlates
*positively* with void in the two shallow cells. The control's amplitude match also slips (0.66
and 0.80). This is the thin-bed tuning problem from note 08, now showing up in 2D. For H1 it
matters: at 400 MHz, on targets this size, polarity is not a clean isolated feature the way it is
at 800 MHz.

**Hyperbola: fails on my own thresholds, but the simulator is fine.** The apex position is exact
(x0 = 0.2500 m in every fit). The fitted velocity is 10 to 17% high in every cell, for void, bone
and anti_bone alike, and one fit (dry_sand d20 800 bone) jumped onto the bottom reflection. Since
the bias doesn't care about the target, I checked the simulator velocity a way that doesn't
depend on the fit: the apex arrival time shift between the 10 cm and 20 cm scenes (same
everything else) gives v directly as 0.2 m / dt. That comes out within -2.1% to +3.2% of the
true host velocity in all 12 comparisons, most within 1.5%. So the wave speed in the model is
right, and the bias comes from my limb picking (the pulse shape changes with angle when the
antenna sits on the ground surface, so an envelope pick drifts along the limb). The Sicily
paper's velocities (9.77 to 11.20 cm/ns from hyperbola fitting) would carry the same kind of
method bias, so I won't read much into comparing to them until the picker is better.

Side note on the Sicily numbers: 9.77 to 11.20 cm/ns means eps of about 7.2 to 9.4 for their
limestone. My config used limestone eps 6 (12.2 cm/ns), faster than anything they measured.
**Fixed 2026-12-03 under A1:** limestone is now 8.4 (their most-reported velocity, 10.37 cm/ns).
If their fits read high the way mine do, true eps would be higher still.

### What Schettino actually says (the important part)

> **Citation fix, 2026-12-03.** Everywhere in this repo, this paper was "Peredo et al. 2024"
> until today. It's Schettino, Ghezzi, Collareta, Pierantoni, Tassi & Di Celma (2024), *Remote
> Sensing* 16(20), 3858, doi:10.3390/rs16203858. The research sweep caught it and I checked it
> against Crossref and the title page of our own PDF, where the name Peredo doesn't appear. I
> renamed it in 27 files, code included (`SCHETTINO_VARIANTS`, `schettino_scenes`, the
> `schettino_pass` keys and `gprmax_fidelity_schettino_triplet.png`). Two caveats from the same
> sweep apply to the values below: their gypsum eps 2.37 is probably an optical-frequency value
> (about 6.5 at 750 MHz), which would make air, not gypsum, the reason their bone reads low, and
> their hematite ~19 is uncited (one measurement gives 12-15 at 3 GHz). Neither changes A1, which
> sets its points by r. But "about Peredo's hematite" in experiment_03 is now "about the hematite
> value Schettino quotes, uncited".

I went back to the Schettino et al. (2024) PDF to see exactly what the triplet is, so I could match
it. It isn't what my reading note says.

- Their convention: a positive spike is a velocity increase (eps going down), a negative spike is
  a velocity decrease (eps going up).
- At the whale site (P4A) "the fossil bones appear as high-velocity intervals", which means low
  eps. They put it down to air and gypsum in the pores and cavities of very porous whale bone.
  Fluorapatite itself is eps 9-10, but the bone as a whole ends up low.
- The + - + triplet is bone **plus its envelope**: + at the bone top, then a merged - from the
  bone's lower face and the top of a thin Mn-oxide layer (eps 60-70) under the bones, then +.
- They also point out the opposite case: bone mineralized with iron oxides (goethite, hematite,
  eps about 19) shows up as a low-velocity, high-eps structure, as at Dinosaur Ridge.

So "bone eps 7-12, negative top, + - + triplet" in my reading note and in notes 03, 08 and 09 mixes
up two different things. The triplet is a low-eps bone signature. And whether real fossil bone
reads high or low eps depends on diagenesis: what filled the pores, and whether iron got in.

I simulated it to check (400 MHz, eps 4.5 sediment, a 4 cm bone slab at 30 cm, single A-scan,
deconvolved with the simulator's own flat-interface pulse, same sign convention as Schettino):

| scene | strong spikes in time order |
|---|---|
| porous bone, eps 2.2 | + - + |
| porous bone eps 2.2 on 1 cm Mn oxide (eps 65) | + - + |
| bone eps 9 | - + - |
| bone eps 9 on the same Mn layer | - + - |

The low-eps bone gives Schettino's + - + and the eps 9 bone gives the mirror image. At 400 MHz a
4 cm slab is a thin bed (top and bottom are 0.4 ns apart, the pulse period is 2.5 ns), so the
deconvolution can't pull separate spikes out and what I'm reading is the thin-bed waveform. The
Mn layer doesn't change the sign pattern at this resolution, it just strengthens and shifts the
later lobes. So I can say the simulator reproduces the *sign sequence* Schettino reports when the
bone is low eps. I can't say it resolves their individual spikes.

### Gate verdict

**Not passed.** gprMax runs and the core physics is right where the scene is resolvable (800
MHz). But by the rule I set myself in experiment_03, sims that fail the check don't get used, and
three things fail:

1. 400 MHz polarity and control magnitude on 10 cm targets (tuning).
2. My hyperbola velocity readout (method bias, the simulator itself checks out).
3. The Schettino comparison as written. The published triplet belongs to low-eps bone, which is the
   opposite of my `bone` class.

Item 3 isn't a simulator problem. It's a problem with the premise. H1 says fossil bone is
high-eps and so polarity-inverted against voids. Schettino's own site is a case where the bone is
low-eps and would have **void-like** polarity. That doesn't kill H1, but it changes what H1 is
about: "polarity breaks transfer when the bone is iron-mineralized or otherwise high-eps, and
not when it is porous and air-filled." That's arguably a more interesting paper, and the
anti_bone control already sits on the porous side. But it's a change to a pre-registered
hypothesis, so I need to write it up as a dated amendment myself, not slide it in.

## 5. What it would take to finish milestone 3 (the full controlled set)

Experiment_03 asks for about 75 scenes per target type x 4 types, paired. Sizes at the measured
CPU throughput (6 models x 4 threads, 16.1 s effective per pilot-size B-scan):

| set | geometry | traces per B-scan | B-scans | backend | estimated time |
|---|---|---|---|---|---|
| A. full grid at the pilot geometry | 0.50 x 0.34 m, 2 mm, 4 mm steps | 96 | 300 | CPU, 6 x 4 threads | about 80 min (measured rate) |
| B. deeper scenes (targets to ~1.2 m, as in `synthetic_data_plan.md`) | 1.0 x 1.64 m, 2 mm, 1 cm steps | 89 | 300 | CPU (6 x 4) and GPU at the same time | about 10 h (CPU alone ~18 h, GPU alone ~20 h) |
| C. 2 GHz cross-frequency subset (Sicily regime) | 0.50 x 0.34 m, 1 mm, 2 mm steps | 191 | 80 | CPU and GPU together | about 3 to 6 h (estimate, not measured) |

Rows A and B come from measured per-trace times. Row B uses 2.46 s per trace for CPU and 2.73 s
for GPU, combined. Row C is scaled from the benchmark (4x the cells and 2x the steps of the
pilot), so treat it as a rough number. 300 B-scans = 75 paired cells x 4 target types, as in
experiment_03 section 3.2. The 1 cm trace step in row B is fine for 400 MHz and 800 MHz in these
hosts (under a quarter wavelength), but I'd keep 4 mm for anything at 2 GHz.

Nothing here is more than a night or two of compute. Compute is not the blocker. The blockers are
the decisions below.

## Decisions I need to make before scaling

1. **Amend H1 and the fidelity criterion for the Schettino finding** (dated entry in experiment_03
   and note 09). Options: (a) keep `bone` as the iron-mineralized high-eps case and add a
   `porous_bone` class at eps 2-3, (b) sweep bone eps across the host value so polarity becomes a
   continuous variable. I lean (b), since it turns the anti_bone control into a full sweep.
   **Decided 2026-12-03: (b) with named points.** Written up as amendment A1 in experiment_03
   (sections 1, 2, 3.2 and the new section 11 log) and note 09. See the section below.
2. **400 MHz with 10 cm targets.** Either make targets bigger at 400 MHz (Schettino's whale bones are
   tens of cm), or keep 400 MHz explicitly as the tuning-regime condition and report it that way.
   I don't want it silently mixed in with the clean cells.
   **Decided 2026-12-03 (D1): kept as the tuning-regime condition, reported, never gated.**
3. **Hyperbola readout.** Replace limb picking with something that doesn't drift with angle
   (cross-correlation against the apex pulse, or a migration-focus velocity scan, which is closer
   to what the Sicily paper did with Kirchhoff migration).
   **Done, then decided 2026-12-03 (D2): check 3b gates kinematics.** See the D1 to D3 section.
4. **Citation fix (done 2026-12-03).** The Sicily paper's first author is V. Garilli (Cretaceous
   Research 150, 105582), and nobody named Catanzariti is on the author list. I'd been citing it
   as "Catanzariti et al. 2023" in 17 files (notes, experiment_03, the reading note,
   `papers/sources.md`, the literature matrix, two source files, a test comment, the integrity
   skill, and the repo memory snapshot). All now say Garilli, and the reading note and
   `sources.md` have the full citation with the DOI.
5. **Second citation fix (done 2026-12-03).** The Ica whale paper is Schettino et al. 2024, not
   "Peredo et al." See the box at the top of "What Schettino actually says".

## Integrity check (research-integrity-check, run on this note's claims)

I'm not claiming the gate passed. I ran the checklist on what I *do* claim here.

| item | verdict | evidence |
|---|---|---|
| 1. Pre-registered | PASS, with a logged deviation | The gate is in experiment_03 section 3.2. The numeric thresholds are mine, written in the script before any fit, and they didn't change after the readout fix (section 4 says so). Milestone notes in experiment_03 are dated, nothing amended. |
| 2. Controlled | PASS | Diffed the `.in` files that actually ran: bone vs anti_bone and void vs null differ only in the target `#material` line. GPU vs CPU used identical inputs. |
| 3. Leak-free | N/A | No training. |
| 4. Uncertainty | PASS for the language | FDTD is deterministic, so no seeds. Claims are per cell ("4 of 4 cells at 800 MHz"), no generalization past the 8 cells. The Schettino comparison is labelled sign-sequence only, not spike-resolved. |
| 5. Physics-grounded | FAIL, which is the finding | The gate didn't pass. Nothing is used for training. Sources: Schettino et al. 2024 (Remote Sens. 16, 3858), Garilli et al. 2023 (Cretaceous Research 150, 105582). |
| 6. Scoped | PASS | Simulator-fidelity statements only. The H1 implication is written as a proposed amendment, not a result. |
| 7. Reproducible | PASS, one caveat | Commands are in section 2, config is versioned, run logs sit next to the outputs, new readout code has 5 tests (suite 39/39). Caveat: the env is the repo `.venv` (note 13), not the `paleo-gpr-ml` conda env named in experiment_03 section 8. |
| 8. Logged | PASS | This note, plus experiment_03 milestones and next_steps_todo. |
| 9. Honest about negatives | PASS | Gate failure, the 400 MHz failure, the biased fit, and my own readout bug are all stated up front. |
| 10. Voice | PASS | Checked for em/en dashes, "--", and the ban-list words. |

## Amendment A1 (2026-12-03): what I picked and the integrity check on it

I went with option (b): the bone target is a sweep of the signed reflection coefficient r
relative to each host's own eps, r = +0.30, +0.20, +0.10, +0.05, 0, -0.05, -0.10, -0.20, -0.30,
plus void. Named points: porous bone at r = +0.20, null at 0, mineralized bone at r = -0.20. That's
10 values per host, run in dry sand (4) and limestone (8.4) over 40 paired geometry cells per host,
so 800 B-scans and about 3.6 h on the CPU at pilot geometry. The full rules are in experiment_03
section 1, and the values table is in 3.2.

**Same-day revision.** My first A1 (commit 67690c5) used absolute anchors: porous 2.5,
fluorapatite 9, iron 15, with limestone still at 6. Then I checked the limestone value in the
Garilli et al. (2023) PDF. It has no permittivity, only hyperbola velocities of 9.77 to 11.20
cm/ns (p. 9), which give eps 7.2 to 9.4. I took 8.4 from the most-reported one (10.37 cm/ns). The
caveat: my picker reads velocities 10 to 17% high, and if theirs does too, true eps is higher
still. At 8.4, fluorapatite bone (9) has r = -0.017 in limestone, basically a null with an
ambiguous sign, and iron bone at 15 only gets r = -0.14. Absolute anchors meant different things
in different hosts, so I moved to r. Mineralized bone at r = -0.20 is eps 18.9 in limestone, about
where Schettino puts hematite (~19). Their goethite (13-14) would be r = -0.12 there. Nothing had
been simulated under the first draft.

Running the checklist on the draft caught two things, and I fixed both before committing:

- **Leakage across sweep values.** All 10 values share the same geometry cells. If I split per
  value, a void-trained detector could be scored on bone in a geometry it had already learned as a
  void. A1 now says the split is by geometry cell, with all 10 values of a cell on the same side.
- **A biased pair in the H1b rule.** In my first draft the pooled mirror-pair difference included
  void vs mirror-void. Void is the training domain, so its + side would inflate D. Void now has
  no mirror at all, and the primary rule pools the r = ±0.10, ±0.20 and ±0.30 pairs (3 per host,
  6 total).

I re-ran the checklist on the revision. The new risk is a host-dependent anchor: "mineralized
bone" is eps 9 in sand and 18.9 in limestone, so H1a pools two physically different targets. I
think that's the right call, since what H1 is about is the sign and size of r, and I report H1a
per host as well as pooled. It's stated in 3.2 so a reader can disagree.

| item | verdict | evidence |
|---|---|---|
| 1. Pre-registered | PASS | Dated A1 entry in experiment_03 section 11 with the reason (the Schettino reread), plus the same-day revision (the Garilli check) with the first draft described. Original text kept and marked superseded. Made before any detector training or any A1 simulation. Thresholds, metrics, seeds and CIs unchanged. |
| 2. Controlled | PASS | Only target eps varies within a geometry cell. Mirror pairs keep \|r\| matched by construction. |
| 3. Leak-free | PASS after fix | Split by geometry cell across all 10 values (added after this check). |
| 4. Uncertainty | PASS | One primary H1b rule. The shape fit is secondary and its reading was fixed before any data. H1d still a sign test plus descriptive results. |
| 5. Physics-grounded | PASS for the design, the gate is still open | Points are set by r per host. Limestone 8.4 is derived from Garilli's velocities, with the bias caveat stated. The physical eps of each point is checked against Schettino (porous Ica bone, fluorapatite 9-10, goethite 13-14, hematite ~19). The fidelity gate must be re-run, with porous bone at 2.5 in Schettino's own eps 4.5 setting. |
| 6. Scoped | PASS | Still a domain-shift claim. The cut to 2 hosts is stated, and wet sand and clay are an extension. |
| 7. Reproducible | PARTIAL | Values come from a closed-form r, all in the 3.2 table. Config limestone fixed to 8.4. `generate_gprmax_models.py` doesn't do sweeps yet. That's the next code change, with tests. |
| 8. Logged | PASS | experiment_03 section 11, note 09, this note, next_steps_todo. |
| 9. Honest about negatives | PASS | The June misreading is stated plainly as the reason. |
| 10. Voice | PASS | No em/en dashes or "--", ban list checked. |

## A1 code step (2026-12-03): sweep generator and the Schettino re-run

`generate_gprmax_models.py` now takes `target.sweep_r` in the config. With it set, every cell gets
void plus one model per r, eps_t = eps_h ((1 - r) / (1 + r))^2, and the manifest gets an
`r_target` column. r = 0 is written as `null`, so `process_gprmax_output.py` still treats it as
the no-label control. The config now carries the A1 sweep, so the pilot depth and frequency grid
(2 x 2) gives 80 models. The values match the 3.2 table to 4 decimals (that's a test). Without
`sweep_r` the old 4 types come back. The 40 cells per host still wait on the 400 MHz decision.

I re-ran the Schettino check (check 4) at the A1 values. Each eps is now in the variant name, so an
old 2.2 result can't get picked up from the cache.

| scene | strong spikes | expected | pass |
|---|---|---|---|
| porous bone eps 2.5 | + - + | + - + | yes |
| porous bone eps 2.5 on Mn oxide | + - + | + - + | yes |
| fluorapatite bone eps 9 | - + - | - + - | yes |
| eps 9 on Mn oxide | - + - | - + - | yes |
| iron-mineralized bone eps 15 | - + - | - + - | yes |
| eps 15 on Mn oxide | - - + - | - + - | **no** |

So the A1 porous point reproduces Schettino's sequence, and every bone slab on its own gives the
mirror. The miss is eps 15 on the Mn layer. That one I think the expectation is wrong, not the
simulator. A high-eps slab on Mn has two eps increases in a row (4.5 to 15 at the top, 15 to 65
at the base), so the interfaces read - - + by themselves, and at eps 15 the slab is slow enough
that the two minus spikes come apart. The eps 9 + Mn case passing with - + - is probably the
thin-bed waveform hiding the same thing. But A1 says "the same slab at eps 9 and 15 has to give
the mirror - + -" without saying whether that means on Mn too, and I'm not going to settle that
in my own favour after seeing the result. So the summary JSON says `schettino_pass: false` under the
strict reading, and the question goes on the gate list for Michael: do the high-eps Mn variants
count, and if so, is - + - even the right expectation for them?

### Sweep fidelity, checks 1 and 2 (2026-12-03)

`check_gprmax_fidelity` now runs the A1 version of checks 1 and 2 on sweep cells: every point with
\|r\| >= 0.10 has to correlate with void with the sign of r, and each mirror pair with \|r\| >= 0.10
needs a top-amplitude ratio in [0.8, 1.25]. The ±0.05 points are reported, not gated. Thresholds
are the pilot's. The hyperbola check isn't run on sweep cells while that readout is still open.

I simulated the 800 MHz part of the A1 grid to try it: 2 hosts x 2 depths x 10 values = 40
B-scans in `data/processed/synthetic/controlled_a1/`, 793 s on the CPU (6 models x 4 threads,
19.8 s per B-scan). The 400 MHz half wasn't run, since that question is still open.

| cell | signs (6 gated) | rp/rm amp ratio, \|r\| = 0.05 / 0.10 / 0.20 / 0.30 |
|---|---|---|
| dry sand, 10 cm | pass | 0.98 / 0.96 / 0.94 / 0.94 |
| dry sand, 20 cm | pass | 0.99 / 0.98 / 1.00 / 1.02 |
| limestone, 10 cm | pass | 0.99 / 0.97 / 0.94 / 0.92 |
| limestone, 20 cm | pass | 0.99 / 0.98 / 0.96 / 0.95 |

Correlations with void are +0.90 to +1.00 on the r > 0 side and -0.96 to -0.98 on the r < 0
side, ±0.05 included. Figures: `results/figures/gprmax_fidelity_sweep_*.png`. Table:
`results/tables/gprmax_fidelity_sweep.csv`. Summary: `gprmax_fidelity_summary_a1.json`.

**Readout bug found on the way (second one in this check).** The first run failed both 20 cm
cells: rm030 in sand and rm020 and rm030 in limestone came out with void's sign, and their mirror
ratios were 0.37 to 0.46. The traces showed why. A high-eps cylinder focuses energy onto its base
like a lens, so the base echo (opposite sign, later) is bigger than the top reflection: 355 vs 229
at 10 cm and 230 vs 93 at 20 cm for eps 13.8 in sand. My first-arrival window started at the
first sample above half the *global* envelope max, so once the base echo got past twice the top,
the window skipped the top and read the base. The window now starts from the first envelope
peak above 20% of the max, which is what its docstring always said it picked. Thresholds didn't
change. Re-running the pilot with the fix changes nothing at 800 MHz (verdicts identical,
correlations move in the third decimal). At 400 MHz the bone polarity in the 20 cm cells now
reads + instead of -, so 400 MHz fails polarity in all 4 cells instead of 2. That fits the
tuning explanation better than the old split did, and 400 MHz was failing anyway. The hyperbola
picker (`envelope_pick`) has the same global-max weakness. That's one more reason to replace it
(gate item 3).

So under A1, checks 1 and 2 pass at 800 MHz in both hosts and both depths. The gate is still
not passed: 400 MHz, the hyperbola readout and the Schettino eps 15 + Mn question are open. Suite
is 67/67.

## Following up the literature sweep (2026-12-03): grid convergence and the hyperbola readout

Two items off the research change list, picked because each answers an open gate question.

### Grid convergence of the Schettino check

The sweep's best guess for the eps 15 on Mn miss was under-resolution: at 2 mm the eps 65 layer
breaks the lambda/10 rule. I re-ran all six variants at 1 mm and 0.5 mm
(`check_gprmax_fidelity --convergence`, table in `results/tables/gprmax_fidelity_convergence.json`).

| variant | 2 mm | 1 mm | 0.5 mm |
|---|---|---|---|
| porous 2.5 (alone and on Mn) | + - + | + - + | + - + |
| bone 9 (alone and on Mn) | - + - | - + - | - + - |
| bone 15 | - + - | - + - | - + - |
| bone 15 on Mn | - - + - | - - + - | - - + - |

Peak amplitudes move by at most 0.19% between 2 and 0.5 mm, spike times by at most 0.01 ns. So
2 mm is converged for this check, and the eps 15 on Mn sequence is physics, not grid. That
backs the reading I gave before: a high-eps slab on a higher-eps layer has two eps increases in a
row, so - - + is what the interfaces should give. The open question for gate item 5 is now only
whether A1's "- + -" was meant to cover the Mn variants. If it was, I think the expectation needs
correcting rather than the simulation.

### Hyperbola readout

I replaced the half-max envelope picks with tracked picks: the apex trace's own top reflection
is the template, every other trace is cross-correlated with it in a short lag window walking out
from the apex, so one phase is followed across the whole hyperbola and the base echo is never in
reach. The travel-time model is now the exact bistatic specular path to a cylinder of the known
radius (the old "nearest point from each antenna" shortcut is a lower bound, exact only at the
apex), fitted as time differences from the apex so time zero isn't a free parameter. Tests cover
the exact path, and a synthetic case where a 2.5x bigger opposite-sign echo sits 2 ns below the
top.

That didn't fix the bias. On the pilot and the A1 sweep the velocity still reads 15 to 24% high
and the centre depth about 2 cm shallow, with tiny residuals. A clean fit to the wrong answer
pointed at the model, not the picks, so I ran a control: the same 800 MHz, 20 cm void cell with
the host filling the whole domain, so there's no air-ground interface. There the new readout gets
the velocity to **+0.3%** and the depth to **-0.25 cm**, and the old readout gets -0.5% and
+0.2 cm. So both readouts are fine, and the simulator's kinematics are fine.

The bias comes from the antennas sitting on the air-ground interface. Comparing the tracked
moveout with straight-ray geometry trace by trace (sand, 20 cm), the full-space moveout matches
geometry to within 1% at every offset, and the half-space moveout is 3.5% flatter right next to
the apex and 6% flatter at the edge of the line. A relative-time fit can only see curvature, and
for a hyperbola, velocity and depth trade off along almost the same curvature, so a few percent
of flattening comes out as +15% velocity and -2 cm depth. Two explanations I tested and ruled out:
the air-refracted (head wave) path, which can't act near the apex where the flattening already is,
and the 2D Green's function, whose effect is 1 to 2% and goes the other way. My working guess is
the near-field radiation of a source lying on a dielectric interface (wavelet phase that depends
on take-off angle), which the literature sweep also flags (Cham et al. 2023 on near-field effects
in depth ranging). I haven't proven that.

What this means:
- The gate's job for check 3 was "is the simulator's velocity right". The full-space control
  answers that directly, and I've added it to the check as 3b with the same thresholds (5% in v,
  1 cm in zc, 4 mm in x0). It passes.
- Check 3 on the real half-space cells still fails, and I'm not changing its thresholds. Whether
  the gate should accept 3b in place of 3, or ask for a half-space travel-time model first, is
  Michael's call (gate item 3).
- If the same effect happens with real ground-coupled antennas, hyperbola velocities from field
  data read fast, and the eps derived from them reads low. That would push Garilli's limestone
  above 8.4, the same direction as the caveat in A1. That's a hypothesis from 2D sims with a
  Hertzian dipole, not a measured result.

## Polarity at 400 MHz: known-sign references and a phase readout (2026-12-03)

**Written before the confirmation run below.** Results so far are in the next section once it's
done; this part fixes the rule first.

The void can't be the polarity reference at 400 MHz: a 10 cm air void is a thin bed in its own
wavelength, so its echo is a ~90 degree rotated wavelet. I now simulate two flat reflectors of
known sign at the target's top depth from the apex antennas (host over air, r > 0; host over a
perfect conductor, r = -1) and read the best constant phase rotation theta that maps the air
reference onto the target's first arrival (`phase_rotation`, `signed_references`).

The research's band rule (same sign within 60 degrees, opposite beyond 120, abstain between,
both references agreeing) ran on the pilot and the A1 sweep first. It was never wrong at 800 MHz
(23 of 28 gated points decided) but at 400 MHz it abstained on 17 of 28 gated points and got one
wrong (sand, r = -0.10, theta -57). The angles show why: thin r > 0 targets sit near +90 and thin
r < 0 targets near -60 to -75, thick ones near 0 and 180. That's the thin-bed derivative, r tau
w'(t), whose rotation direction follows the sign of r.

So the rule I'm testing (`arc_sign`), set from that physics and not tuned on the angles: r > 0
lives on the arc 0 to +90 from the air reference and r < 0 on 180 to 270; the boundaries are the
arc midpoints, -45 and +135, with a 20 degree abstain margin either side. Because I wrote it after
seeing the sweep, it only counts if it holds on geometry it hasn't seen: **confirmation set** =
both hosts, 400 MHz, centre depth 15 cm, radius 4 cm (neither used so far), all 10 A1 values,
20 B-scans. Pass = no wrong sign among gated points (|r| >= 0.10), and I'll report the abstain
rate whatever it is.

### Result: the arc rule fails its confirmation

Rule committed as 32dea13, then the 20 held-out B-scans ran (14.6 s each). On the 14 gated
points:

| readout | decided | wrong |
|---|---|---|
| arc rule (`arc_sign`) | 12 | **1** |
| band rule (research, both references) | 5 | 2 |
| void correlation (the A1 readout) | 14 | 4 |

For comparison, on the development data (pilot + A1 sweep) at 400 MHz the arc rule decided 25 of
28 with none wrong, and at 800 MHz 28 of 28. So it does much better than either alternative, but
by the criterion I set it fails, and I'm not adjusting it.

The miss is sand, r = -0.20 (eps 9, 8 cm across): theta -21 degrees, on the positive side. Going
from thin to thick, an r < 0 target didn't rotate from -90 towards 180 the way the rule assumes;
it swung back towards 0. That's tuning: near a quarter wavelength inside the target, the top
echo (-) and the base echo (+, half a period later) merge into a wavelet that looks positive. The
limestone r = -0.20 point (theta 136) sits on the boundary for the same reason.

What I take from it: at 400 MHz with 8 to 10 cm targets there's a band of thicknesses where the
first arrival alone doesn't carry the sign, and no constant-phase rule fixes that. Separating top
and base needs either more bandwidth (800 MHz is clean on every readout) or an inversion that
models both interfaces (sparse-spike or spectral inversion, Puryear & Castagna 2008). This is
evidence for gate item 2: either drop 400 MHz for 10 cm targets or report it as the tuning regime,
not as a polarity test. The thickness sweep the research suggested (h / lambda_in from 1/20 to 2)
would map exactly where the ambiguity sits. `phase_sign` and `arc_sign` stay in the outputs as
diagnostics; neither is gated.

For the record, the A1 sweep gate (void correlation, mirror amplitudes) on the 400 MHz half of
the grid, simulated today (40 B-scans, 22 s each): signs pass in 1 of 4 cells (limestone 10 cm),
mirror amplitudes in 3 of 4 (sand 20 cm fails, 0.70 at |r| = 0.20). The 800 MHz half still passes
all 4 on both.

## The three open gate decisions, made (2026-12-03)

I made these as the person who has to defend the paper, not the person who wants the gate to go
green. All three came after I'd seen the results they act on, so they go in the experiment_03
deviation log (D1 to D3) as deviations, not as if they were pre-registered. Each one says what
it costs.

### D1: 400 MHz becomes the tuning-regime condition, reported and never gated

I'm not dropping it and I'm not making the targets bigger. Dropping it after it failed is the
move a reviewer is right to distrust, and bigger targets change the question. What the 400 MHz
data actually shows is real physics: with 8 to 10 cm targets the thickness sits near a quarter
wavelength inside the target, the top and base echoes merge, and the first arrival stops carrying
the sign of r. A rule I set from physics failed its held-out check (12 of 14 decided, 1 wrong),
and I'm keeping that failure in the record.

So from now on:

- The polarity and sweep gates count 800 MHz cells only (`GATE_FREQS_MHZ` in
  `check_gprmax_fidelity.py`). The 400 MHz cells are still simulated and still reported, in the
  summary's `tuning_regime_report`, but they never decide a gate and never count as a polarity
  test.
- In the paper 400 MHz is the "where polarity stops being observable" condition. That is a
  result, not a hole: H1 says polarity breaks void-to-bone transfer, and the limit of that claim
  is exactly where polarity can't be read from the wavelet.
- The thickness sweep (h over the in-target wavelength from 1/20 to 2, both hosts, both signs of
  r) moves up to the next experiment, with the arc rule and its criterion frozen as they are now.
  It maps where the ambiguity begins and ends instead of me asserting it from two points.

Cost: the polarity claim is now an 800 MHz claim. I'd rather claim less and have it hold.

### D2: check 3b gates kinematics; check 3 is reported as the air-ground bias

The point of the kinematics check is "does gprMax put arrivals at the right times". The
full-space control answers exactly that and reads velocity within 0.3%. The +15 to 24% on the
half-space cells is the antennas sitting on the air-ground interface, which my straight-ray
cylinder model leaves out. That's a readout model gap, not a simulator fault, and H1 uses no
velocity anywhere (the tests are on polarity and amplitude).

So 3b is the gate, and check 3 stays in the outputs as a measured bias. The half-space
travel-time model (refraction at the surface, the Fermat path from an antenna on the interface)
becomes a hard requirement the day any velocity or depth number is used on real data, not
before. I'm writing that condition into the to-do list so it can't slide.

Cost: none for H1. The bias is there in the table for anyone to see.

### D3: check 4 compares against an exact 1D prediction, all six variants kept

The hand-written "- + -" for the Mn variants was my mistake, not the simulator's. Bone on Mn
oxide is host (4.5) to bone (15) to Mn (65) to host: two permittivity increases in a row, so
the primaries read - - + and the thin, very high-eps Mn layer then rings. I'd copied the
bone-alone triplet onto a different stack.

I didn't want to swap in a new string by eye, because that's choosing the answer after seeing
the data. Instead I built an independent prediction: the exact normal-incidence response of each
layer stack (the standard recursion, all multiples in), driven by the same run's flat
host-over-air reflection as the wavelet. No FDTD in it. Then I compared waveforms.

| variant | FDTD vs exact 1D (r) | FDTD / 1D peak | hand string matched |
|---|---|---|---|
| porous 2.5 | 0.984 | 1.30 | yes |
| porous 2.5 on Mn | 0.990 | 1.23 | yes |
| bone 9 | 0.981 | 1.31 | yes |
| bone 9 on Mn | 0.978 | 1.19 | yes |
| bone 15 | 0.984 | 1.31 | yes |
| bone 15 on Mn | 0.961 | 1.19 | no |

The 1D model, put through my own spike readout, gives - - + - for bone 15 on Mn with spike times
within 0.15 ns of the FDTD ones. So the four-spike answer is the physics, and the grid convergence
already said it isn't the grid. Two more things the 1D run showed me: the 1D bone 9 and bone 15
come out "- +" where FDTD reads "- + -", and the 1D porous 2.5 picks up a precursor lobe. Both
are my spike readout making side lobes above its 25% threshold, which is why I don't gate on
spike strings any more.

The gate is now r >= 0.90 against the exact 1D prediction, in the 6 to 11.5 ns window, for all six
variants (`SCHETTINO_MIN_CORR_1D`). I set 0.90 after seeing the numbers (lowest 0.961), so I'm
treating this as a sanity check with margin, not as evidence of anything finer. The spike
strings and the old hand match stay in the summary as reports.

Open, not gated: FDTD peaks run 1.19 to 1.31 times the 1D prediction. A finite 40 cm slab
should if anything come out smaller than the infinite reference interface, so I don't have the
explanation yet. The sign and shape are what H1 depends on, and those agree.

### Where that leaves the gate

Re-run on the A1 set with D1 to D3 in place: 800 MHz sweep signs pass (4 of 4 cells), mirror
amplitudes pass (4 of 4), full-space kinematics pass, Schettino vs 1D passes (6 of 6). Gate
`pass: true` in `results/tables/gprmax_fidelity_summary_a1.json`. The 400 MHz cells in the
tuning-regime report: signs 1 of 4, mirror amplitudes 3 of 4, same as before.

What the green gate buys and what it doesn't: it unlocks generating the full A1 set. It does not
make 400 MHz a polarity condition, it does not license any velocity or depth claim, and the
amplitude offset against 1D is still open.

## Full A1 set: how the 40 cells per host split (2026-12-03)

With D1 made, the layout that was waiting on it is settled too. Config:
`configs/synthetic_a1_full.yaml` (same physics as `synthetic_controlled.yaml`, only the grid differs),
generator support in `generate_gprmax_models.py` (`grid.layout`, cell ids like
`dry_sand_d013_r040_x23_f0800`).

| condition | depths to centre (m) | radii (m) | x centres (m) | cells per host |
|---|---|---|---|---|
| 800 MHz, polarity tests | 0.10, 0.13, 0.16, 0.20 | 0.04, 0.05 | 0.19, 0.23, 0.27, 0.31 | 32 |
| 400 MHz, tuning regime (D1) | 0.10, 0.20 | 0.04, 0.05 | 0.23, 0.27 | 8 |

Times 10 sweep values times 2 hosts gives 800 B-scans. Why this split:

- Most of the budget goes where the polarity claim lives. 32 cells at 800 MHz is what the detector
  trains and tests on, and it gives the split by geometry cell enough cells to hold some out.
- Depth stays inside 0.10 to 0.20, the range the pilot and the gate actually checked. Going deeper
  needs a bigger domain, and that's a different set of runs I haven't validated.
- Two radii put the target diameter at 8 and 10 cm, so the detector can't key on one exact size.
- x moves the apex across the line, so a detector can't learn that targets always sit in the
  middle.
- 400 MHz keeps 8 cells: enough to report the tuning regime per host, not enough to pull budget
  from the main condition. The thickness sweep is where the tuning question gets answered properly.
- A regular grid, not random draws, so every cell is reproducible from the config alone and the
  pairing across sweep values is exact.

## Analysis tooling, built while the full set simulates (2026-12-04)

Three pieces so training can start the moment the 800 B-scans land:

- `src/data/build_synthetic_splits.py`: splits by geometry cell, stratified by host and frequency,
  seed 42. All 10 sweep values of a cell go to the same split. The table is committed as
  `results/tables/a1_full_splits.csv`: per host, 22 / 5 / 5 cells at 800 MHz and 6 / 1 / 1 at 400.
- `src/models/transfer_stats.py`: AP at IoU 0.5 and recall at 0.1 false positives per image,
  computed from boxes so the test set can be resampled. The bootstrap resamples geometry cells,
  not images, because one cell's images are paired across the sweep. Every draw averages over the
  training seeds, and differences use the same draw on both sides. H1b's mirror-pair D and the
  hinge-fit "sharp" reading are coded exactly as section 1 states them. The sign test for H1d is
  there too.
- `src/visualization/plot_sign_vs_r.py`: the H1 figure, readout against signed r per host, 800 MHz
  next to 400 MHz. First use on the A1 pilot physics (`results/figures/sign_vs_r_physics_a1_pilot.png`):
  at 800 MHz the apex correlation with void steps from -1 to +1 right at r = 0 in both hosts. At
  400 MHz sand flips back at r = -0.20 and -0.30 and limestone sits near 0 at -0.05 and -0.10,
  which is the tuning regime from D1.

One thing that worries me: with 5 test cells per host at 800 MHz, the H1 intervals will be wide,
because the cell is the resampling unit. The fix I'd make before training is grouped 5-fold
cross-validation over cells, so all 32 cells per host take a turn as test and the bootstrap runs
over 64 cells instead of 10. That changes the analysis plan, so it goes in the experiment_03 log
as a dated amendment before any detector is trained, not after.

Done 2026-12-04 as amendment A2. The folds are `results/tables/a1_full_folds.csv`, 16 cells each,
balanced over host and frequency. The fixed split table is gone from `results/`, so nobody reports
from it by accident. (Also on 2026-12-04: the full-set run stopped at 131 of 800 when the session
running it ended, and I restarted it. The runner skips merged B-scans, so nothing was lost.)

## The label boxes were in the wrong place (2026-12-04)

Before writing the training driver I checked the one thing every detection number rests on:
does the YOLO box actually sit on the target? It didn't. `bbox_yolo` placed the box from the
target's centre depth and the host velocity, with no source delay. gprMax's Ricker peaks at
sqrt(2)/f, which is 1.77 ns at 800 MHz. On the first 15 merged cells the box ended at 2.37 ns and
the target's energy started at 2.40 ns. The median box held 11% of a void's scattered energy. A
detector trained on that would have been learning to find the direct wave.

Nothing was trained on it, and the pilot images were never used for training either. The fix
adds the delay, uses the target's top for the apex time and bistatic paths for the limbs, and
runs the bottom to the later of the limb or the target base at host velocity, plus 1.5 periods.
It still uses geometry only, so all 10 sweep values of a cell get the same box. Now: median 74%
of energy in the box for void and r > 0, 70% for r < 0.

The 4 points between the sides aren't a bug. A slow, high-eps target returns its base echo late
and lens-focused, and at r = -0.30 that runs up to 0.8 ns past the box
(`results/figures/label_box_audit_a1_full.png`). It's a real difference between the two sides, but
it isn't polarity. So IoU 0.5 could charge bone for being tall. I've pre-registered an IoU 0.3
re-run of every H1a and H1b result as amendment A3. Anything that only holds at one threshold gets
reported as box-sensitive, not as support.

Lesson: audit labels against the data, not against the code that made them. The unit tests
passed because they checked that the box was valid and sensible, never that it covered the echo.
There's now a regression test that does.

## Training and analysis driver (2026-12-04)

- `src/models/run_transfer_cv.py` trains YOLOv8n per condition, fold and seed, then scores every
  test-fold image of every target type. One void-trained run covers C0a, C1 (the whole r curve),
  C2 (the mirror pairs) and Cnull. The conditions are `void`, `rm020` (C0b/C3a ceiling) and
  `void_flip` (C3b: void plus every void image sign-flipped, which on the signed map is
  255 - pixel). Augmentation is geometry-safe only: left-right flip yes, up-down no (time runs
  down), no colour jitter or mosaic, since those would change what an amplitude means.
- `src/models/analyze_transfer.py` pools each seed's five folds and computes everything at IoU
  0.5 and 0.3. That's the void-trained AP curve per host and r, H1a at r = -0.20, H1b's pooled
  mirror D plus the per-host "sharp" fit, H1c's recovery ratio with a CI, and Cnull false
  positives. A result is "supported" only if it holds at both thresholds (A3).
- Tests feed it fake predictions with a known answer. In a world where polarity matters, H1a, H1b
  and H1c come out supported. In a world where only |r| matters, H1b does not.

Smoke run on the 17 cells processed so far (2 folds, 2 seeds, 5 epochs, GPU): it runs end to end,
about 10 s per model. I deleted the tables it wrote so nothing gets reported from a 5-epoch run.
The full grid (3 conditions x 5 folds x 5 seeds = 75 models at 100 epochs) is roughly an hour on
the 5090.

Caveats I know about: the void-trained detector sees only one void image per training cell
(about 48 per round), which is what A1 fixed, and it's small. Ultralytics also applies
albumentations by default (blur, CLAHE, to-gray, each at p = 0.01). CLAHE does touch contrast. At
1% I'm leaving it, but it's written down here.

## Cbase through the metric pipeline, and what it exposed (2026-12-04)

Cbase is the physics baseline (experiment_03, "why ML over interpretation?"). I wanted it scored
exactly like YOLO, so `src/models/run_cbase_sweep.py` gives it boxes and scores. It does mean-trace
background removal, a Ricker matched filter and a Hilbert envelope, then a diffraction stack at
the host velocity. The box comes from where the envelope along the focused hyperbola stays above
30%. Score is the stack peak, polarity is the frozen arc readout. There are two variants: blind,
and void-gated (reports only r > 0 readings).

It took four goes, and each one taught me something:

1. **Envelope peak.** The strongest envelope point sits on the hyperbola limbs, about 0.12 m from
   the apex for a 13 cm target, not at the apex. Read there, polarity abstained on every r < 0
   target. The diffraction stack fixes it: apex within about 2 traces, and polarity right on all
   153 targets at 800 MHz, r = ±0.05 included.
2. **IoU.** The blind baseline found every target and still scored AP 0 on every r < 0 at IoU 0.5,
   and 0 to 0.44 at IoU 0.3. For r < 0 the stack locks onto the lens-focused base echo, 1.5 to 2 ns
   after the top echo. For r > 0 it locks onto the top echo. So the box sits lower and the IoU
   collapses. A point at the top echo fails for the same reason. That's a sign-dependent effect
   that isn't polarity, and it would have handed H1 a fake gap.
3. **Ranking.** Scaling bone scores by 1e-3 didn't change AP on bone, because AP only ranks within
   the set. With the same cells' nulls added as negatives it does.
4. **Score.** Peak over median scored empty nulls highest (median about 0). Absolute peak is right
   here, since every simulation has the same source amplitude.

These became amendment A4, logged before any training: a column-hit check (box contains the apex
column and overlaps the label box in time) that must agree with IoU 0.5, and null negatives in
every per-r set. Under A4 the baseline reads the way physics says it should. Blind gets 1.00 at
every r. Void-gated gets 1.00 for r > 0 and 0.00 for r < 0, a clean step at r = 0.

The bigger point for the paper: polarity isn't the only thing that changes across r = 0. For
dense targets the strongest echo moves from the top to the base. A learned detector could fail on
bone for either reason, and A4 plus the label audit are how I keep the two apart.

## The full set failed the gate, and why it was the ruler (2026-12-04)

All 800 B-scans finished at 12:32. The gate said no. Kinematics, the 1D check and the pair
ratios on 60 of 64 cells were fine. The failures were four cells with one geometry: limestone,
depth 0.13 m, radius 0.05 m, at all four x positions. In every one, a single variant broke:
rm030, the densest target (eps 29). Correlation with the void was exactly 0.0, the sign
abstained and the top amplitude was 87 where its mirror said about 165.

An exact zero is a measurement smell, so I looked at the trace before touching anything. The
physics was fine. The top echo sits at 3.4 ns with the right sign, and the thin-bed arc reading
said −1 all along. What broke was the window. The record ends at 12 ns while a strong multiple
off the focused base is still arriving. The Hilbert transform treats the trace as periodic, so
that cut-off energy wraps around to t = 0. There the envelope was 86.9, a hair above half the
top echo (166 / 2 = 83). The half-amplitude pick searched forward from sample 0, stopped
there, and the "top echo" window was 1.25 ns of empty trace.

Two changes to `_first_window`, both about the ruler and not the gate:

1. The envelope is taken on a zero-padded trace (`hilbert(trace, N=2n)`), so nothing wraps.
2. The half-amplitude point is found by walking back from the chosen peak, not forward from the
   start of the record.

A regression test builds the same situation (top echo, a stronger base echo, a multiple cut off
at the end of the record). With only the walk-back, the strongest wrap still picked sample 0.
Both together pick the top.

Because I changed a gate measurement after seeing the gate fail, I diffed every row of the
sweep table against the pre-fix run. Of 720 rows, the four bug rows changed: correlation 0.0 to
−0.976, amplitude 87 to 166, sign abstain to −1. Sixteen others moved in the fourth decimal
(a one-sample window shift from the padding), with no sign or verdict change anywhere. With
that, the gate passes on the full set: signs and pairs at 800 MHz, kinematics from the
full-space control, and the 1D check. No training had run, so nothing downstream saw the old
numbers.

Worth keeping in mind for the real data: any time window that cuts through a strong late echo
will do this to a Hilbert envelope. Pad first.

## First H1 readout: the detector finds the bone, then boxes the wrong echo (2026-12-04)

**Status: final** (updated 17:05 the same day). 75 detectors: 3 conditions x 5 folds x 5 seeds,
grouped CV per A2. Intervals are the pre-registered cell-cluster bootstrap, 10,000 resamples over
the 64 cells at 800 MHz, averaged over 5 seeds. A 50-resample preview I logged earlier gave the
same verdicts and the same point estimates; the intervals shifted a little (most by under 0.02, the widest IoU 0.3 recovery bound by 0.06). Verdicts follow A4: IoU 0.5 counts only if the
column-hit check agrees. Summary: `results/tables/transfer_h1_summary.json`.

Void-trained detector, 800 MHz, AP with the same cells' nulls as negatives:

| r | IoU 0.5, dry sand / limestone | column hit, dry sand / limestone |
|---|---|---|
| void | 0.98 / 0.99 | 0.98 / 0.99 |
| +0.2 | 0.98 / 0.96 | 0.98 / 0.96 |
| +0.05 | 0.33 / 0.50 | 0.73 / 0.78 |
| -0.05 | 0.33 / 0.35 | 0.74 / 0.76 |
| -0.2 | 0.24 / 0.29 | 0.97 / 0.87 |
| -0.3 | 0.15 / 0.13 | 0.77 / 0.87 |

| Test | IoU 0.5 | Column hit | Verdict |
|---|---|---|---|
| H1a, rm020-trained minus void-trained at r = -0.2 | 0.75 [0.70, 0.78] | 0.075 [0.054, 0.093] | box-confounded |
| H1b, mirror-pair D | 0.71 [0.67, 0.73] | 0.061 [0.042, 0.075] | box-confounded |
| H1b, hinge shape (both hosts) | sharp | neither | |
| H1c, recovery from flip augmentation | -0.01 [-0.08, 0.03] | 0.37 [0.09, 0.61] | not supported |
| Cnull, false positives per null image at 0.25 | 0.54 | | |

Figures: `results/figures/transfer_vs_r_iou05.png` and `transfer_vs_r_hit.png` (both on a 0
to 1 axis; the first auto-scaled hit plot ran 0.7 to 1.0 and made a 0.06 effect look like a
cliff, so I pinned it). `results/figures/lens_example.png` shows one limestone cell: label box and
the void-trained top box on void, +0.2, -0.2 and -0.3.

That figure shows one more thing I need to say plainly. The label box (A3) is geometry only and
puts the target base at the host velocity, because it deliberately doesn't know the target's
permittivity. A dense target is slower inside, so its real base echo arrives later than that, and
the label box ends above it. So the IoU confound is partly a label convention: the detector boxes
an echo the label leaves out. That's also why in-box energy for dense targets in limestone was
the lowest group in the audit (0.72 mean, 0.35 worst). It doesn't change any verdict (column hit
doesn't care about box height), but a paper must not describe the detector as simply wrong.

**Cbase, the physics reader, on the same 64 cells.** Its polarity readout was right on 576 of 576
target images at 800 MHz (no wrong calls, no abstentions). At 400 MHz, 54 right, 32 wrong, 58
abstain, which is why 400 MHz is the tuning regime (D1). Column-hit AP: blind 1.00 at every r;
void-gated 1.00 for r > 0 and 0.00 for r < 0. So sign is perfectly readable from these B-scans by
physics, and the learned void detector simply doesn't depend on it. That contrast is the
cleanest sentence in this experiment.

At IoU 0.5 this is the cliff H1 predicted. The column hit says the void-trained detector finds
dense targets in the right column nearly as well as voids. The leftover asymmetry (0.06 to 0.075,
intervals clear of zero) is under the 0.10 minimum effect I committed to, and it sits mostly at
r = -0.3 in dry sand. The dip at |r| = 0.05 is symmetric: weak echoes on both sides.

So why does IoU collapse? Not the label: under A3 the label box is geometry only and the same for
every r in a cell. It's where the detector puts its box. `src/models/box_placement.py` measures
the top-scoring box against the label (`results/tables/box_placement_void.csv`, medians over 160
images per row):

| | void | +0.2 | -0.2 | -0.3 |
|---|---|---|---|---|
| top edge shift / label height, dry sand | 0.00 | -0.01 | 0.28 | 0.42 |
| top edge shift / label height, limestone | 0.00 | -0.01 | 0.48 | 0.61 |
| height ratio, both hosts | 1.0 | 1.0 to 1.05 | 1.03 to 1.18 | 1.06 to 1.18 |
| column hit | 1 | 1 | 1 | 1 |
| top score | 0.89 | 0.87 | 0.84 to 0.87 | 0.76 to 0.79 |

The detector fires on dense targets with nearly void-level confidence and a normal-sized box,
then slides the box down onto the base echo. The slide grows with |r| and is bigger in
limestone, where the denser target delays the base echo more. That's the cylindrical lens from
the research report ("The negative end of the A1 sweep is a cylindrical lens focused on the
base", `docs/research/gpr_readout_and_transfer/report.md`): back focus at about 1.08R for
r = -0.3, so the base echo gets focused and outgrows the top. The closest experimental analogue
is backscatter enhancement from microwave photonic jets (Zhao & Ong 2009,
doi:10.1063/1.3151706). A detector trained on voids learned "box the strongest echo", which for
a void is the top. For a dense cylinder it's the base.

Flipping image polarity in training (void_flip) doesn't fix the box (recovery -0.01 at IoU 0.5).
That's what you'd expect if the problem is which echo, not which sign. The report notes that no
GPR deep-learning study it found tests sign-flip augmentation for transfer, so this negative is
new. The one clear sim-to-real benchmark (Kang et al. 2025, arXiv:2506.06311) is about texture
and system response, not sign, so there's nothing to contradict.

What this means for H1, as pre-registered: "polarity breaks void-to-bone transfer" is not
supported on the controlled set. The IoU version of it is real but box-confounded, and the cause
is echo geometry from the lens, not reflection sign. That's a cleaner story than the one I
started with, and it moves the real-data question (H1d) toward localization: on a real fossil,
which echo do we box, and does that change depth estimates?

Caveat I'm not hiding: Cnull is 0.54 false positives per null image at 0.25 confidence. The A4
null negatives already charge for that in every AP, but it's high.

## A5: take the sign away and nothing changes (2026-12-04)

**Status: final** (10,000 resamples; summary `results/tables/transfer_h1_summary_env.json`,
figures `results/figures/transfer_vs_r_{iou05,hit}_env.png`). Registered in experiment_03 (A5) and pushed (fa696b2)
before any envelope image existed.

I rebuilt every image as the envelope (|hilbert| down each trace, padded), so the detector can't
see reflection sign at all, and trained void and rm020 detectors on it (50 more models, same
folds and seeds). Column hit, 800 MHz:

| | signed input | envelope input |
|---|---|---|
| mirror-pair D | 0.061 [0.042, 0.075] | 0.039 [0.023, 0.053] |
| H1a | 0.075 [0.054, 0.093] | 0.070 [0.053, 0.084] |
| box top shift at r = -0.3, dry sand / limestone | 0.42 / 0.61 | 0.50 / 0.63 |
| IoU 0.5 verdict | box-confounded | box-confounded |

The rule I wrote down: if the residual were sign, the envelope arm would push D and H1a under
0.03 with intervals touching zero. Neither does. A detector with no access to sign shows the
same asymmetry and slides its box onto the base echo just the same (a little more, in fact). So
the residual is echo geometry: a weaker top echo and a lens-focused base echo, not polarity. The
IoU prediction held too.

Put together with the main arms: on the controlled set, reflection sign is not what limits
void-to-bone transfer for a YOLO detector. Where the echo energy sits is. Our report found no GPR
deep-learning study that had tested a sign-free input for transfer, so this is a new result.

## The bootstrap went from 3.7 hours to 100 seconds (2026-12-04)

One H1 analysis took about 3.7 hours on one core. Every one of the 10,000 cell draws re-ran box
matching on every image, and that matching doesn't depend on the draw at all. `APMetric` in
`src/models/transfer_stats.py` matches each run once, sorts its detections once, and turns a draw
into a vector of cell counts. AP for all draws is then one weighted cumulative sum. Same draws
(same seed), same estimator.

How I checked it, since a faster wrong answer is worse than a slow right one:

- Tests compare it against the per-draw loop on random data with nulls, empty images and all
  three thresholds (IoU 0.5, IoU 0.3, column hit), for the plain bootstrap, paired differences,
  mirror D and the hinge fit. They agree to 1e-12.
- On the real predictions I reran the full 10,000-resample analysis and diffed every number in
  the summary against the committed one. No verdict, flag or point estimate changed. The largest
  difference was 0.0005 in one interval bound (IoU 0.3, limestone hinge), from exact score ties
  between cells. YOLO's float32 scores do tie, and no AP definition says which tied detection
  comes first.

Time: 1 minute 40 seconds for the main analysis, about 130 times faster. The A5 final numbers
above came from it. Writing these tests also caught a latent crash: an image with no apex point
(`gt_pts=None`) broke the column-hit branch. Real records always carry an empty array, so it
never fired, but it's fixed.

## Showcase figures (2026-12-04)

`python -m src.visualization.showcase` draws two things from the committed tables only, so
they regenerate exactly: `results/figures/showcase/hero.png` (16:9, for the README and posts)
and `results/figures/showcase/r_sweep.gif` (one limestone cell stepped from r = +0.3 to -0.3,
the detector's box next to the AP curves). Both carry the line "synthetic controlled study;
the real-fossil test (H1d) is still open", because that's the honest scope. Lines break at
r = 0 (no data there), the AP axis is 0 to 1, and both metrics are labeled on the plot. The
README now leads with the hero image and says plainly that H1, as I wrote it, isn't supported.

## Watching the lens, and asking the detector which echo it uses (2026-12-04)

**The wavefield movie.** `python -m src.visualization.wavefield_movie` runs three single-trace
gprMax models in about 20 seconds (empty ground, a void, a dense eps 29 cylinder, all on the
limestone d 0.13 m, R 0.05 m geometry with the antennas over the apex) and films the scattered
field, target minus empty ground, on one shared colour scale. Output:
`results/figures/showcase/wavefield_lens.gif`. At about 3.8 ns the dense cylinder pulls the
pulse into a focus on its base while the void spreads it. At 7 ns the dense target is still
returning a base echo larger than its top echo; the void has gone quiet. The echo labels under
the traces are placed by the A6 timing model (top 3.36 ns, base 6.95 ns), not by eye. The two top
echoes also come back with opposite polarity, so the movie shows both halves of the story: the
sign does flip, and the detector follows the base echo anyway.

**Occlusion test (exploratory, one seed).** `src/models/occlusion_test.py` takes each fold's
void-trained detector (seed 0) on its own held-out 800 MHz cells, sets a band of rows half a
period either side of the top echo, or of the base echo, to zero amplitude, and reruns it. Score
is the best confidence among boxes on the apex column. Per cell (`results/tables/occlusion_void.csv`):

| target | median drop, mask base | median drop, mask top | base hurts more | one-sided sign test |
|---|---|---|---|---|
| r = -0.2, both hosts | 0.076 | 0.005 | 48 of 64 cells | p = 4e-5 |
| r = -0.3, both hosts | 0.115 | -0.001 | 51 of 64 cells | p = 9e-7 |
| r = -0.3, limestone | 0.189 | -0.007 | 30 of 32 cells | p = 1e-7 |

On dense targets the detector's confidence doesn't depend on the top echo at all, and it does
depend on the base echo. That's the box-placement finding seen from inside the model. Two honest
limits: the effects are modest (the score keeps most of its value under either mask), and masking
the top echo of a void only drops it to 83 to 89%, because the hyperbola limbs outside the band
still carry the target. The detector reads the whole hyperbola, not one echo. One seed per fold,
labelled exploratory; it was not in the registered analysis plan.

**Open-source scan.** `docs/research/oss_scan_2026-12.md` lists what's out there and what I'd
use. Top of the list: gprMax's built-in commercial antenna models, to check that the lens effect
survives a real antenna instead of a point dipole, and click-prompted SAM for less subjective
boxes on the real H1d crops. Learned B-scan generators (diffusion, flow matching) stay out of the
core claims, because they'd put a model between the physics and the detector.

## A6: give the labels the target's velocity, and the cliff is still there (2026-12-04)

**Status: final** (10,000 resamples; summaries `results/tables/transfer_h1_summary_a6.json`
and `_a6gt.json`, box diagnostic `results/tables/box_placement_void_a6.csv`). Registered in
experiment_03 (A6) before any physics label existed.

The worry: the A3 label box stops at the host-velocity base, so on a dense target it ends above
the lens-focused base echo, and maybe the IoU cliff is just my label convention. A6 boxes run to
1.5 periods past the base echo predicted from the target's own velocity. The label audit gate
passed (limestone r < 0 in-box energy 0.72 to 0.84, worst cell 0.35 to 0.70). Then I retrained
void and rm020 on those labels (50 models). 800 MHz, mirror-pair D:

| | A3 labels (main) | old detectors, A6 boxes | retrained on A6 labels |
|---|---|---|---|
| IoU 0.5 | 0.71 [0.67, 0.73] | 0.65 [0.60, 0.68] | 0.67 [0.63, 0.70] |
| IoU 0.3 | 0.34 [0.30, 0.37] | 0.11 [0.08, 0.13] | 0.09 [0.05, 0.12] |
| column hit | 0.061 [0.042, 0.075] | 0.053 [0.035, 0.067] | 0.017 [0.002, 0.031] |
| H1a at IoU 0.5 | 0.75 [0.70, 0.78] | 0.68 [0.60, 0.72] | 0.72 [0.66, 0.76] |
| box top shift, r = -0.3, dry sand / limestone | 0.42 / 0.61 | | 0.36 / 0.47 |

The registered rule reads the retrained arm at IoU 0.5: D is 0.67 with an interval far from
zero, so **the detector really mislocalizes dense targets**. The cliff is not my label convention.

The other rows say what the labels did explain. At IoU 0.3 the gap mostly closes (0.34 to 0.09,
under the 0.10 minimum effect), and the column-hit gap shrinks to 0.017. So with physics labels
the box lands in the right column and overlaps the target's echo span loosely, but a detector
trained on voids still puts its box on the strongest echo. On a dense target that's the base,
so the box starts about half a box height below the true top (0.47 in limestone) and still
fails a tight overlap. That fits A5 and the occlusion test: what limits transfer is where the
echo energy sits.

The main H1 verdicts don't change (box-confounded, as registered on A3 boxes). A6 goes in the
paper as the check that rules out the label explanation.

## A7: the lens survives a real antenna (2026-12-04)

**Status: final, both parts.** Registered in experiment_03 (A7) and pushed (e6a556b)
before any antenna run. Table `results/tables/a7_ascan.csv`, figure
`results/figures/a7_antenna_ascans_limestone.png`, code `src/data/antenna_check.py` and
`src/models/antenna_readout.py`.

Everything up to here used a 2D model with an ideal line source. The obvious objection: the
lens-focused base echo might be a property of that idealized source. gprMax ships 3D models of two
commercial antennas, a GSSI 1.5 GHz-like and a MALA 1.2 GHz-like, with the case, shielding,
absorber and bowties built in. I put the same cylinder (top 13 cm deep, R = 5 cm) under each, in
limestone and dry sand, plus a 3D dipole as the control. 1 mm cells, OpenCL on the 5090, about
30 s per run, 30 runs. The antenna delay comes only from the void run; dense targets are read, not
fitted.

| source | host | base/top, r = -0.2 | base/top, r = -0.3 | base/top, r = +0.2 |
|---|---|---|---|---|
| GSSI 1.5 GHz-like | dry sand | 1.53 | 1.42 | 0.46 |
| GSSI 1.5 GHz-like | limestone | 1.71 | 1.41 | 0.44 |
| MALA 1.2 GHz-like | dry sand | 1.46 | 1.45 | 0.57 |
| MALA 1.2 GHz-like | limestone | 1.77 | 1.36 | 0.46 |
| 3D dipole (control) | dry sand | 1.34 | 1.22 | 0.37 |
| 3D dipole (control) | limestone | 1.48 | 1.13 | 0.40 |

Against what I registered:

- P1, base over top > 1 for dense targets with both antennas: **8 of 8**. The lens survives.
- P2, base echo within 0.25 periods of the A6 model: **8 of 8** (worst -0.14 periods).
- P3, top echo polarity flips relative to the void for r < 0 and doesn't for r > 0: **12 of 12**.

Two things I didn't predict. The real antennas show a stronger lens than the 3D dipole, not a
weaker one, so the antenna isn't what softens it; going from 2D to 3D is (2D gave 1.7 to 2.2). And
r = -0.3 has a lower ratio than r = -0.2 at these frequencies, where 2D had it the other way. I
haven't chased that; my guess is the shorter wavelength inside the denser cylinder spreading the
focus, and it doesn't change any reading.

### Part 2: the antenna B-scans through the detectors

Limestone, both antennas, null, void, r = -0.2 and r = -0.3, 32 traces at 12 mm (256 3D runs,
about 2.5 hours on the GPU). Images go through the A1 pipeline unchanged, and the 25 main
void-trained detectors each score each image (`src/models/antenna_bscan_detect.py`, table
`results/tables/a7_bscan_detect.csv`, figure `results/figures/a7_antenna_bscans_limestone.png`).
These detectors never saw a 1.2 to 1.5 GHz antenna, its coupling or its ringing.

| antenna | target | median score in the apex column | median box centre | boxes past the top/base midpoint |
|---|---|---|---|---|
| GSSI-like | null | 0.10 | | |
| GSSI-like | void | 0.79 | 4.65 ns | |
| GSSI-like | r = -0.2 | 0.67 | 7.30 ns | 24 of 25 |
| GSSI-like | r = -0.3 | 0.70 | 8.00 ns | 23 of 25 |
| MALA-like | null | 0.41 | | |
| MALA-like | void | 0.81 | 5.38 ns | |
| MALA-like | r = -0.2 | 0.79 | 8.10 ns | 14 of 25 |
| MALA-like | r = -0.3 | 0.74 | 4.80 ns | 8 of 25 |

- P5, detection: every target image scores above its antenna's null, **6 of 6**. So detection
  carries over to antennas the detector never saw, though the MALA-like null draws a fairly
  confident false box (0.41).
- P4, box slide (median box centre later than the void's): **3 of 4, so not supported** under the
  rule I wrote (4 of 4). With the GSSI-like antenna the slide is as clean as in 2D: almost every
  detector boxes the base echo. With the MALA-like antenna the detectors split. At r = -0.3 most
  of them (17 of 25) draw one tall box from above the top echo down to about the base, and the
  rest box the base alone. At r = -0.2 it's 14 on the base, 11 tall.

What I take from it: no detector, with either antenna, boxes the top echo on its own, which is
what a correct box on a dense target would do. The failure is the same one; with the MALA-like
antenna it shows up as a box that's too tall more often than as one that's too low. I don't have
a tested reason for the difference. The MALA-like wavelet is longer (period 0.82 ns against 0.61)
and so closer to the 800 MHz training data, and its base over top at r = -0.3 is the lowest of
the antenna cases (1.36), both of which would make the top easier to keep. Part 2 is 8 images,
read descriptively, as registered.

So A7 stands as: the lens physics survives a real antenna (P1 to P3, all cases), detection
survives it (P5), and the box failure survives it in kind, but the specific "slides to the base"
form held for one antenna of two (P4).

**Rescored with the A9 detectors (2026-12-06).** A9 moved every downstream number to the
leak-free folds, and this part still used the A2 detectors, so I rescored the same 8 images
(`python -m src.models.antenna_bscan_detect --cond void_a9 --suffix _a9`):

| antenna | target | median score | median box centre | centre later than the void's | tall box (over 4 ns) |
|---|---|---|---|---|---|
| GSSI-like | void | 0.80 | 4.66 ns | | |
| GSSI-like | r = -0.2 | 0.65 | 7.21 ns | 21 of 25 | 3 of 25 |
| GSSI-like | r = -0.3 | 0.71 | 7.95 ns | 23 of 25 | 5 of 25 |
| MALA-like | void | 0.81 | 5.41 ns | | |
| MALA-like | r = -0.2 | 0.85 | 4.85 ns | 10 of 25 | 21 of 25 |
| MALA-like | r = -0.3 | 0.81 | 4.94 ns | 7 of 25 | 21 of 25 |

P5 is still 6 of 6 (nulls 0.09 and 0.45). P4 drops to 2 of 4: the MALA-like r = -0.2 cell, which
passed on a 14 to 11 split, now has most detectors drawing the tall box, and a tall box starting
above the top has its centre earlier than the void's. That's the same failure in the other form.
The check that matters holds: every box on a dense target ends past the midpoint between the top
and base echoes (earliest box bottom 5.5 ns against a 5.0 ns midpoint with the GSSI-like antenna,
6.3 against 5.5 with the MALA-like), so no detector boxes the top echo alone.

## A8: on real fossil radargrams the detector doesn't find bone (2026-12-05)

**Status: final.** Registered in experiment_03 (A8, 4d13096) before any figure was cropped; the
addendum and crop log (4f4a230) went in after calibration and before any detector or Cbase ran.
Code `src/models/a8_real_anchor.py`, calibration `src/data/a8_crops.json`, per-detector table
`results/tables/a8_real_anchor.csv`.

Everything before this was synthetic. H1d asks whether any of it holds on real bone. The only
sources with usable radargrams are Schettino et al. 2024 (whale skeleton, Ica Desert, 400 MHz,
CC BY) and Garilli et al. 2023 (theropod in limestone, 2 GHz, Elsevier: crops kept local).

What opening the figures did before any result:

- **No dense bone to test.** Schettino read the whale bones as high-velocity intervals (porous,
  r > 0). Garilli gives no polarity or permittivity reading at all. So no crop has an
  author-read r < 0, and the box-slide prediction for dense bone, the one the whole controlled
  study points at, is **untestable** on published data. That's the most useful thing A8 found.
- **Most crops were lost to annotations.** White arrows and text sit on the bone in five of six
  Schettino panels, and they can't be separated from white data, so those are excluded. Garilli's
  Fig 4 paints the bones over in cyan. That left 5 bone crops, each paired with a host-only crop
  from the same panel: Schettino Fig 10 (vertebral column) and Garilli Fig 5's four B-scans, where
  the fitted red hyperbola and cyan crosshair are masked and filled across distance.

Results, 25 void-trained detectors, median score in the bone or host column:

| crop | bone | host | detectors >= 0.25, bone / host |
|---|---|---|---|
| Schettino Fig 10, vertebral column | 0.006 | 0.009 | 3 / 3 |
| Garilli LID10002 | 0.102 | 0.069 | 8 / 9 |
| Garilli TID10017 | 0.032 | 0.048 | 7 / 5 |
| Garilli LID10012 | 0.028 | 0.018 | 6 / 6 |
| Garilli LID10001 | 0.034 | 0.019 | 6 / 4 |

- **P1, detection: not supported.** Bone beats its host in 3 of 5 pairs, sign test p = 0.50. The
  same detectors score 0.7 to 0.9 on synthetic targets. About a quarter of them do fire
  confidently on real figures, but as often on host-only crops as on bone: they answer to real
  clutter, not to bone.
- **P2, box placement: not supported** for the one r > 0 crop (6 of 22 boxes start within half a
  period of the bone top; median box top 1.6 ns against the bone at 7.2 ns). With scores this
  low the boxes don't mean much. The dense half is untestable, as above.
- **P3, Cbase sign: indeterminate.** The registered readout needs an expected sign from the A1
  400 MHz dry sand voids, and those split 4 to 4, so there is nothing to compare the one
  referenced crop against.

One thing I got wrong on the way. The first run read the Garilli label boxes from my calibration
grid without the grid's y offset, so the white "10.37 cm/ns" boxes stayed in the crops, and the
JPEG-softened cyan crosshair slipped under the colour threshold. I found it by looking at the crops,
switched to finding label boxes automatically (white rectangles, Garilli panels only) with a lower
colour threshold, and reran. Run 1 had bone winning 1 of 5 (`a8_real_anchor_run1_buggy_masks.csv`);
the verdicts didn't change.

Where this leaves the paper. The controlled findings (the lens, the box slide, sign not being the
lever, A5 to A7) stand on synthetic data and a real-antenna model. They can't be checked on
published fossil radargrams: the dense-bone case isn't there, and a detector trained only on
clean gprMax B-scans doesn't find bone in processed field data at all. The second part matches
what our literature report found for sim-only GPR detectors. The real-data claim has to be
dropped or scoped to that. Closing it would take raw field data over bone with a known
permittivity contrast, plus some real clutter in training.

## A9: the folds leaked, and fixing them changes two verdicts (2026-12-05)

**Status: final for the main arms** (10,000 resamples on 16 geometry clusters; summary
`results/tables/transfer_h1_summary_a9_geomclust.json`). Registered in experiment_03 (A9) and
pushed (8a2d639) before any retraining.

Running the integrity check before drafting caught it. A2 folded scenes, and a scene id carries
the target's lateral position and the frequency, so `dry_sand_d010_r040_x19_f0800` and
`..._x23_f0800` (the same geometry shifted 4 cm) could sit in train and test of the same round.
62 of 64 test cells at 800 MHz had a twin like that in training. A9 folds whole geometry groups
(host, depth, radius), and the bootstrap resamples those 16 groups. I retrained all three main
arms (75 models).

Two questions, kept apart as registered. First, were the intervals too narrow? Re-bootstrapping
the old A2 predictions on geometry clusters widens them (H1a at column hit [0.054, 0.093] to
[0.045, 0.105]) and changes no verdict. Second, did the leak move the results? Yes:

| 800 MHz | A2 folds | A9 folds |
|---|---|---|
| H1a, IoU 0.5 | 0.75 | 0.76 [0.66, 0.82] |
| H1a, column hit | 0.075 | 0.103 [0.058, 0.141] |
| mirror D, IoU 0.5 | 0.71 | 0.60 [0.55, 0.63] |
| mirror D, column hit | 0.061 | 0.024 [-0.022, 0.061] |
| H1c recovery, IoU 0.5 | -0.01 | -0.11 [-0.22, -0.03] |
| H1c recovery, column hit | 0.37 | 0.56 [0.29, 0.78] |
| verdicts H1a / H1b D / H1c | box-confounded / box-confounded / not supported | **supported** / box-confounded / **hit-only** |
| box top shift at r = -0.3, dry sand / limestone | 0.42 / 0.61 | 0.38 / 0.57 |

By the rule I wrote, leakage mattered (two verdicts changed, and the IoU 0.5 D moved by 0.11), so
A9 replaces A2 as the protocol I report, and everything downstream gets recomputed on A9 folds.

What it means:

- **The transfer gap is real, at detection level.** With a near twin in training the void-trained
  detector could find dense targets it had effectively seen. Without one it misses more of them:
  the dense-trained detector beats it by 0.10 at column hit on r = -0.2, just over the 0.10 bar.
- **It still isn't sign.** The mirror pair, same |r| and opposite sign, now differs by only 0.024 at
  column hit, with an interval that includes zero. If anything the leak overstated the sign effect.
  So the gap is about the target as a whole (its weaker top echo and its lens), not polarity.
- **Flip augmentation recovers about half the column-hit gap** (0.56), but makes IoU 0.5 worse. I
  don't read that as polarity mattering after all: the mirror control says sign alone doesn't
  hurt. More likely the flipped voids look more like dense targets in other ways (a strong late
  echo). That's a guess, and it's untested.
- **The box slide is untouched**: the box still starts about half a box height below the top.

### The downstream arms on A9 folds

I reran the A5 envelope arm, the A6 physics-label arm (25 + 25 models each) and the occlusion
test on the geometry folds, all bootstrapped on the 16 groups. 800 MHz, A4 verdict rule:

| arm | H1a, hit | H1a, IoU 0.5 | mirror D, hit | mirror D, IoU 0.5 | H1a / D verdict |
|---|---|---|---|---|---|
| A3 labels (A9 main) | 0.103 [0.058, 0.141] | 0.76 | 0.024 [-0.022, 0.061] | 0.60 | supported / box-confounded |
| A5 envelope | 0.105 [0.046, 0.149] | 0.93 | 0.017 [-0.020, 0.051] | 0.69 | supported / box-confounded |
| A6 physics labels | 0.042 [0.004, 0.079] | 0.70 | 0.014 [-0.024, 0.047] | 0.60 | box-confounded / box-confounded |

On the A2 folds the envelope arm had H1a hit 0.070 and the A6 arm 0.075; both were box-confounded.

- **A5 holds.** Taking the sign out of the input changes nothing: same verdicts, same numbers
  within the noise, and the box still slides (top shift at r = -0.3 of 0.62 box heights in
  limestone, 0.53 in dry sand, against 0.57 and 0.38 with the signed input). Whatever the
  detector uses on dense targets, it isn't polarity.
- **A6 moves the detection gap under the bar.** With labels drawn from the target's own velocity
  the column-hit gap drops to 0.04, below the 0.10 minimum effect, so H1a goes back to
  box-confounded. The IoU 0.5 gap stays at 0.70 and the mirror D at 0.60: the detector still
  boxes the wrong part of a dense target even when the labels are physically right. So the
  "supported" H1a on the main arm partly rides on the label convention; the mislocalization
  doesn't. I'll report both and lead with the mislocalization, which survives every arm.
- **Occlusion gets cleaner, not weaker.** Same procedure as before, A9 void detectors (seed 0),
  each fold on its own held-out cells (`results/tables/occlusion_void_a9.csv`):

| target | median drop, mask base | median drop, mask top | base hurts more | one-sided sign test |
|---|---|---|---|---|
| r = -0.2, both hosts | 0.046 | -0.004 | 51 of 64 cells | p = 9e-7 |
| r = -0.3, both hosts | 0.049 | 0.000 | 50 of 64 cells | p = 4e-6 |
| r = -0.3, limestone | 0.076 | -0.002 | 31 of 32 cells | p = 8e-9 |

  The direction is the same and the tests are at least as strong. The drops are smaller (0.05
  against 0.08 to 0.12 on A2 folds), and masking a void's top echo now costs more (it keeps 67%
  of its score against 89%). My reading: without a twin in training the detector leans more on
  the echo it was trained to box, the top of a void, and on a dense target that echo still carries
  nothing. Still one seed per fold, still exploratory.

## A10: a second detector family gives the same answer (2026-12-06)

Section 5 promised two architecture families, and until now only YOLOv8n had run. A10 trains
RT-DETR-l (ultralytics, COCO-pretrained, a transformer detector with about 32M parameters against
YOLOv8n's 3M) on the A9 folds, `void` and `rm020`, 5 folds x 5 seeds, everything else unchanged.
Driver `scripts/a10_rtdetr.sh`; I paused it at 30 of 50 models on 2026-12-05 and it resumed from
there (finished runs are skipped).

| 800 MHz, A9 folds | YOLOv8n | RT-DETR-l |
|---|---|---|
| H1a, column hit | 0.103 [0.058, 0.141] | 0.122 [0.069, 0.161] |
| H1a, IoU 0.5 | 0.76 | 0.80 [0.68, 0.87] |
| mirror D, column hit | 0.024 [-0.022, 0.061] | 0.017 [-0.003, 0.038] |
| mirror D, IoU 0.5 | 0.60 | 0.62 [0.52, 0.69] |
| verdicts H1a / D | supported / box-confounded | supported / box-confounded |
| box top shift at r = -0.3, limestone / dry sand | 0.57 / 0.38 | 0.63 / 0.34 |

(Summary `results/tables/transfer_h1_summary_a10_geomclust.json`, box diagnostic
`results/tables/box_placement_void_a10.csv`.)

Against the registered reading: both verdicts match and the box shift has the same sign, so the
finding is **architecture-agnostic**. A transformer detector with ten times the parameters
does the same thing: it finds dense targets about as well as YOLO does (column-hit AP 0.81 to 0.89
at r = -0.2), boxes them half a box height too deep, and shows no sign effect at detection level.

Two things that differ, for the record:

- RT-DETR is noisier on empty ground: 2.98 false positives per null image at confidence 0.25,
  against 0.25 for YOLOv8n. That's the 300 fixed queries showing; it doesn't touch the H1
  estimates, which are AP differences on target images.
- Its predictions are about 40 times larger (300 boxes per image survive the 0.001 floor), so the
  16-group bootstrap took 1 h 50 min against 2 min for YOLO. Worth knowing before a third family.

A8 on the A9 detectors. The A9 rule says every downstream number moves to the new folds, and
A8 still used the A2 void detectors, so I reran it with the 25 A9 ones
(`python -m src.models.a8_real_anchor --cond void_a9 --suffix _a9`,
`results/tables/a8_real_anchor_a9.csv`). Nothing changes in kind: bone beats host on 2 of 5
pairs (p = 0.81, was 3 of 5), bone scores 0.004 to 0.09 against 0.89 on the detectors' own
synthetic voids, P2 still has no author-read dense bone to test, and the P3 reference is still
split 4 to 4. That's paper figure F5 (`src/visualization/plot_a8_anchor.py`), which shows the
Schettino crop (CC BY 4.0) and the Garilli pairs as scores only.

All four arms are now in T1 and F2 to F4 (`results/figures/paper/`, built by
`python -m src.visualization.paper_figures`).

## The secondary metric I registered and forgot (2026-12-06)

Running the integrity checklist on the final state turned up a gap: experiment_03 section 4
registers recall at 0.1 false positives per image as the secondary metric, and T1 was supposed to
carry it next to mAP. I never computed it. `recall_at_fppi` existed in `transfer_stats.py` but
nothing called it.

It's now `RecallAtFPPI`, a subclass of `APMetric` that reuses the same one-pass matching and
weighted cumulative sums, so 10,000 geometry-group draws per arm take minutes. In a draw the image
count, and so the false-positive allowance, scales with each group's multiplicity. Tests check it
against the plain function to 1e-12. Run with `analyze_transfer --cluster geometry --metric recall`;
the table is T1b (`results/figures/paper/t1b_recall_by_arm.md`).

Column hit, 95% intervals:

| arm | H1a | mirror D |
|---|---|---|
| A9 YOLOv8n | 0.31 [0.07, 0.40] | 0.20 [-0.05, 0.22] |
| A9 envelope | 0.23 [0.08, 0.33] | 0.06 [-0.08, 0.11] |
| A9 base-echo labels | 0.05 [-0.02, 0.16] | 0.03 [-0.06, 0.09] |
| A10 RT-DETR-l | 0.29 [0.14, 0.41] | 0.02 [-0.04, 0.10] |

It tells the same story as AP. There's a transfer gap at column hit on both detector families and
on the sign-free envelope input, no mirror difference whose interval clears zero, and the gap is gone
with base-echo labels. The effects are bigger in recall units because recall at a fixed false-positive
budget is a single operating point, and the void-trained detector's dense-target scores sit right
around it. At IoU 0.5 the void-trained recall is close to zero, so those differences (0.85 to 1.00)
mostly restate the box slide.

Two things I'm keeping honest about. The 0.10 bar was registered for AP, so T1b carries no verdicts.
And the A9 main-arm mirror D has its point at 0.20 with the interval [-0.05, 0.22], almost at the top:
the bootstrap distribution is skewed because a few geometry groups carry most of the recall swing.
I read that as "not clear of zero", same as the AP verdict.

### Integrity check on the final state (2026-12-06)

Checklist from `.claude/skills/research-integrity-check`, run on H1a to H1d, A5 to A10, before drafting.

| item | result | evidence |
|---|---|---|
| Pre-registered | PASS after fix | recall@0.1 FPPI was registered and missing; now computed (T1b). Every other deviation is dated in experiment_03 section 11 |
| Controlled | PASS | mirror pairs vary only the sign of r; envelope arm (A5) removes sign; A6 changes only labels; A10 only the detector |
| Leak-free | PASS | A9 folds: 16 geometry groups, 0 straddle train and test; every arm has 25 prediction files on A9 folds |
| Uncertainty | PASS | 5 folds x 5 seeds, 16-group cluster bootstrap with 10,000 draws, effect sizes against a registered 0.10 bar |
| Physics-grounded | PASS | fidelity gate passed after A1 and the D4 fix (milestone 2); permittivities and sources in experiment_03 and `papers/sources.md` |
| Scoped | PASS | claims are about controlled synthetic transfer; H1d says detection on published radargrams is not supported |
| Reproducible | PASS | scripts and seeds in the repo, CI runs lint and 213 tests; the GPU runs stay on the 5090 |
| Logged | PASS | this note, the research log and the experiment_03 amendment log |
| Honest about negatives | PASS | the polarity hypothesis did not hold; README and T1 say so, and A6 shrinking the gap to 0.04 is in the headline |
| Voice | PASS after fix | README "robust finding" reworded; no em or en dashes in the touched docs |

Feeds T1, T1b and F1 to F5. The one thing a reviewer can still push on is that the column-hit H1a
verdict depends on the label convention (A6); that goes in the paper as a stated limitation, not a
footnote.

## Things that bit me (for future-me)

- No compiler and no admin rights. The prebuilt gprMax 4 wheel plus OpenCL got around both.
- The GPU is slower than the CPU on small 2D grids. Don't assume GPU equals faster for FDTD.
- First polarity readout used the wrong reference pulse, and the first fit was in seconds. Both
  were caught by looking at the figures before trusting the table.
- The per-trace `.h5` files get deleted by gprMax's own `merge_files(removefiles=True)` after each merge.

## P1: is 16 groups enough for the bootstrap? (2026-12-06, post hoc)

A reviewer can fairly say that a percentile bootstrap over 16 geometry groups may under-cover. I
logged a check in experiment_03 (P1) before running it, and it can't change a registered verdict.
For every A9 arm, H1a and mirror D at IoU 0.5 and column hit: leave one group out, a group-level
sign-flip test (10,000 random flips plus the identity; the exact 2^16 enumeration was too slow for
RT-DETR and I switched before seeing any number, also logged), and BCa intervals next to the
percentile ones. Code `src/models/small_cluster_check.py`, tests in
`tests/test_small_cluster_check.py`, table `results/figures/paper/s_small_cluster_check.md`. The
point estimates reproduce T1 to every digit.

What it says:

- **No interval reading changes.** Every estimate whose percentile interval excludes zero also has
  a sign-flip p under 0.05, and every one whose interval includes zero has p well above it (mirror D
  at column hit: 0.32, 0.46, 0.56 and 0.16 across the four arms). BCa moves no interval across zero.
- **BCa shifts the intervals up a little.** The bootstrap distributions are skewed (bias z0 about
  0.2 to 0.35), so BCa puts H1a at column hit at [0.069, 0.157] on the main arm against [0.058,
  0.141]. That makes the gaps look slightly more certain, not less. The percentile intervals were
  the conservative ones here.
- **The A6 arm is the closest call.** H1a at column hit with physics labels has p = 0.048 and a BCa
  interval of [0.012, 0.098]. Still clear of zero and under the 0.10 bar, so still box-confounded.
- **The main and envelope H1a at column hit sit on the bar.** That's what the check flags. Their
  points are 0.103 and 0.105, and dropping one group, limestone at 20 cm depth and 5 cm radius,
  takes them to 0.093 and 0.087. The gap is clearly not zero (p = 0.0002 and 0.0014), but whether it
  clears 0.10 depends on one group. RT-DETR stays over the bar whichever group goes (0.112 to 0.135).
- **Mirror D doesn't depend on any one group.** At IoU 0.5 it stays at 0.58 to 0.70 with any group
  dropped; at column hit it never leaves 0.04.

So the small-cluster concern doesn't touch the main finding: the mislocalization (IoU 0.5) and the
absence of a sign effect (column hit D) are stable under every check. It does sharpen something I
already said. The detection-level gap is real, but "it clears 0.10" is a statement about a gap of
about 0.10, and the paper should report it as a gap of about 0.1 that is clearly above zero, not as
a comfortable pass. That goes into section 6 and the limitations of the draft.

## A11: the lens doesn't need a circle (2026-12-07)

Registered as A11 in experiment_03 before any shape ran. Same 2D setup as A1 (800 MHz, top 8 cm
down, 10 cm thick through the top), 1 mm grid, eight dense shapes plus a flat slab as the control.
Code `src/data/lens_shape_check.py`, table `results/tables/a11_lens_shape.csv`.

| Shape | base over top, 4 dense cases | keeps the lens |
|---|---|---|
| circle (#cylinder) | 1.46 to 1.95 | 4 of 4 |
| ellipse 2:1, flat | 1.22 to 1.41 | 4 of 4 |
| ellipse 4:1, flat | 1.04 to 1.63 | 4 of 4 |
| ellipse 1:2, standing | 1.91 to 2.43 | 4 of 4 |
| blobs 1 to 3 | 1.20 to 2.39 | 4 of 4 each |
| slab | 0.72 to 0.73 | 0 of 4 |

- S0 (the slab shows no lens) passes, so the readout can say no. The slab sits right on the paraxial
  ray estimate (0.70 to 0.71), which is the one case ray optics should get right.
- S1 supported: every rounded shape keeps the lens. S2: the 4:1 ellipse keeps it too, though its
  weakest case (limestone, r = -0.2) is only 1.04.
- C1 passed, but it turned out to test less than I meant. The circle written as 1 mm rows gives
  exactly the circle's numbers, because gprMax's #cylinder also fills cells by their centres. So
  the rows and gprMax build the same grid.
- Timing within 0.25 T in all 36 cases (worst -0.25 T), top sign flipped against the void in all.
- Movie: `results/figures/showcase/wavefield_shapes.gif` (circle, 4:1 ellipse, blob 1, slab; panels
  picked before any number was read).

## A12: gprMax against the exact answer (2026-12-07)

Registered as A12. A circular cylinder under a line source has an exact Bessel and Hankel series,
so I compared gprMax with it in a full space (no ground surface), same pulse samples, same readout.
Code `src/data/exact_cylinder_check.py`, table `results/tables/a12_exact_cylinder.csv`, figure
`results/figures/paper/s_a12_exact_cylinder.png`.

- Code checks first: extra series terms change nothing (15 terms already agree to 1e-8, the code uses
  60 or more), a target with the host's own properties scatters nothing, and an asymmetric
  source and receiver swap gives the same trace. My first version of the null check left the
  target lossless in a lossy host and the swap check used a symmetric pair, so both were weaker than
  they looked. I fixed both before running anything.
- V1: correlation 0.9998 to 1.0000 in 6 of 6. V2: the exact series alone gives base over top 1.36 to
  1.77 for dense targets, 4 of 4. V3: gprMax within 0.3% of the exact value, 4 of 4. The peak
  amplitudes agree to 0.4% as well, which I didn't even test for.
- At 2 mm, the A1 grid, correlation stays at or above 0.996 and base over top within 0.4%.

So the lens is physics, not a gprMax artifact, and the A1 grid reproduces it. Meep was the
original plan for a second solver but it needs Linux; the exact series is the better test anyway.

## A13: a real fossil bone doesn't behave like the cylinder (2026-12-07)

Registered as A13. The Smithsonian's CC0 scan of USNM V18254, a mosasaur vertebra, voxelised at 1 mm
(189.24 cm^3 against the mesh's 189.29), laid flat by its principal axes, top 13 cm down, under the
GSSI-like antenna and the 3D dipole from A7. Code `src/data/real_bone_check.py`, table
`results/tables/a13_real_bone.csv`, picture `results/figures/showcase/a13_bone_scene.png`.

One slip before running: my registration said the top on the line under the antenna was 13 cm. It's
13.9 cm there; the 13 cm point is off to the side. I logged the correction before any bone model ran.

- **B1 fails**: base over top > 1 in 2 of 8 GSSI cases (0.24 to 1.33), 2 of 8 with the dipole. The top
  sign still flips against the void in all 16.
- The base timing misses by +0.29 to +1.04 T, always late. Under the antenna there's only 3.5 cm of
  bone, and the strong late echo comes from the thicker centrum around it, so the registered window
  often sat on a trough.
- Exploratory, post hoc and labelled as such: taking the largest echo anywhere after the top, it is
  0.76 to 1.35 times the top, above it in 6 of 8, arriving 1.1 to 1.7 ns after the top.

What I take from it: A11 and A12 settle the mechanism for rounded targets on the scale of the A1
cylinder. A real vertebra that's thin under the antenna gives a late echo about as strong as its
top, not the clean base-dominated return. The paper has to say that the lens is shown for targets
like the A1 cylinder, and that for a real bone the picture is mixed. That's a fair limit, and it
came from the first real shape I tried.

### The B-scan over the bone (2026-12-07, reported only)

32 traces at 12 mm along the bone with the GSSI-like antenna in limestone, null, void and dense
(`real_bone_check bscan`, `src/visualization/plot_a13_bscan.py`, `results/figures/a13_bscan.png`,
paper A Figure A7). With the empty ground subtracted the void gives one hyperbola. The dense bone
gives a top hyperbola of the opposite sign and a second one 1.65 ns later, 1.3 times the top's
envelope at the apex trace, then ringing. That apex number matches the A13 A-scan for the same case
(1.33), so the picture and the table agree. Nothing was decided from it.
