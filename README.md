# paleo-gpr-ml

[![CI](https://github.com/BattleTaco/paleo-gpr-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/BattleTaco/paleo-gpr-ml/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24914375.svg)](https://doi.org/10.5281/zenodo.24914375)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![Papers: 1 under review, 2 arXiv preprints submitted](https://img.shields.io/badge/papers-1%20under%20review%20%C2%B7%202%20on%20arXiv-orange.svg)
![Pre-registered](https://img.shields.io/badge/experiments-pre--registered-success.svg)

Testing whether subsurface anomaly detectors transfer from voids and utilities to
fossil-like targets, and if not, characterizing exactly why.

## At a glance

Two studies of the same question: when a detector moves to new data, what does it actually
key on? Every experiment was pre-registered in git before it ran, and every number below
regenerates from this repo.

<table>
<tr>
<td width="50%" valign="top">

**Simulated radar: the detector boxes the wrong echo**

![A radar pulse meets a void and a dense, bone-like cylinder](results/figures/showcase/wavefield_lens.gif)

A dense, bone-like target acts as a lens and focuses the pulse onto its base, so its
strongest echo comes from the bottom, not the top. A detector trained on voids still finds
it but boxes that base echo: AP at IoU 0.5 drops from 0.93 to 0.19 to 0.28, while column-hit
AP stays at 0.81 to 0.93, so it still points at the right spot. A sign control shows the
polarity flip I expected to matter isn't the cause.

</td>
<td width="50%" valign="top">

**Museum photos: the model learns the museum**

![Full photo, then cutout, then outline for 8 Triarthrus specimens from two museums](results/figures/showcase/museum_views.gif)

On about 8.6K openly licensed fossil photos from six museums, frozen DINOv2 and SigLIP 2 probes lose about
0.3 balanced accuracy on a museum they never saw. Cutting the fossil out keeps 83 to 86% of
the museum signal, and the outline alone still carries most of it, largely as elongation.

</td>
</tr>
</table>

| | Radar study | Museum photo study |
|---|---|---|
| Data | 800 gprMax B-scans, void-like to bone-like | ~8.6K CC0 and CC BY 4.0 photos from 6 museums (GBIF) |
| Models | 225 detectors: YOLOv8n and RT-DETR-l, 5 seeds | Frozen DINOv2-large and SigLIP 2, linear probes |
| Headline | Finds bone, boxes the base echo (echo geometry, not polarity) | Names the museum, even from the outline |
| Paper | *Journal of Applied Geophysics*, under review; arXiv preprint submitted | arXiv preprint submitted (cs.CV); journal submission in progress |
| Details | [Results](#results-so-far), [note 15](docs/notes/15_gprmax_on_5090.md) | [Museum thread](#second-thread-museum-specimen-photos) |

Regenerate the animations with `python -m src.visualization.showcase`,
`python -m src.visualization.wavefield_movie --no-run` and
`python -m src.visualization.museum_views_gif --data-dir <photo dir>`.

**Author:** Michael Ramirez (sole author)
**Status:** active. Radar side: the controlled transfer study (experiment 03) has its
pre-registered verdicts on leak-free folds (A9, 2026-12-05): a void-trained detector
does lose dense targets (a 0.10 gap at detection level, 0.04 with base-echo labels), but polarity is not what
causes it; echo geometry is. That holds with a real antenna model too. On published
fossil radargrams the detector doesn't find bone, and no published case has the dense
bone the study is about, so the real-data question stays open. A leak check on the
cross-validation folds changed two verdicts (below, and note 15). A second detector
family, the transformer RT-DETR, gives the same verdicts (A10). Later checks: a thickness sweep
maps where the polarity readout fails (note 16), the lens holds for other rounded shapes (A11),
gprMax matches the exact cylinder solution (A12), and a scanned mosasaur vertebra gives a late
echo about as strong as its top, not clearly stronger (A13).
Photo side: pre-registered experiments 04 to 13 on real museum specimen photos (December
2026). Frozen vision models name the museum that photographed a fossil, from the setup and
from the fossil's shape, and it isn't which genera or species the museum holds.
**License:** MIT (code). Code releases on Zenodo: v1.0-paper-a (paper A)
[doi:10.5281/zenodo.24914376](https://doi.org/10.5281/zenodo.24914376), v1.1-paper-b (paper B)
[doi:10.5281/zenodo.24921988](https://doi.org/10.5281/zenodo.24921988), v1.2 (both papers as submitted)
[doi:10.5281/zenodo.24955059](https://doi.org/10.5281/zenodo.24955059). Paper A data on Zenodo, CC BY 4.0:
[doi:10.5281/zenodo.24913603](https://doi.org/10.5281/zenodo.24913603)

## The claim being tested

A detector trained on voids and utilities should fail on fossil-like targets
because the dominant reflection polarity inverts. High-permittivity bone reflects
negative at the top interface where a low-permittivity void reflects positive, and
the bone contrast is roughly 1.7x weaker in dry sand.

That mechanism is not speculation. It came out of a 1D forward model before any
deep learning was involved (`docs/notes/08_forward_model_1d_validation.md`). The
hypothesis promotes it into a claim about machine learning transfer, which is the
part that is actually novel.

Four sub-hypotheses, each with its falsification condition written down before
anything was run, are in `docs/notes/09_research_hypothesis.md`. One of them treats
a null result on real data as a publishable finding.

I retired my original "first ML approach to fossil GPR prospecting" framing after a
literature pass. Void and utility detection is already a published open benchmark,
and "first to do X" dies the moment a reviewer finds one paper I missed. The
defensible contribution is characterizing the domain shift.

## Results so far

### Headline: the detector finds the bone, then boxes the wrong echo

![Polarity vs detection transfer, controlled gprMax study](results/figures/showcase/hero.png)

The claim above, as pre-registered, is **not supported** on the controlled set. I
simulated 800 gprMax B-scans sweeping the target's reflection coefficient from
void-like to bone-like (64 geometry cells at 800 MHz, two hosts) and trained 75
YOLOv8n detectors under 5-fold cross-validation with 5 seeds. The folds group every
shifted copy of a geometry together (A9): my first folds leaked near twins between
train and test, and fixing that changed two verdicts. All numbers here are on the
leak-free folds.

- Physics reads the sign perfectly: the top echo flips at r = 0, and a plain
  matched-filter reader got the sign right on 576 of 576 images.
- The void-trained detector's AP at IoU 0.5 collapses on bone-like targets (from 0.93 at
  r = +0.3 to 0.19 to 0.28 at r = -0.2). It mostly still puts its box in the right place:
  column-hit AP stays at 0.81 to 0.93.
- There is a real transfer gap at detection level: a detector trained on dense targets
  beats it by 0.10 [0.06, 0.14] at column hit on r = -0.2, just over the 0.10 bar I
  registered. But the sign control (same reflection strength, opposite sign) differs
  by only 0.02, with an interval over zero. Polarity isn't what costs the hits.
- The reason is the target, not the sign. A dense cylinder acts as a lens and
  focuses energy onto its base, so its strongest echo is the base echo, and that is
  what the detector boxes.
- A control trained on envelope images, which carry no sign at all, gets the same
  verdicts and the same detection gap (0.105). What's left is echo geometry, not polarity.
- It isn't my label boxes. Boxes that run down to the base echo, with the detectors
  retrained on them, still leave the IoU 0.5 gap at 0.70. With those labels the
  detection-level gap shrinks to 0.04, under the bar. The mislocalization holds under both
  labelings; the hit gap partly depends on how boxes are drawn.
- It isn't YOLO. RT-DETR-l, a transformer detector ten times the size, gets the same
  verdicts, the same detection gap (0.12) and the same box slide.
- It isn't the idealized source. Under 3D models of a GSSI 1.5 GHz-like and a MALA
  1.2 GHz-like antenna the base echo still beats the top on every dense case, and the
  detectors still fail to box the top echo alone.
- It doesn't reach real data yet. On published fossil radargrams (Schettino et al. 2024,
  Garilli et al. 2023) the void-trained detector scores bone no higher than bare host
  (bone beats host on 2 of 5 pairs, p = 0.81), and none of those bones is read as denser than its host.

![A void-trained detector stepped from void-like to bone-like](results/figures/showcase/r_sweep.gif)

Verdicts used a bootstrap over the 16 geometry groups (10,000 draws) and a column-hit
check registered before training. Full write-up: `docs/notes/15_gprmax_on_5090.md`;
protocol and amendments: `docs/experiments/experiment_03_transfer.md`. Regenerate
both figures with `python -m src.visualization.showcase`.

### Physics baseline, zero learned parameters

A Ricker-pulse matched filter that reads reflection polarity from normalized
cross-correlation. Built deliberately before any deep learning: if a CNN cannot
beat a plain matched filter, the extra complexity has not earned its place.

| target | eps | detected | polarity | expected |
|---|---|---|---|---|
| void | 1.00 | yes | +1 (void-like) | +1 |
| bone | 9.00 | yes | -1 (bone-like) | -1 |
| anti-bone (control) | 1.78 | yes | +1 (void-like) | +1 |
| null (no contrast) | 4.00 | no | 0 | 0 |

The anti-bone row is the one that matters. It carries bone's contrast magnitude
with a void's sign, and the filter groups it with the void. The baseline keys on
polarity, not amplitude, which is the causal control for the hypothesis.

Noise sweep: 300 trials per level. Detection holds near 1.0 until noise reaches
roughly 0.65 to 0.7 of signal peak, while polarity accuracy stays flat well past
that. Details in `docs/notes/11_polarity_baseline.md`.

The table above is the 1D version from June, with the old fixed-eps classes (bone at eps 9).
The 2D readout on the A1 sweep is the 576 of 576 in the headline.

### Learned detection on the real infrastructure benchmark

Early baseline (June 2026, experiment 02, note 06) on the public cavity and utility B-scans,
before any synthetic data. This is the detector family the transfer study starts from, not a
transfer result.

| model | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|
| YOLOv8n (2-class: cavity, utility) | 0.581 | 0.296 |
| YOLOv8n (binary: anomaly) | 0.600 | 0.312 |

### Second thread: museum specimen photos

Same question on real data: does a model learn the fossil, or the setting it was captured
in? Here the setting is the museum that photographed the specimen. About 8.6K fossil photos
from GBIF (CC0 or CC BY 4.0, per photo), six museums, frozen DINOv2-large and SigLIP 2 embeddings, a linear probe,
and 95% bootstrap CIs over specimen groups. Each experiment was pre-registered in
`docs/experiments/` before it ran.

| Experiment | Question | Result |
|---|---|---|
| 04, museum shortcut | Does class accuracy hold on a museum the probe never saw? | No. Balanced accuracy over 15 classes falls from 0.76 to 0.47 (DINOv2) and 0.77 to 0.44 (SigLIP 2) |
| 05, edge blanking | Is the museum style mostly in the photo border (rulers, labels, color charts)? | The border carries it, but blanking it does not help transfer. The museum is still readable from the middle 70% |
| 06, museum erasure | Does erasing the museum directions from the embedding (LEACE, written in NumPy) help? | No. Slightly worse on DINOv2 than erasing random directions, no change on SigLIP 2 |
| 07, genus matched | Is it just that museums hold different fossils? | No. Comparing museums on the same genus (47 genera), the museum is still easy to tell apart |
| 10, cutout | Is it the background? | Partly. The background alone keeps all of the museum signal, and the fossil cut out on white still keeps 83 to 86% of it |
| 10b, 10c, outline | What in the cutout? | Gross shape, largely elongation. Smoothing the outline keeps 93 to 96%, and a box-free segmenter measures the same elongation |
| 11, species matched | Is it which species a museum holds? | No. Inside one species the museum is named as well as inside its genus (96 to 100%) |
| 12, locality matched | Is it where the fossils were collected? | Not decided: 7 cells against a guard of 8. The numbers (100 and 101%) point the same way |

Experiments 08, 08b, 09 and 09b failed their annotator or mask gates and are reported as
such in notes 21 to 24.

![Share of the museum signal each control keeps](results/figures/museum_photo_summary.png)

What I can claim: frozen embeddings of museum fossil photos carry strong museum identity,
and a classifier trained on them loses about 0.3 balanced accuracy on a museum it hasn't
seen. The museum is readable from the setup alone and from the fossil alone; in the fossil,
much of it is gross shape. It isn't which genera or species a museum holds. What I can't
claim is why the fossils differ in shape between museums: preparation, completeness and
which pieces get photographed are all still open. Experiments 11 and 12 are almost all
FMNH against YPM. Full write-ups are notes 16 to 29 in `docs/notes/`, and a draft of the
paper section is `docs/paper/museum_photos_section.md`.

## Controlled synthetic benchmark

`configs/synthetic_a1_full.yaml` drives a gprMax generator
(`src/data/generate_gprmax_models.py`) that holds scene geometry, depth, host medium and
target geometry constant and varies only the target permittivity. Every geometry cell is
simulated ten times: a void, then a sweep of the reflection coefficient r from +0.30
(void-like) through 0 (no contrast) to -0.30 (denser than the host), set relative to each
host so the mirror pairs (+r, -r) have equal strength and opposite sign. Two hosts (dry sand,
eps 4; limestone, eps 8.4 from Garilli's velocities), 40 cells each, 800 B-scans, manifest in
`data/processed/synthetic/a1_full/manifest.csv`. The fidelity gate (Schettino's porous-bone
sign sequence, mirror amplitudes, an exact 1D check) passed before any training (note 15).

The point is to isolate the variable. If the void-trained detector drops on dense targets,
the mirror pairs tell you whether that is polarity, contrast magnitude, or just
"synthetic looks different." The first design, four fixed classes (void, bone at eps 9, a
magnitude-matched anti-bone, null) in `configs/synthetic_controlled.yaml`, was replaced by the
sweep in amendment A1 after Schettino's bone turned out to be the low-eps case.

## What is not yet established

- **The radar findings are synthetic.** The anchor on real fossil GPR is done (A8, note 15):
  five crops digitized from published figures, and the void-trained detector scores bone no
  higher than bare host. None of those bones is read as denser than its host, so the dense-bone
  box slide, the main controlled finding, can't be checked on published data. Closing that needs
  raw field data over bone with a known permittivity contrast.
- **Two threads, not one data set.** The photo experiments ask the same shortcut question on
  real data, but they are no evidence about radar.
- **The early fossil-image classification numbers in `results/tables/baseline_results.csv`
  have not had validity work.** ResNet18 reports 99.5% test accuracy with a
  train-val gap of exactly 0.0, which is the shape of a leak rather than a result.
  Treat that table as unaudited until it is re-run. It is unrelated to the GPR
  hypothesis above.
- No claim is made about beating published void/utility detectors on their own
  domain. That problem is solved and public.

## Layout

```
src/data/          forward model, gprMax generation, GBIF downloads, preprocessing, splits
src/models/        polarity matched filter, detectors, transfer analysis and bootstrap
src/vision/        photo track: embeddings, masks, probes (experiments 04 to 12)
src/visualization/ figure generation
configs/           experiment configs, including synthetic_a1_full.yaml
docs/notes/        numbered research log, 00 through 29
docs/experiments/  pre-registrations: 01 baseline, 02 detection, 03 transfer, 04 to 12 photos
docs/paper/        paper outline and section drafts
results/           tables, figures, per-experiment result JSONs
tests/             physics, generator, statistics and probe tests
notebooks/         exploration (nothing load-bearing)
```

Start with `docs/notes/09_research_hypothesis.md` and the amendment log in
`docs/experiments/experiment_03_transfer.md` (section 11): the hypothesis as first written, then
every dated change to it. The paper plan is `docs/paper/outline.md`.

## Reproducing

Everything from experiment 03's A1 sweep on, and every photo experiment, ran in the repo
`.venv` (Python 3.13, CUDA 13 torch, RTX 5090). Its exact versions are in
`requirements-5090.lock.txt`. The conda lock is the older June environment.

```bash
python -m venv .venv
pip install -r requirements-5090.lock.txt --extra-index-url https://download.pytorch.org/whl/cu130
pip install -e . --no-deps
python -m pytest tests/
python -m src.data.run_forward_model_validation
python -m src.models.run_polarity_baseline
```

gprMax scene generation is the expensive step and is driven by
`src/data/generate_gprmax_models.py` with `configs/synthetic_a1_full.yaml` (note 15 has the
run commands and timings). Each photo experiment's commands are in its pre-registration.

## References

The infrastructure dataset is the published Morocco utilities/voids/intact set
(2,239 images; Mojahid, El Ouai, El Amraoui, El-Hami and Aitbenamer, *Data in Brief* 59, 111338 (2025), doi:10.1016/j.dib.2025.111338; data CC BY 4.0, doi:10.17632/ww7fd9t325.1). Bone permittivity
range follows Schettino et al. Full literature matrix in
`docs/reference/literature_matrix.md`.
