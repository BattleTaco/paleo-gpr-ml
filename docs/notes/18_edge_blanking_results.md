# Experiment 05 results: the museum style is not just at the edges

**Date**: 2026-12-04
**Pre-registration**: `docs/experiments/experiment_05_edge_blanking.md` (every check, freeze hash
and number below is in its section 9 log)
**Code**: `src/vision/blank_views.py` (views and embeddings), `src/vision/edge_probe.py` (probe),
output in `results/experiment_05/`, log in `results/logs/exp05_probe.log`

## Question

Experiment 04 found a large museum shortcut (G = 0.29 and 0.32) but couldn't test a cause, because
the cutout masks failed their gate twice. This asks a narrower question with no masks: is the
museum style mostly in the outer band of the photo, where rulers, colour charts and labels sit?

## What I did

Same 3407 photos, groups and probe as experiment 04. Each photo embedded three ways: **full**,
**center** (outer 15% on each side set to flat grey) and **ring** (only that band kept, the
middle 70% x 70% grey). Both backbones saw the whole frame squashed to a square, no crop, so
DINOv2 could actually see the band. Bootstrap weights shared across views, so differences
between views are paired.

Before the run I checked the code on experiment 04's frozen vectors: it reproduced every
experiment 04 point estimate. The SigLIP 2 full view came out bit-identical to the experiment 04
freeze.

## Results

Class balanced accuracy over 15 classes, 95% CI over specimen groups. Chance 0.067 for A_in and
0.071 for A_out (only classes seen in training are scored), museum-only
baseline 0.145.

| | DINOv2 full | center | ring | SigLIP 2 full | center | ring |
|---|---|---|---|---|---|---|
| A_in | 0.743 | 0.733 | 0.610 | 0.765 | 0.734 | 0.557 |
| A_out | 0.442 | 0.435 | 0.167 | 0.444 | 0.442 | 0.144 |
| G | 0.301 | 0.298 | 0.443 | 0.321 | 0.292 | 0.413 |
| museum within class (P1) | 0.585 | 0.565 | 0.638 | 0.666 | 0.619 | 0.645 |

| Claim | DINOv2 | SigLIP 2 |
|---|---|---|
| E1, ring carries museum style | 0.638 [0.628, 0.647], supported | 0.645 [0.636, 0.655], supported |
| E2, blanking the band shrinks G | drop 0.003 [-0.008, 0.015], refuted | drop 0.029 [0.016, 0.042], inconclusive |
| E3, museum style left in the center | 0.565 [0.552, 0.577], supported | 0.619 [0.608, 0.629], supported |
| E4, same sign on both | supported by the rule, weak (DINOv2's drop is about 0) | |

## What it means

1. **The band is full of museum style.** From the edges alone a probe names the museum within a
   class about as well as from the whole photo, and better for DINOv2. That part was expected; it
   was the check that the manipulation does something.
2. **Taking it away doesn't help transfer.** A_out did not move on either backbone (-0.007 and
   -0.002). SigLIP 2's G shrank by 0.029, but only because A_in fell by 0.032: blanking the band
   took away some of what helped inside the training museums without helping on an unseen one. A
   smaller G for that reason is not a smaller shortcut.
3. **The museum is still readable from the middle 70%.** P1 on the center view is 0.57 and 0.62,
   barely under full. Whatever the probe uses to tell museums apart, most of it is near the
   fossil: the backdrop right behind it, the lighting, the camera, the props that reach in (see the
   YPM example in the section 9 log), or the fossils themselves differing by collection.
4. **The ring holds real class signal, and little of it travels.** Ring A_in is 0.56 to 0.61, far
   above the museum-only baseline (0.145). Ring A_out is 0.167 [0.153, 0.182] for DINOv2 and
   0.144 [0.131, 0.158] for SigLIP 2: above the A_out chance of 0.071, so some of it does carry to
   an unseen museum, but far less than inside the training museums. The band holds both fossil
   that reaches into it and setup that varies with class inside a museum (trays and scales sized
   to the specimen), and this experiment can't say which of the two carries what transfers.

Exploratory, no bar: DINOv2 without its center crop (this run) vs with it (experiment 04): A_in
0.743 vs 0.758, A_out 0.442 vs 0.472, G 0.301 vs 0.286, P1 0.585 vs 0.568. Seeing the whole frame
made DINOv2 a bit worse on unseen museums and a bit better at naming the museum, which fits the
crop having hidden some setup. Different runs, no paired CI, so I don't lean on it.

## Limits

- 15% is one band width, chosen in advance. Props that reach into the middle are not removed, so
  this tests "the edges", not "the props".
- Grey fill changes the photo as a whole. The A_out guard held, so it didn't break the probe, but
  it is not a natural photo.
- This can't split photo setup from collection content in the center. Only 3 genera have two
  museums with at least 5 specimen groups each in the current data (pre-registration section 7),
  so a genus-matched test needs a targeted download.

## Where this leaves the shortcut question

Nothing is ruled out yet. The cutout test in experiment 04 is untestable with the current
masks, not refuted, so background is still a live cause. Here, blanking the outer band didn't
raise A_out on either backbone (E2 refuted on DINOv2, inconclusive on SigLIP 2), so the band is not
where a fix for transfer lies, at least at this width. That is narrower than saying the band
plays no part in the shortcut. The museum stays readable from the middle, which points at setup
close to the fossil or content, without telling them apart. Two ways forward, both needing their own pre-registration:

- **Remove the museum from the embedding instead of from the pixels.** Project out the directions
  that predict museum within class (for example LEACE or iterative nullspace projection, fit on
  the training museums only) and check whether A_out rises. Needs no new data, and it attacks
  the shortcut directly whatever its source.
- **Genus-matched download** to measure how much of the museum signal is content.

`research-integrity-check`: pre-registered with all checks and the freeze logged before the run;
only the pixels change between views; splits by specimen group; 10,000-resample paired CIs;
no physics or field claim; code tested (`tests/test_edge_probe.py`); E2's mixed outcome and E4's
weak support stated as they are. No figure or paper table yet.
