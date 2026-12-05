# H1d, the real-fossil anchor: plan (2026-12-04)

Status: registered as A8 in experiment_03 (2026-12-05); the registration there supersedes the draft below. No real crop has been digitized or looked at as data yet
(`papers/figures/` is empty). Only figure captions and licences were read to write this.

## Why it matters

Everything in experiment_03 so far is synthetic. The first thing a reviewer will write is
"says nothing about real fossils". H1d is the answer, and it's the main open question of the paper.

## What the controlled study changed

H1d as registered asks whether a polarity-adapted detector beats the void-trained one on real bone.
The controlled result (note 15) is that polarity adaptation isn't the lever: the void-trained
detector already finds dense targets (column hit) and fails on box placement, because the
lens-focused base echo outshines the top. So H1d should test what the controlled study actually
predicts on real data. That rewrite has to be registered (amendment A8) **before** any crop is
seen, like every amendment so far.

Draft predictions for A8 (to be finalized when it's registered):

1. **Detection:** the void-trained detector fires at the interpreted bone position (column hit)
   on real bone crops above its rate on host-only crops from the same profiles.
2. **Box placement:** where a source paper reads the bone as denser than its host (r < 0), the
   top box sits below the interpreted bone top, by roughly the lens delay 4R sqrt(eps_t)/c.
   Where it reads the bone as void-like (Schettino's porous whale bone, r > 0), no slide.
3. **Physics reading:** Cbase's sign agrees with the source paper's own polarity reading.

Per-crop results are reported descriptively, with a one-sided sign test where N allows. If no
r < 0 real crop exists, prediction 2's dense half is reported as untestable, not as support.

## Sources and what may be committed

| Source | Licence | Radargrams | Commit crops? |
|---|---|---|---|
| Schettino et al. 2024, Remote Sensing 16(20) 3858, doi:10.3390/rs16203858 | CC BY 4.0 | Figs 7 to 12 (400 and 200 MHz, Ica Desert whale; bones annotated in 10 to 12), Fig 14 (Dinosaur Ridge, Colorado) | yes, with attribution |
| Garilli et al. 2023, Cretaceous Research 150 105582, doi:10.1016/j.cretres.2023.105582 | Elsevier, all rights reserved | Figs 5 to 7 (2 GHz, theropod in hard limestone; Fig 6 migrated, Fig 7 Hilbert) | no: keep local and gitignored, commit only derived numbers |
| Tinelli et al. 2012, Comptes Rendus Palevol 11 445, doi:10.1016/j.crpv.2012.04.002 | Elsevier | sirenian bones, 200 MHz | PDF not in repo; same rule as Garilli |

Fig 14 of Schettino needs a check of its own credit line before use, since the caption names a
different data owner.

## Steps

1. Register A8 in experiment_03 (the predictions above, made exact) and push it.
2. Digitize: crop each radargram from the PDF at full resolution; recover the time and distance
   axes from the tick labels; recover the amplitude colour map from the colour bar and map it to
   signed amplitude; record each figure's polarity convention from its direct wave or surface
   reflection, and flag figures without one "polarity-unreferenced" (our research report
   recommends exactly this). Log every crop in `papers/sources.md` with its side label (r > 0 or
   r < 0) from the source paper's own reading, before any detector sees it.
3. Resample each crop to the synthetic image grid (time per pixel, traces per pixel, the same
   time gain and clipping as `process_gprmax_output`), so the detector sees the scale it was
   trained on. Skip migrated and Hilbert-transformed figures for the detector (they aren't B-scans
   in its sense); use them only for cross-checks.
4. Run the 25 void-trained detectors (5 folds x 5 seeds) and Cbase; score predictions 1 to 3.
5. Write up in note 15 and experiment_03, with the limits stated: JPEG figures, processed data,
   unknown gains, tiny N.

## Known limits, stated up front

Published figures are processed (gain, filtering, sometimes migration), compressed, and chosen by
their authors because the target is visible. That's selection bias toward easy cases, and it
favours detection. Prediction 2 (box placement) is less exposed to it than prediction 1.
