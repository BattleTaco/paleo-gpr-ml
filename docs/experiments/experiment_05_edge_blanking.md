# Experiment 05, Where the Museum Style Sits: Edge Blanking (pre-registered)

**Date**: 2026-12-03
**Status**: Pre-registration. Written before any edge-blanked embedding exists and before any probe
in this experiment has run.
**Data**: the experiment 04 probe set, unchanged: `_groups/groups.csv` rows with `use = True`,
3407 photos in 3392 specimen groups, 15 classes, 6 museums (experiment 04, section 10).
**Rule I hold myself to**: thresholds and analysis below are fixed now. Any change made after
seeing results is logged in section 9 with a date and reason, and reported with the results.

What I have already seen, so nobody has to take my word for it: all of experiment 04 (note 16).
Full-view G is 0.286 for DINOv2 and 0.321 for SigLIP 2, and museum is predictable within class on
both. That is why this experiment exists, and it is also why its bars are not tuned on anything
new: nothing in this design has been run yet.

---

## 0. Purpose

Experiment 04 showed that a class probe on frozen embeddings loses about 0.29 to 0.32 balanced
accuracy when it meets a museum it never trained on, and that the museum can be read off the
embedding within a class. It could not say why. The cutout test (P3) died at the mask gate, twice.

This experiment asks a narrower question that needs no masks: **is the museum style mostly in the
outer band of the photo**, where rulers, colour charts, labels and the edge of the tray sit? I
blank that band with flat grey and see whether the gap shrinks. I also show the probe only that
band, as a check that it carries museum style at all.

What this can't settle, stated up front: whether the rest of the gap is photo setup (lighting,
backdrop right behind the fossil, camera) or collection content (each museum holds different
genera and localities). Section 7 explains why a genus-matched test does not fit in the current
data, and what it would take.

---

## 1. Views

Each photo is embedded three times. Only pixels change between views; photos, groups, splits,
probe and seeds are the same.

- **full**: the photo as downloaded.
- **center**: the outer band set to flat grey (RGB 128, 128, 128). The band is 15% of the width
  on the left and right and 15% of the height on the top and bottom, so the central 70% x 70%
  (49% of the area) stays.
- **ring**: the opposite. The central 70% x 70% set to the same grey, only the band stays.

Why 15%: rulers, scale bars and label cards in these collections mostly sit against an edge, and
fossils are mostly centred. I picked one width now and will not try others for the decision.

**Preprocessing, changed on purpose from experiment 04.** DINOv2's standard processor center-crops
224 of 256, so on a wide photo it already throws away most of the left and right band. That would
make "center" almost the same as "full" for DINOv2 and gut the ring view. So in this experiment
**both backbones see the whole frame, resized to a square without cropping**: DINOv2 at 224 x 224
(`do_center_crop = False`, size 224 x 224), SigLIP 2 at its standard 384 x 384, which already
works this way. The band is applied on the original pixels before resizing. Because DINOv2's
full view changes too, I re-embed the full view for both backbones and compare views only within
this experiment. Experiment 04's numbers are not mixed in.

---

## 2. Hypotheses and pre-registered decision rules

All accuracies are balanced accuracy. CI is a 95% percentile bootstrap, 10,000 resamples of
specimen groups (section 5). A_in, A_out, G and the P1 statistic are defined exactly as in
experiment 04, section 2, with the same eligibility floors.

| ID | Claim | Supported if | Refuted if |
|----|-------|--------------|------------|
| **E1** | The edge band carries museum style (manipulation check) | on **ring**, museum-within-class excess over chance (the P1 statistic) >= **0.20**, CI excludes 0 | < 0.10 or CI includes 0 |
| **E2** | The edge band is a cause of the gap | **G(full) - G(center) >= 0.03**, paired CI excludes 0, **and** A_out(center) >= A_out(full) - 0.02 | drop < 0.01 or its CI includes 0, with the A_out guard met |
| **E3** | Museum style is also inside the central 70% | on **center**, the P1 statistic >= **0.20**, CI excludes 0 | < 0.10 or CI includes 0 |
| **E4** | Not one model's quirk | E2's drop has the same sign on both backbones | the signs differ |

Between the bars is inconclusive, reported with the numbers. E1 to E3 are decided per backbone.

**The A_out guard in E2.** If blanking the band also cuts off fossil (big slabs, long bones), A_in
falls and G can shrink without any shortcut going away. A_out(center) must not drop by more than
0.02 for a shrinking G to count. If the guard fails, E2 is reported as **not interpretable**, not
as refuted, because the test broke rather than the idea. I also report how much A_in and A_out
move on their own.

**Reading the outcomes together.** E1 supported and E2 supported: the edge props are part of the
shortcut. E1 supported and E2 refuted: the band carries museum style, but the probe gets the same
style elsewhere in the photo, so removing it alone doesn't help. E1 refuted: the band carries
little museum style, so E2 is moot. E3 says how much museum style is left after blanking, which
bounds what any edge fix can do.

Why these bars: E1 and E3 reuse experiment 04's P1 bars and E2 reuses P3's drop and guard, so the
two experiments are on one scale. I set them before seeing any number from these views.

---

## 3. Data, embeddings, freeze

- Probe set: as above, no change, no new filtering.
- Embeddings: `src/vision/blank_views.py` writes `_emb/exp05_<backbone>_<view>.npz` (6 files,
  same fields and order as experiment 04's), with pinned revisions dinov2-large `47b73ee` and
  siglip2-so400m-patch14-384 `e8e4872`. Vectors L2-normalised. SHA-256 of each vector array goes
  into section 9 before any probe runs.
- Check before the freeze: for 3 photos per museum, I save the three views side by side as
  pictures and look at them, to make sure the band is where I say it is. This checks the code,
  not the outcome, and no probe runs before it.

---

## 4. Probe

Same as experiment 04: logistic regression (L2, C = 1.0, balanced class weights), 5-fold
StratifiedGroupKFold over specimen groups with fold seeds 0 to 4 for A_in, leave one museum out
for A_out, museum prediction within each eligible class for the P1 statistic. kNN (k = 10,
cosine) runs as a secondary check on A_in, A_out and G, as before.

Baselines next to every number: chance, and museum-only (class predicted from museum identity
alone). For **ring**, I also compare A_in with the museum-only baseline. If ring A_in sits near
museum-only, the band's class information comes mostly through the museum.

---

## 5. Statistical analysis plan

- 10,000 bootstrap resamples of specimen groups within each museum (within class and museum for
  the P1 statistic), seed 2026, same as experiment 04.
- **Paired across views**: one set of resample weights is drawn and used for all three views, so
  the CI of G(full) - G(center) and of A_out(center) - A_out(full) comes from the same resamples.
  The photos and groups are identical across views, so this is valid.
- Four claims per backbone, each with its own bar. No pooling over backbones.
- Effect sizes with every CI.

### Exploratory, labelled, not part of E1 to E4

- DINOv2 full view without the crop (this experiment) vs with it (experiment 04): did the crop
  hide museum style? Both numbers are reported side by side, no bar, and the two runs differ in
  preprocessing only.
- Per-museum A_out and per-class gap for each view.
- Ring view A_in vs museum-only baseline (section 4).

---

## 6. Threats to validity

| Objection | Answer |
|---|---|
| "Grey fill is a new cue" | It is the same grey in every museum's photos, so it carries no museum information. It can change how the model sees the photo overall, which is why the A_out guard exists |
| "Big fossils run into the band" | Then center loses fossil. A_in and A_out show it, and the guard stops a broken view from counting as a result |
| "The band width was picked to win" | Fixed at 15% here, before any number. No other width is used for a decision |
| "The DINOv2 preprocessing changed" | On purpose and for every view, so the comparison inside this experiment is clean. The comparison with experiment 04 is exploratory only |
| "Museum style in the center is just different fossils" | Yes, it can't be ruled out here. Section 7 |

---

## 7. Why not a genus-matched test (checked on metadata only)

The cleanest way to separate setup from content is to compare museums on the same genus. I counted
this from `manifest.csv` taxonomy and the probe set, with no embedding or probe:

- 613 of 3407 probe photos have no genus.
- (class, genus) cells where at least two museums have at least 5 specimen groups each: **3**
  (Favosites FMNH 7 / YPM 34, Hybodus MNHNL 11 / NHMUK 11, Eurypterus USNM 5 / YPM 102).
- At family level: 13 cells over 7 classes, 397 museum-groups, most of them lopsided.

That is too thin to estimate anything. A proper version needs a targeted download: pick genera
that several museums hold with photos (the cells above are a start), and pull enough of each to
get at least 20 specimen groups per museum per genus. That is a new data freeze and gets its own
pre-registration. It is not part of this experiment.

---

## 8. Milestones (gates, not dates)

1. [x] Three views embedded for both backbones, visual band check done, hashes logged (section 9).
2. [x] E1 to E4 decided, results in a note, `research-integrity-check` run.

---

## 9. Freeze record and amendment log

| Date | What | Why |
|---|---|---|
| 2026-12-03 | Pre-registration written | Before any edge-blanked embedding or probe |
| 2026-12-04 | **Band check done** (section 3): 18 previews, 3 per museum, seed 5, in `_emb/exp05_preview/`. The band is where section 1 puts it. Seen by eye, not measured: the band does not catch every prop. In a YPM shark-spine photo the label card and the 10 cm scale bar reach well into the central 70%, so center keeps half of each. So center means "edges blanked", not "props removed", and E2 tests the edges only | Found before any probe; it narrows what E2 can say, the bars don't change |
| 2026-12-04 | **Code check**: `edge_probe.py` run on experiment 04's frozen DINOv2 vectors, given as all three views, in a scratch folder. A_in, A_out, G, kNN G, the P1 statistic and the museum-only baseline match experiment 04 to every printed digit. CIs differ in the fourth decimal (the bootstrap draws in a different order now, one draw shared by all views). With identical views the G drop and its CI are exactly 0 | Shows the new analysis is experiment 04's analysis. No exp05 vector was used |
| 2026-12-04 | **Milestone 1 done, views frozen.** `_emb/exp05_<backbone>_<view>.npz`, 3407 x 1024 (DINOv2, input 224 x 224 squashed) and 3407 x 1152 (SigLIP 2, 384 x 384), finite, unit length, probe-set order. Vector SHA-256: dinov2 full `9e5f94707c385de50869535e50d6fe50d16f11f28fa4551f1c2072d2a8bccaf3`, center `bd27460401ed480557bfa1b4f281d31817bd106bd6a865eb026e6b505e742885`, ring `437816b117ffeefe1c6d9ca029f7c347c570eb9fc3ba7969ab22bba298fd9de8`; siglip2 full `2a7509580cafefcc9fd7ebc97b06a595813d6c1b20c8c2cb7ca7efe0688ca563`, center `2383e67d029887a5a1a74eb8942bf1a7d16bd53ebbd48e0f68787f2403f11f10`, ring `a22f2e2f03afe34cbc35d89358e6fad70e78aa60c31433e1714e77e0c2b33519`. The SigLIP 2 full view is bit-identical to experiment 04's frozen vectors (same hash), as it should be, since its preprocessing did not change. No probe has run on these files | Freeze before the probe, section 3 |
| 2026-12-04 | **Milestone 2 done: E1 supported, E2 refuted on DINOv2 and inconclusive on SigLIP 2, E3 supported, E4 supported by the rule but weak.** E1 (ring P1): DINOv2 0.638 [0.628, 0.647], SigLIP 2 0.645 [0.636, 0.655]. E2 (G full minus G center): DINOv2 0.003 [-0.008, 0.015], refuted; SigLIP 2 0.029 [0.016, 0.042], under the 0.03 bar so inconclusive. Guard met on both (A_out change -0.007 and -0.002). On SigLIP 2 the drop is all A_in falling (-0.032 [-0.041, -0.022]), with A_out flat, so blanking the edges did not help the probe on an unseen museum on either backbone. E3 (center P1): DINOv2 0.565 [0.552, 0.577], SigLIP 2 0.619 [0.608, 0.629]. E4: both drops are positive, so the rule says supported, but DINOv2's drop is 0.003 with a CI across 0, so the agreement in sign carries little. Full table in `results/logs/exp05_probe.log`, `results/experiment_05/`, note 18 | Result, decided by the section 2 rules as written. No rule changed after the run |
