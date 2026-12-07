# Experiment 13, Third Backbone: Do the Museum Verdicts Hold for a Supervised CNN? (pre-registered)

**Date**: 2026-12-07
**Status**: Pre-registration. Written before any image has been embedded with the new backbone.
The weights are downloaded (section 9) and nothing else has run.
**Rule I hold myself to**: thresholds and analysis below are fixed now. Any change made after
seeing results is logged in section 9 with a date and reason, and reported with the results.

## 0. What I already know

Every registered museum verdict in the paper was decided on two frozen backbones, DINOv2-large
(self-supervised) and SigLIP 2 so400m (trained against text), and every "not one model's quirk"
check (P4, M4, M3, O4, S2) passed on those two. The paper's limitations still say "Two
backbones. One self-supervised, one language-supervised. A third family would make 'not one
model's quirk' firmer." This experiment is that third family: a convolutional network trained
with class labels.

Nothing here can change a verdict already reported. It asks whether a third, different kind of
model gets the same verdicts.

## 1. Backbone

- `timm/convnext_large.fb_in22k_ft_in1k`, revision `dc2e53f`, `model.safetensors`.
  ConvNeXt-Large, trained with labels on ImageNet-22k, fine-tuned on ImageNet-1k.
- Created with `num_classes=0`, so the output is the pooled pre-logits feature (1536-d).
- Input: timm's own evaluation transform for this model (`resolve_model_data_config` then
  `create_transform(is_training=False)`), the same way the other two use their own processors.
- bf16 autocast on the GPU, vectors L2-normalised, as `embed_specimens.embed` does.

## 2. Images, pools and analysis: unchanged

The same image files, views, pools, eligibility rules, folds, fold seeds, bootstrap (10,000
resamples, seed 2026) and decision bars as the original experiments. The analysis functions are
imported unchanged from the experiment modules at commit `fc5bd33`; this experiment only writes a
third embedding file next to each existing one, in the same format, and calls them.

| Experiment | Embedding written | Analysis called |
|---|---|---|
| 04 (pilot, 3407 photos) | `gbif_pilot/_emb/convnext_full_probe.npz` | `shortcut_probe.run_backbone` |
| 07 (genus set, 4806 photos) | `gbif_genus/_emb/convnext_full_probe.npz` | `genus_probe.load`, `genus_probe.analyse` |
| 10 (cutout pool) | `gbif_genus/_cutout/emb_convnext.npz`, views F, C, B | `cutout_probe.analyse_views` |
| 10b (outline pool) | `gbif_genus/_outline/emb_convnext.npz`, views S, Sm, H, G | `outline_probe.shares`, `outline_probe.decide` |
| 11 (species cells) | the 07 file | `species_probe.load`, `species_probe.analyse` |

Only registered views are embedded. Exploratory views are not.

## 3. Hypotheses and decision rules

The verdicts the paper's abstract and results rest on, with what DINOv2 and SigLIP 2 gave (both
the same in every case):

| Verdict | Claim | DINOv2 and SigLIP 2 |
|---|---|---|
| 04 P1 | museum is in the embedding, within a class | supported |
| 04 P2 | a class probe pays for it on an unseen museum (gap G) | supported |
| 07 M1 | museum readable inside one genus | supported |
| 07 M3 | the class gap is there at genus level | supported |
| 10 M1 | the setup carries most of the signal | refuted |
| 10 M2 | the setup alone carries it | supported |
| 10b O2 | gross shape alone carries most of the outline's signal | supported |
| 11 S1 | the signal isn't the species mix | supported |

| ID | Claim | Supported if | Refuted if |
|----|-------|--------------|------------|
| **T0** | Guard: ConvNeXt cutouts still show the fossil | experiment 10's D0 passes for ConvNeXt (Q_C >= 0.80) | it fails: 10 M1 and M2 not decided for ConvNeXt, and T1 is judged on the other six |
| **T1** | The verdicts are not a property of two models | ConvNeXt gives the same verdict as the other two on all eight | any of the eight goes the opposite way (supported against refuted) |

If none of the eight goes the opposite way but some come out inconclusive, T1 is inconclusive, and
I report which ones. Each experiment's own guard (10b G0, 11 S0) is backbone-free or counts cells,
so it is the same as before.

**Reported, not tested:** 07 M2 (inconclusive on both earlier backbones), 10b O1 and O3, and every
number next to the other two backbones' (G, P1n, R_C, R_B, K_Sm, K_H, K_G, K_sp).

**Why these bars.** They are the original experiments' bars, unchanged. T1 asks for agreement on
every verdict a reader would quote, and treats a flip on any one as a failure, because that is the
claim the limitation is about.

## 4. Threats to validity

- ConvNeXt sees a centre crop (224 px after resizing), so part of the frame's edge is cut. That
  can only lower what it reads from the border and framing. It is how the model is meant to be
  used, and DINOv2's processor also centre-crops.
- ImageNet labels include no museum names, so a supervised model has no reason to have learnt the
  museum on purpose. That makes it a fair test, not an easy one.

## 5. Exploratory, labelled

None planned. Anything added later is logged in section 9 and labelled exploratory.

## 6. Code checks, before the real run

1. Embedding 32 photos twice gives the same vectors (max abs difference under 1e-2, bf16).
2. Each written file has the same files, ids and order as the DINOv2 file next to it, finite
   values, unit length, 1536 columns.
3. A unit test that the verdict comparison reads the earlier results and flags a flip.

## 7. Milestones

1. Commit this file.
2. Embed (GPU, after the thickness sweep), run the code checks.
3. Analyse, write `results/experiment_13/`, then note 31 and the paper.

## 8. Scope

One more backbone family. No fine-tuning and no new images.

## 9. Freeze record and amendment log

- 2026-12-07: weights downloaded with the user's approval: `timm/convnext_large.fb_in22k_ft_in1k`
  at `dc2e53f` (791 MB). Nothing embedded yet.
