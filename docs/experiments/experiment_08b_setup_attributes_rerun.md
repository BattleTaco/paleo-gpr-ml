# Experiment 08b, Setup Attributes Rerun With a Second VLM (pre-registered)

**Date**: 2026-12-04
**Status**: Pre-registration. Written after experiment 08 failed its annotator gate, before
annotator B' has labelled any photo.
**Rule I hold myself to**: thresholds and analysis below are fixed now. Any change made after
seeing results is logged in section 6 with a date and reason, and reported with the results.

## 0. What I already know, and why that matters

Experiment 08 (note 21) stopped at G0: no attribute had kappa(A, B) of 0.60, so S1 to S5 weren't
decided. After the gate I looked at each annotator alone against the reference (exploratory,
section 9 of experiment 08). Qwen (A) agreed with the reference at 0.995 on scale, 0.96 on colour
chart, 0.96 on views, and only 0.70, 0.67 and 0.56 on background, label and fill. The zero-shot
ensemble (B) was the weak link on almost everything.

So this rerun is not blind to the gate. Qwen's labels and the reference are frozen and I have
seen how they compare. The only thing that is new is annotator B'. I expect label and fill to
fail again and scale, colour chart and views to have a chance; I write that down now so a pass on
exactly those three isn't read as a surprise.

## 1. What changes and what doesn't

| Part | 08b |
|---|---|
| Photos, blind copies, ids | Same as 08 (3757, `_setup/blind/`) |
| Attribute definitions | Same, word for word (`DEFINITIONS` in `setup_attributes.py`) |
| Annotator A | Same Qwen labels, frozen: `annot_qwen.csv` SHA-256 `041aaf5c...1d56e`. Not rerun |
| Annotator B | **Replaced** by B' = Pixtral-12B (`mistral-community/pixtral-12b`, `c2756cb`), same prompt and JSON ask as Qwen, greedy decoding, 120 new tokens at most. Unparseable answers are "unknown" |
| Reference | Same, frozen: `annot_reference.csv` SHA-256 `eb2f4515...41ecf` |
| G0 bars | Same: kappa(A, B') >= 0.60 and consensus vs reference >= 85%, at least 3 attributes |
| S1 to S5, bars, CIs, probe | Same as experiment 08 sections 1, 4 and 5, run with `setup_probe.py` unchanged except for reading the 08b labels |

Why Pixtral: it is a different model family from Qwen (Mistral language model, own vision
encoder), it is already on disk, and it ran on this GPU in experiment 04. In experiment 04 round 1
it answered "good" to every mask when asked for one word; here it is asked for a JSON object with
six fields, and any yes-saying shows up as low kappa against Qwen, so the gate catches it.

## 2. One rerun only

If 08b fails G0 too, I don't try a third annotator. Swapping annotators until one agrees with Qwen
would be fishing for a pass. A third failure would mean that AI labels of these attributes aren't
good enough for this question, and the next step would be hand labels or a different test.

## 3. Code checks before the real run

1. Pixtral runs and parses: on 5 photos that are **not** in the reference sample (first 5 ids in
   blind order that aren't reference ids), every answer parses to six known values. Only the
   parse rate is looked at, not agreement.
2. The gate with `--b pixtral` reads `annot_pixtral.csv` and writes `gate_08b.json` and
   `attributes_08b.csv`, leaving the 08 files untouched (test).
3. The 69 tests still pass.

## 4. Outputs

`_setup/blind/annot_pixtral.csv`, `_setup/gate_08b.json`, `_setup/attributes_08b.csv`, results
in `results/experiment_08b/`, logs `results/logs/exp08b_*.log`, results note 22.

## 5. Milestones

1. [x] Code checks pass.
2. [x] B' run on all 3757 photos, labels hashed.
3. [x] G0 decided.
4. [x] Fewer than 3 attributes passed: S1 to S5 not decided, results note 22, `research-integrity-check` run.

## 6. Freeze record and amendment log

| Date | What | Why |
|---|---|---|
| 2026-12-04 | Pre-registration written | After experiment 08's gate, before B' ran |
| 2026-12-04 | **Code checks** (section 3): (1) Pixtral loads on the GPU and all 5 check photos (`s0000` to `s0004`, none in the reference sample) parse to six known values, `_setup/blind/annot_pixtral_check.csv`; only the parse rate was looked at. (2) `gate --b pixtral` writes `gate_08b.json` and `attributes_08b.csv`; the 08 `attributes.csv` hash (`d6a91f0c...`) is checked again after the 08b gate. (3) 69 tests pass. Code: `cmd_pixtral`, `--b` on `gate`, `--tag` on `setup_probe.py`; the 08 commands are unchanged | Before B' labels any analysis photo for real |
| 2026-12-04 | **B' done**, all 3757 photos, no unparseable answers, `results/logs/exp08b_pixtral.log`. `annot_pixtral.csv` SHA-256 `d9b38a28e9d81990ec809268ef804c65392b96a3932fcf5b5775488e29b874a3` | Freeze before the gate |
| 2026-12-04 | **G0 result: only views passes, S1 to S5 not decided.** Kappa(A, B') / consensus vs reference: background 0.416 / 0.745, scale 0.375 / 0.994, colour_chart 0.5991 / 0.963, label 0.342 / 0.975, fill 0.597 / 0.555, views 0.664 / 0.959. Colour chart misses the kappa bar by 0.001; it stays dropped, the bar is 0.60 and I don't round. Even counted as a pass it would make 2 attributes, still under 3, so the outcome doesn't hang on it. `attributes_08b.csv` SHA-256 `408623ef...04d163`, `results/experiment_08b/gate_08b.json`, `results/logs/exp08b_gate.log`. The 08 `attributes.csv` hash is unchanged (`d6a91f0c...`). As section 2 fixes, no third annotator | Pre-registered stop |
| 2026-12-04 | **Exploratory**: Pixtral alone against the reference, agreement / kappa: background 0.63 / 0.32, scale 0.83 / 0.36, colour_chart 0.91 / 0.33, label 0.90 / 0.72, fill 0.53 / 0.23, views 0.82 / 0.61 (`results/logs/exp08b_gate_explore.log`). The two VLMs fail in different places: Qwen is good on scale and bad on label, Pixtral the reverse. On fill both say "small" for most photos and the reference says "large" for most | Says why the gate failed |
