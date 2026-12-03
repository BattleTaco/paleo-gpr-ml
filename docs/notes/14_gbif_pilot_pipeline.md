# GBIF specimen photo pilot: downloader, photo filter, segmentation

**Date**: 2026-12-03
**Purpose**: Get a first real set of fossil specimen photos onto the 5090 and run the note 13
pipeline (SAM 2, DINOv2) on it, so the photo track has data before my own photos arrive.

## Why GBIF

My own specimen photos are not in the repo yet. GBIF has about a million fossil specimen records
with photos under CC0, from museums that photograph their collections. That is enough to build and
debug the whole pipeline now, and it gives me an outside reference set to compare my own photos
against later.

This is a pilot. Nothing here is a result. The numbers below are from a 60-photo test run and are
only there to show why I changed the pipeline.

## What I built

| file | what it does |
|---|---|
| `configs/gbif_pilot.yaml` | 15 macrofossil classes, 250 photos each, CC0 only, seed 42 |
| `src/data/download_gbif_specimens.py` | balanced download across museums, writes `manifest.csv` |
| `src/vision/filter_photo_type.py` | SigLIP 2 zero-shot: specimen, ledger, label, or ruler only |
| `src/vision/segment_specimens.py` | Grounding DINO box, then SAM 2 mask, cutout, shape stats, flags |
| `src/vision/embed_specimens.py` | DINOv2 embeddings and a kNN probe with a museum shortcut check |

Photos land in `data/raw/specimen_photos/gbif_pilot/` (gitignored). `manifest.csv` keeps GBIF id,
catalog number, museum, full taxonomy, both licences, rights holder and source URL for every photo,
so attribution and specimen-level splits are possible later.

### Museum balance

Each museum photographs in its own way (Yale on black glass beads, USNM on grey with a colour
chart, NHMUK on white). If one museum supplies most of a class, a classifier can learn "Yale
background" instead of "trilobite". So the downloader spreads each class over every museum that
has it, round robin, with no museum above 50% of a class. In practice that is 11 to 17 museums per
class. `embed_specimens.py` then measures how much the embeddings still lean on museum style: class
accuracy with same-museum neighbours banned, next to plain class accuracy. A big gap between the
two means a shortcut. This is the same worry as synthetic versus real in the GPR work.

## Things that bit me

1. **Deep GBIF pages stall.** Offsets past about 10k trickle bytes so slowly that a socket timeout
   never fires. I cap every read on wall clock and size, and keep random offsets under 10k.
2. **Dead museum image servers.** PRI answers 403 to every image request. The University of Oregon
   server (uomnh) times out at about 70 s per image. With three retries each, one class sat on one
   museum for 7 to 10 minutes. Now a 4xx or a timeout fails at once, a museum is dropped after 4
   failures in a row, its image host is remembered for later classes, and its quota goes to the
   museums that work (still under the 50% cap).
3. **Not every photo is a fossil.** In the 60-photo test, 11 were not: 7 scans of NHMUK's
   handwritten register pages, plus label cards. NHMUK media URLs are opaque, so a URL filter
   misses them. Two fixes:
   - In the downloader: NHMUK titles its register scans `NHM-UK_P_DF118_...`, and the real
     specimen photos come later in the same record. Skipping that prefix makes the downloader take
     the specimen photo instead.
   - After download: `filter_photo_type.py` scores each photo against text descriptions of each
     photo type with SigLIP 2 (`google/siglip2-so400m-patch14-384`). On the test run the ledger bin
     was 7 for 7 correct. The label bin mixed label cards with real specimens shot next to their
     label. Those score close on "specimen" and "label" (gap 0.03 to 0.05), while label cards alone
     score far higher on "label" (gap 0.10 to 0.15). I keep label photos with a gap under 0.07 and
     flag them `with_label`. That threshold comes from 14 photos. I have to check it again on the
     pilot grids.
4. **A center click is a weak prompt for SAM.** My first version clicked the image center. On the
   49 photos the filter keeps, 11 masks covered under 2% of the frame: the click landed on matrix, a
   ruler, or the edge of a small specimen. Now Grounding DINO (`IDEA-Research/grounding-dino-base`)
   looks for "fossil. ruler. label." and SAM gets the best fossil box. Same 49 photos: tiny masks
   went from 11 to 2, huge from 2 to 4, edge from 5 to 4. Whole trilobites, crinoid slabs, skulls
   and teeth now come out in one piece. The click is still the fallback when no fossil box clears
   0.25 (18 of 60 photos, mostly the ledger and label photos the filter drops anyway).

### Known failures I have not fixed

- Grounding DINO sometimes boxes the ruler as "fossil" and scores it higher as fossil than as
  ruler, so my overlap rule (drop a fossil box that sits on a higher scoring ruler box) does not
  catch it. Seen on 2 of 60.
- Fossils in a slab get the whole slab as the mask. For an insect wing on a shale block that is
  wrong, for an ammonite it is fine. Not fixable with one box. Maybe later with several boxes.
- The kNN numbers from the test run (4 photos per class) mean nothing and I am not reporting them.

## Speed on the 5090

| step | 60 photos |
|---|---|
| SAM 2 with click | 18 s including model load |
| Grounding DINO + SAM 2 | 48 s including both model loads |
| SigLIP 2 filter | under a minute including model load |

Download speed is bound by museum servers, not the GPU.

## Order to run

```
python -m src.data.download_gbif_specimens --config configs/gbif_pilot.yaml
python -m src.vision.filter_photo_type   --data-dir data/raw/specimen_photos/gbif_pilot
python -m src.vision.segment_specimens   --data-dir data/raw/specimen_photos/gbif_pilot
python -m src.vision.embed_specimens     --data-dir data/raw/specimen_photos/gbif_pilot
```

## Pilot download and filter audit (later the same day)

The full pilot finished: 3697 photos, frozen and hashed in experiment 04 before any probe. Only 6
museums delivered (YPM, MNHNL, NHMUK, USNM, FMNH, LACM), because the small museums returned no
usable images and the big six absorbed their share. The 50% museum cap also slipped once
(Merostomata, YPM 63%) because the cap counts against the 250 target and that class came up
short. Both are logged in experiment 04 section 10. The NHMUK register-page skip worked: the
filter found 2 ledger pages in the whole pilot, against 7 of 60 in the test run.

The filter keeps 3481 photos and drops 216, 193 of them NHMUK.

To check the filter I planned to label 300 photos by hand. I couldn't do that with confidence,
so the audit used three AI annotators and a 2 of 3 vote instead, logged as an amendment before
any of them ran:

- Qwen3-VL-8B-Instruct, run locally, choosing from written definitions.
- Zero-shot prompt probes: Meta Perception Encoder + SigLIP v1. My usual ensemble also has
  SigLIP 2, but SigLIP 2 is the filter, so it only runs as a check.
- Claude Sonnet, same definitions, in six blind batches.

All three saw anonymised copies with no class, museum or filter output. Result: precision 0.996
(281 of 282 kept photos are specimens), recall 0.993, gate passed, with or without SigLIP 2 in
the ensemble. Qwen and Sonnet agree with each other best (kappa 0.70). The probe ensemble is the
weakest annotator (0.83 agreement with the consensus), mostly on where "specimen" ends and
"specimen with label" begins, which does not matter for the gate.

What the audit cannot tell me: whether a human expert would agree, and how the filter handles
ledger pages, because the sample had none. It did answer the NHMUK question. 15 of the 16
label-only photos are NHMUK, so the NHMUK drops are real label photos, not lost specimens.

Tools: `src/vision/audit_photo_type.py` (blind labelling page and the gate score) and
`src/vision/annotate_consensus.py` (blind copies, the three annotators, the vote).

## Specimen groups

The same specimen must never land on both sides of a split, so photos get grouped: same museum
and catalog number, plus any two photos whose DINOv2 embeddings sit at or above a cosine
threshold. The pre-registration started the threshold at 0.95 and allowed one move after
checking the 30 pairs just above and the 30 just below it.

Same three-annotator idea as the filter audit, with one change: the prompt-probe ensemble can't
judge "same physical object", so SIFT keypoint matching took its place. That was a mistake on my
part. SIFT called 56 of 60 pairs the same, apparently matching the colour charts and rulers that
one museum puts in every photo. Qwen and Sonnet agreed on 59 of 60 and carried the vote.

Only 1 of the 30 pairs above 0.95 was really the same specimen, so the threshold moved to 0.97.
At 0.97 the kept photos form 3392 groups, 30 of them with more than one photo. The biggest are
not near-duplicates at all but exact copies: Yale photographed a slab with 22 trilobites and
attached the same file to all 22 catalog records. 74 photos in the pilot are extra copies like
that, 43 of them trilobites. They are all inside one group each, so they can't leak across a
split, but they still count 22 times in an accuracy, and I have to decide what to do about that
before the probe runs.

Lesson for later: a feature matcher on museum photos needs the props masked out first, or it
matches the colour chart.

`src/vision/specimen_groups.py` does all of it; the groups are in `_groups/groups.csv`.

I decided to keep one photo of each identical set and drop the other 74, logged in experiment 04
before any probe. That leaves 3407 photos in 3392 groups. The plant classes come out smallest
(Magnoliopsida 160, ferns 171) because the filter dropped many of their label-only shots.

## Next

1. Finish the full pilot download (15 x 250) and look at per-class and per-museum counts.
2. Run the filter and check the label threshold on the pilot grids.
3. SAM 2 on the kept photos, eyeball a random 48 per class.
4. DINOv2 kNN probe on kept photos, cutout versus full view. The number I care about is the gap
   between class accuracy and cross-museum class accuracy.
5. Have `embed_specimens.py` read `keep` from `photo_type.csv` so dropped photos never reach the
   probe.
