# 30. GBIF derived dataset for the museum photos

2026-12-06. Written before the fetch ran.

## Why

Paper B uses CC0 photos from GBIF occurrence records. CC0 asks nothing legally, but GBIF asks
every user to cite the data with a DOI, and that DOI is what credits the museums that published
it. I pulled the photos through the occurrence API, not a GBIF download, so no download DOI
exists. GBIF's answer for that case is a derived dataset: a list of source datasets with record
counts, registered on gbif.org, which gets its own DOI (outline 7.2, punch list item 4).

The manifests keep the gbif_id of every photo but not its source `datasetKey`, so I have to
fetch each occurrence record again. Metadata only, no images. Michael approved the fetch on
2026-12-06 ("Approve and continue").

## What runs

`src/data/gbif_derived_dataset.py`, fixed before the fetch:

- Records: every gbif_id in `gbif_pilot/manifest.csv` and `gbif_genus/manifest.csv` (8,623 rows).
  That is the whole downloaded photo set, not only the photos one experiment kept, because the
  derived dataset describes the data I took from GBIF, and every experiment pool is drawn from it.
- Cache: the same `_locality/raw` folders experiment 12 filled (1,075 records already there), so
  those aren't fetched twice. About 7,550 requests at roughly 0.15 s spacing.
- A record GBIF no longer serves (404) stays in `records.csv` marked "gone" and is left out of
  the counts. I'll report how many.
- A gbif_id in both manifests counts once. The genus downloader skipped pilot ids, so I expect none.
- Then one request per distinct source dataset for its title, publisher and licence.

Outputs go to `results/gbif_derived_dataset/`: `dataset_counts.csv` is the file GBIF's form takes
(datasetKey, count, no header); `datasets.csv` and `records.csv` are for the paper and for
checking.

## What I do by hand afterwards

Register on gbif.org (Derived datasets, with my account): title, a description pointing at this
note, `dataset_counts.csv`, and a source URL. The source URL should be where the photo manifest
lives permanently, so this waits for the Zenodo deposit or uses the GitHub release until then.
Then the DOI goes into paper B section 8 and the reference list.

## Log

- 2026-12-06, fetch done. 8,623 manifest rows, 8,623 distinct records (no id in both manifests,
  as expected), 0 gone, every record CC0. 7,548 fetched new, 1,075 from the experiment 12 cache.
  Eight source datasets, and each maps to one museum in the manifests' institution column (YPM
  splits across its three divisions), so the counts agree with what the manifests already said:

  | source dataset | records | DOI |
  |---|---|---|
  | Invertebrate Paleontology Division, Yale Peabody Museum | 2,461 | 10.15468/nqheui |
  | Field Museum of Natural History (Geology) Fossil Invertebrates Collection | 1,551 | 10.15468/cjabhe |
  | NMNH Paleobiology Specimen Records (USNM) | 1,204 | 10.15468/7m0fvd |
  | Natural History Museum (London) Collection Specimens | 1,036 | 10.5519/qd.njtl6pgb |
  | Palaeontological collections, National Museum of Natural History Luxembourg | 962 | 10.15468/vbuvyu |
  | Paleobotany Division, Yale Peabody Museum | 768 | 10.15468/hpasyo |
  | Vertebrate Paleontology Division, Yale Peabody Museum | 386 | 10.15468/ym5axs |
  | LACM Invertebrate Paleontology | 255 | 10.15468/6nxzen |

  One change to the script after the run: the `datasets.csv` column I'd called "publisher" holds
  GBIF's publishing organization key, not a name, so I renamed it `publisher_key`. No count moved.
  Paper B section 8 and its references now list the eight datasets; the derived-dataset DOI is
  the last TODO there, and registering it is mine.

- 2026-12-06, registration attempt. gbif.org sits behind a Cloudflare bot check, and GBIF's
  derived-dataset API needs my GBIF username and password, so Claude can't register it. It's mine.
  One correction to the plan above: the source URL can't be the v1.0-paper-a Zenodo record,
  because that release predates `results/gbif_derived_dataset/` and the photo manifests aren't in
  git at all. The record list lives on main, so the source URL points there until the paper B
  release exists, then I update it.

## Form values, ready to paste (gbif.org, sign in, Derived datasets, Register)

- **Title**: Fossil specimen photos used in "Frozen vision models name the museum: shortcut
  signals in fossil specimen photographs" (paleo-gpr-ml)
- **Description**: 8,623 CC0 occurrence records with specimen photos from 8 GBIF datasets
  (6 museums), retrieved through the GBIF occurrence API in 2026 and used to measure how much
  museum identity frozen DINOv2 and SigLIP 2 embeddings carry. Record list with gbif_id,
  datasetKey and licence in results/gbif_derived_dataset/records.csv; method in
  docs/notes/30_gbif_derived_dataset.md.
- **Source URL**:
  https://github.com/BattleTaco/paleo-gpr-ml/tree/main/results/gbif_derived_dataset
- **Related datasets file**: upload `results/gbif_derived_dataset/dataset_counts.csv`
  (datasetKey,count; no header; 8 rows).
- **Registration date**: leave at today.

After it's minted, the DOI replaces both "[TODO: ... DOI ...]" markers in paper B (section 8 and
the GBIF.org reference), and the source URL moves to the paper B Zenodo release once tagged.

- 2026-12-07, registered. Michael registered it on gbif.org with the values above; the first try
  came back HTTP 403 (a new account, cause not confirmed), the second went through. DOI
  10.15468/dd.b7rfce, resolving to gbif.org/derivedDataset/10.15468/dd.b7rfce. I checked the
  record through the API: title, description and source URL as entered, 8 linked datasets, and
  the per-dataset numberRecords equal `dataset_counts.csv` exactly (8,623 in total). GBIF's own
  citation string: "Derived dataset GBIF.org (7 December 2026) Filtered export of GBIF occurrence
  data https://doi.org/10.15468/dd.b7rfce". Paper B section 8 and its GBIF.org reference now
  carry the DOI. The source URL stays on main until the paper B release, then I update it.
