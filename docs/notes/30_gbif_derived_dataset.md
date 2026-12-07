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
