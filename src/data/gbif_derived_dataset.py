"""GBIF derived dataset for the museum photos: which source datasets the photos came from.

    python -m src.data.gbif_derived_dataset fetch
    python -m src.data.gbif_derived_dataset build

The photos came through the occurrence API, not a GBIF download, so there is no download DOI.
GBIF's fix is a derived dataset: a CSV of source datasetKey and record count, registered on
gbif.org, which mints a DOI that credits every publisher (note 30).

fetch: for every gbif_id in the two manifests, the occurrence record (metadata only, no media),
cached raw under each manifest's _locality/raw (the same cache experiment 12 filled), then each
source dataset's title and publisher. Already cached files are skipped.

build: writes results/gbif_derived_dataset/
  records.csv           gbif_id, manifest, datasetKey, publishingOrgKey, license, status
  dataset_counts.csv    datasetKey,count (no header): the file GBIF's form takes
  datasets.csv          datasetKey, count, title, publisher_key, doi, license
Records GBIF no longer serves (404) are kept in records.csv with status "gone" and left out of
the counts, since GBIF can't resolve them.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path("data/raw/specimen_photos")
MANIFESTS = ["gbif_pilot", "gbif_genus"]
OCC = "https://api.gbif.org/v1/occurrence/{}"
DS = "https://api.gbif.org/v1/dataset/{}"
UA = "paleo-gpr-ml research client"
OUT = Path("results/gbif_derived_dataset")


def get(url: str, dest: Path) -> dict | None:
    """Cached GET. None on a GBIF 404 (a deleted record); a marker file stops it being retried."""
    gone = dest.with_suffix(".gone")
    if dest.exists():
        return json.loads(dest.read_text(encoding="utf-8"))
    if gone.exists():
        return None
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                dest.write_bytes(r.read())
            time.sleep(0.15)
            return json.loads(dest.read_text(encoding="utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                gone.write_text("404\n")
                return None
            if attempt == 4:
                raise
        except Exception:
            if attempt == 4:
                raise
        time.sleep(2 ** attempt)
    return None


def manifest_ids(name: str) -> list[str]:
    with open(ROOT / name / "manifest.csv", encoding="utf-8", newline="") as f:
        return [r["gbif_id"] for r in csv.DictReader(f)]


def record_row(gid: str, manifest: str, rec: dict | None) -> dict:
    if rec is None:
        return {"gbif_id": gid, "manifest": manifest, "datasetKey": "", "publishingOrgKey": "",
                "license": "", "status": "gone"}
    return {"gbif_id": gid, "manifest": manifest, "datasetKey": rec.get("datasetKey", ""),
            "publishingOrgKey": rec.get("publishingOrgKey", ""),
            "license": rec.get("license", ""), "status": "ok"}


def count_datasets(rows: list[dict]) -> Counter:
    """Records per source dataset, one count per distinct gbif_id, deleted records left out."""
    seen, c = set(), Counter()
    for r in rows:
        if r["status"] == "ok" and r["gbif_id"] not in seen:
            seen.add(r["gbif_id"])
            c[r["datasetKey"]] += 1
    return c


def cmd_fetch() -> None:
    for m in MANIFESTS:
        raw = ROOT / m / "_locality" / "raw"
        raw.mkdir(parents=True, exist_ok=True)
        ids = manifest_ids(m)
        for i, gid in enumerate(ids, 1):
            get(OCC.format(gid), raw / f"{gid}.json")
            if i % 250 == 0:
                print(f"{m} {i}/{len(ids)}", flush=True)
    rows = collect()
    dsraw = ROOT / "_datasets"
    dsraw.mkdir(exist_ok=True)
    for k in count_datasets(rows):
        get(DS.format(k), dsraw / f"{k}.json")
    print("fetch done", flush=True)


def collect() -> list[dict]:
    rows = []
    for m in MANIFESTS:
        raw = ROOT / m / "_locality" / "raw"
        for gid in manifest_ids(m):
            p = raw / f"{gid}.json"
            if p.exists():
                rec = json.loads(p.read_text(encoding="utf-8"))
            elif p.with_suffix(".gone").exists():
                rec = None
            else:
                raise FileNotFoundError(f"{p}: run fetch first")
            rows.append(record_row(gid, m, rec))
    return rows


def cmd_build() -> None:
    rows = collect()
    c = count_datasets(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "records.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(OUT / "dataset_counts.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(sorted(c.items(), key=lambda kv: (-kv[1], kv[0])))
    with open(OUT / "datasets.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["datasetKey", "count", "title", "publisher_key", "doi", "license"])
        for k, n in sorted(c.items(), key=lambda kv: (-kv[1], kv[0])):
            p = ROOT / "_datasets" / f"{k}.json"
            d = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
            w.writerow([k, n, d.get("title", ""), d.get("publishingOrganizationKey", ""),
                        d.get("doi", ""), d.get("license", "")])
    gone = sum(r["status"] == "gone" for r in rows)
    print(f"{len(rows)} rows, {sum(c.values())} distinct records counted, {gone} gone, "
          f"{len(c)} source datasets -> {OUT}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["fetch", "build"])
    a = ap.parse_args()
    cmd_fetch() if a.command == "fetch" else cmd_build()


if __name__ == "__main__":
    main()
