"""Fetch GBIF occurrence records (metadata only, no media) for locality fields.

    python -m src.vision.gbif_locality fetch --data-dir D --ids ids.txt

Each record is cached raw as _locality/raw/{gbif_id}.json, then the fields used by experiment 12
are written to _locality/locality.csv. Already cached ids are skipped.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
import urllib.request
from pathlib import Path

API = "https://api.gbif.org/v1/occurrence/{}"
UA = "paleo-gpr-ml research client"
FIELDS = ["gbif_id", "country", "stateProvince", "county", "municipality", "locality",
          "decimalLatitude", "decimalLongitude", "formation", "group", "member", "bed",
          "earliestPeriodOrLowestSystem", "earliestEpochOrLowestSeries",
          "earliestAgeOrLowestStage", "verbatimLocality"]


def fetch_one(gid: str, raw: Path) -> dict:
    p = raw / f"{gid}.json"
    if not p.exists():
        req = urllib.request.Request(API.format(gid), headers={"User-Agent": UA})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    p.write_bytes(r.read())
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
        time.sleep(0.15)
    return json.loads(p.read_text(encoding="utf-8"))


def row(rec: dict, gid: str) -> dict:
    out = {k: rec.get(k, "") for k in FIELDS}
    out["gbif_id"] = gid
    return {k: ("" if v is None else str(v).strip()) for k, v in out.items()}


def cmd_fetch(data: Path, ids: list[str]) -> None:
    raw = data / "_locality" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, gid in enumerate(ids, 1):
        rows.append(row(fetch_one(gid, raw), gid))
        if i % 50 == 0:
            print(f"{i}/{len(ids)}", flush=True)
    with open(data / "_locality" / "locality.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["fetch"])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--ids", required=True, help="text file, one gbif_id per line")
    a = ap.parse_args()
    ids = [s.strip() for s in Path(a.ids).read_text().splitlines() if s.strip()]
    cmd_fetch(Path(a.data_dir), sorted(set(ids)))


if __name__ == "__main__":
    main()
