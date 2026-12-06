"""Genus-matched GBIF download for experiment 07.

    python -m src.data.download_gbif_genus select
    python -m src.data.download_gbif_genus download

select: asks GBIF (counts only, no images) how many CC0 photographed fossil specimens each of the
six pilot museums holds per genus, for the 15 pilot classes, and keeps every (class, genus) where
at least two museums have at least 50 records. Writes configs/gbif_genus_matched.yaml.

download: for each selected museum-genus cell, up to 40 specimens at seeded random offsets
(seed 7), one photo per specimen, same licence check, label filter, size cap and JPEG settings as
the pilot (download_gbif_specimens.py). Records already in the pilot manifest are skipped, so the
two sets don't overlap. Writes data/raw/specimen_photos/gbif_genus/manifest.csv after every cell,
and resumes from it.
"""
from __future__ import annotations

import argparse
import csv
import random
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from src.data.download_gbif_specimens import FIELDS, candidates, fetch_image, get_json, row_for

PILOT_CFG = Path("configs/gbif_pilot.yaml")
CFG = Path("configs/gbif_genus_matched.yaml")
PILOT_MANIFEST = Path("data/raw/specimen_photos/gbif_pilot/manifest.csv")
OUT = Path("data/raw/specimen_photos/gbif_genus")
MUSEUMS = ["ypm", "nhmuk", "fmnh", "usnm", "mnhnl", "lacm"]  # image servers that delivered
MIN_RECORDS, MIN_MUSEUMS, PER_CELL, SEED = 50, 2, 40, 7
DEAD_AFTER = 6
MFIELDS = FIELDS + ["genus_key", "cell_genus"]


def cmd_select() -> None:
    pilot = yaml.safe_load(open(PILOT_CFG, encoding="utf-8"))
    base = dict(pilot["query"])
    cells = []
    for class_key, label in pilot["classes"].items():
        per_genus: dict[str, dict[str, int]] = {}
        for inst in MUSEUMS:
            d = get_json({**base, "classKey": class_key, "institutionCode": inst, "limit": 0,
                          "facet": "genusKey", "facetLimit": 2000})
            for c in (d.get("facets") or [{"counts": []}])[0]["counts"]:
                if c["count"] >= MIN_RECORDS:
                    per_genus.setdefault(c["name"], {})[inst] = c["count"]
            time.sleep(0.2)
        for gk, insts in sorted(per_genus.items()):
            if len(insts) >= MIN_MUSEUMS:
                name = get_json_species(int(gk))
                cells.append({"label": label, "class_key": class_key, "genus_key": int(gk),
                              "genus": name, "records": insts})
        print(f"{label}: {sum(c['label'] == label for c in cells)} genera", flush=True)
    cfg = {"query": base, "museums": MUSEUMS, "min_records": MIN_RECORDS,
           "min_museums": MIN_MUSEUMS, "per_cell": PER_CELL, "seed": SEED,
           "max_side_px": pilot["max_side_px"], "jpeg_quality": pilot["jpeg_quality"],
           "workers": pilot["workers"], "out_dir": str(OUT).replace("\\", "/"),
           "selected_on": time.strftime("%Y-%m-%d"), "genera": cells}
    CFG.write_text("# Written by src/data/download_gbif_genus.py select. Experiment 07.\n"
                   + yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    n = sum(len(c["records"]) for c in cells)
    print(f"{len(cells)} genera, {n} museum-genus cells -> {CFG}")


def get_json_species(key: int) -> str:
    import json
    import urllib.request

    url = f"https://api.gbif.org/v1/species/{key}"
    with urllib.request.urlopen(urllib.request.Request(url), timeout=30) as r:
        return json.loads(r.read()).get("canonicalName", str(key))


def cmd_download() -> None:
    cfg = yaml.safe_load(open(CFG, encoding="utf-8"))
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    with open(PILOT_MANIFEST, encoding="utf-8", newline="") as f:
        pilot_ids = {r["gbif_id"] for r in csv.DictReader(f)}
    manifest = out / "manifest.csv"
    rows: list[dict] = []
    if manifest.exists():
        with open(manifest, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    done_cells = {(r["genus_key"], r["institution"].lower()) for r in rows}
    rng = random.Random(cfg["seed"])
    base = dict(cfg["query"])
    for cell in cfg["genera"]:
        label, gk, genus = cell["label"], cell["genus_key"], cell["genus"]
        for inst, count in cell["records"].items():
            # draw candidates even for finished cells, so the random stream stays the same
            pool = candidates({**base, "genusKey": gk}, cell["class_key"], inst, count,
                              cfg["per_cell"], rng)
            if (str(gk), inst) in done_cells:
                continue
            pool = [r for r in pool if str(r["key"]) not in pilot_ids]
            got, fails, i, picked = 0, 0, 0, []
            with ThreadPoolExecutor(cfg["workers"]) as ex:
                while got < cfg["per_cell"] and i < len(pool) and fails < DEAD_AFTER:
                    batch = pool[i:i + min(cfg["workers"], cfg["per_cell"] - got)]
                    i += len(batch)
                    files = [f"{label}/{genus}/{r['key']}.jpg" for r in batch]
                    ok = list(ex.map(lambda rf: fetch_image(
                        rf[0]["_media"]["identifier"], out / rf[1], cfg["max_side_px"],
                        cfg["jpeg_quality"]), zip(batch, files)))
                    for r, file, good in zip(batch, files, ok):
                        if good and got < cfg["per_cell"]:
                            picked.append({**row_for(r, label, file), "genus_key": gk,
                                           "cell_genus": genus})
                            got, fails = got + 1, 0
                        elif good:
                            (out / file).unlink(missing_ok=True)
                        else:
                            fails += 1
            rows += picked
            with open(manifest, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=MFIELDS)
                w.writeheader()
                w.writerows(rows)
            host = urllib.parse.urlsplit(pool[0]["_media"]["identifier"]).hostname if pool else ""
            stop = (f"  (stopped after {fails} failures in a row, {host})"
                    if fails >= DEAD_AFTER else "")
            print(f"{label:<15} {genus:<18} {inst:<6} records {count:>5}  pool {len(pool):>3}  "
                  f"got {got:>2}{stop}", flush=True)
    print(f"done, {len(rows)} photos in {manifest}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["select", "download"])
    a = ap.parse_args()
    cmd_select() if a.command == "select" else cmd_download()


if __name__ == "__main__":
    main()
