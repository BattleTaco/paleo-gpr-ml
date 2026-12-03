"""Download a balanced pilot set of CC0 fossil specimen photos from GBIF.

    python -m src.data.download_gbif_specimens --config configs/gbif_pilot.yaml
    python -m src.data.download_gbif_specimens --per-class 5 --out-dir /tmp/gbif_test   # quick test

What it does, per class:
1. Asks GBIF which museums hold CC0 photographed fossil specimens of that class.
2. Spreads the quota across those museums, capping any one museum at max_institution_share.
   I do this because each museum photographs in its own style, and a classifier will happily
   learn "Yale background" instead of "trilobite" if one museum dominates a class.
3. Pulls records at seeded random offsets, keeps one photo per specimen (first image), skips
   duplicates by institution + catalog number, and drops any image whose own media licence is
   not CC0 or CC BY.
4. Downloads, converts to RGB JPEG, downscales to max_side_px.

Everything about each image goes in manifest.csv (GBIF id, catalog number, museum, taxonomy,
licence, rights holder, source URL), so attribution and specimen-level splits are possible later.
Rerunning resumes: images already on disk are skipped.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml
from PIL import Image

API = "https://api.gbif.org/v1/occurrence/search"
UA = {"User-Agent": "paleo-gpr-ml/0.1 (academic research pilot; "
                    "https://github.com/BattleTaco/paleo-gpr-ml)"}
MAX_SECONDS, MAX_BYTES = 45, 60_000_000
PAGE, MAX_OFFSET = 100, 10_000
DEAD_AFTER = 4  # failed downloads in a row before I give up on a museum's image server
DEAD_HOSTS: set[str] = set()  # image hosts that already failed, remembered across classes
OK_MEDIA_LICENSES = ("publicdomain/zero", "cc0", "licenses/by/", "cc-by", "cc_by")
FIELDS = ["file", "label", "gbif_id", "institution", "catalog_number", "phylum", "class", "order",
          "family", "genus", "species", "scientific_name", "country", "occurrence_license",
          "media_license", "rights_holder", "image_url", "gbif_url"]


def read_capped(url: str, seconds: float, max_bytes: int) -> bytes:
    """Read a URL with a hard wall-clock and size cap.

    A socket timeout alone is not enough. GBIF deep pages and some museum servers trickle bytes
    slowly enough that the timeout never fires, and that is what stalled my first runs.
    """
    start, buf = time.monotonic(), io.BytesIO()
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=20) as r:
        while chunk := r.read(1 << 16):
            buf.write(chunk)
            if time.monotonic() - start > seconds or buf.tell() > max_bytes:
                raise TimeoutError("too slow or too big")
    return buf.getvalue()


def get_json(params: dict, tries: int = 4) -> dict:
    url = API + "?" + urllib.parse.urlencode(params, doseq=True)
    for i in range(tries):
        try:
            return json.loads(read_capped(url, 60, 50_000_000))
        except Exception:  # noqa: BLE001
            if i == tries - 1:
                raise
            time.sleep(2 ** i)
    return {}


def institutions_for(base: dict, class_key: int) -> list[tuple[str, int]]:
    d = get_json({**base, "classKey": class_key, "limit": 0, "facet": "institutionCode",
                  "facetLimit": 50})
    counts = d.get("facets", [{}])[0].get("counts", []) if d.get("facets") else []
    return [(c["name"], c["count"]) for c in counts]


def quotas(insts: list[tuple[str, int]], total: int, max_share: float) -> dict[str, int]:
    """Round-robin the quota over museums, capped by availability and max_share."""
    cap = max(1, int(total * max_share))
    q = {name: 0 for name, _ in insts}
    avail = dict(insts)
    left = total
    while left > 0:
        progressed = False
        for name, _ in insts:
            if left == 0:
                break
            if q[name] < min(avail[name], cap):
                q[name] += 1
                left -= 1
                progressed = True
        if not progressed:
            break  # not enough material under the cap
    return {k: v for k, v in q.items() if v}


# Words in a media URL or title that mean "this is not the specimen". nhm-uk_p_df is NHMUK's
# archive series of scanned register pages, which they attach to specimen records before the
# specimen photos.
LABEL_HINTS = ("label", "ledger", "card", "catalog", "catalogue", "nhm-uk_p_df")


def media_ok(m: dict) -> bool:
    lic = (m.get("license") or "").lower()
    # Some museums list a photo of the specimen label before the specimen itself. Those are
    # text, not fossils, so I drop anything whose URL or title says it is a label.
    text = " ".join(str(m.get(k) or "") for k in ("identifier", "title", "description")).lower()
    return (m.get("type") == "StillImage" and bool(m.get("identifier"))
            and not any(h in text for h in LABEL_HINTS)
            and (not lic or any(t in lic for t in OK_MEDIA_LICENSES)))


def candidates(base: dict, class_key: int, inst: str, inst_count: int, need: int,
               rng: random.Random) -> list[dict]:
    """Pull records for one museum at random offsets until there are enough usable ones."""
    out, seen, tried = [], set(), set()
    # GBIF gets very slow on deep pages, so random offsets stay in the first 10k records.
    max_offset = max(0, min(inst_count, MAX_OFFSET) - PAGE)
    for _ in range(25):
        if len(out) >= need * 1.3:  # a margin for images that fail to download
            break
        off = rng.randint(0, max_offset) if max_offset else 0
        if off in tried:
            continue
        tried.add(off)
        page = get_json({**base, "classKey": class_key, "institutionCode": inst,
                         "limit": PAGE, "offset": off}).get("results", [])
        rng.shuffle(page)
        for r in page:
            key = (inst, r.get("catalogNumber") or r["key"])
            media = [m for m in r.get("media", []) if media_ok(m)]
            if key in seen or not media:
                continue
            seen.add(key)
            out.append({**r, "_media": media[0]})
        if max_offset == 0:
            break
    return out


def fetch_image(url: str, dest: Path, max_side: int, quality: int) -> bool:
    if urllib.parse.urlsplit(url).hostname in DEAD_HOSTS:
        return False
    for i in range(2):
        try:
            img = Image.open(io.BytesIO(read_capped(url, MAX_SECONDS, MAX_BYTES)))
            img.load()
            img = img.convert("RGB")
            img.thumbnail((max_side, max_side))
            if min(img.size) < 128:
                return False  # thumbnails and icons are useless here
            dest.parent.mkdir(parents=True, exist_ok=True)
            img.save(dest, "JPEG", quality=quality)
            return True
        except urllib.error.HTTPError as e:
            if 400 <= e.code < 500 and e.code != 429:
                return False  # 403 and 404 do not get better on retry
            time.sleep(1 + i)
        except (TimeoutError, urllib.error.URLError):
            return False  # a server that timed out once will time out again, don't wait twice
        except Exception:  # noqa: BLE001
            time.sleep(1 + i)
    return False


def row_for(r: dict, label: str, file: str) -> dict:
    m = r["_media"]
    return {"file": file, "label": label, "gbif_id": r["key"],
            "institution": r.get("institutionCode", ""),
            "catalog_number": r.get("catalogNumber", ""),
            "phylum": r.get("phylum", ""), "class": r.get("class", ""), "order": r.get("order", ""),
            "family": r.get("family", ""), "genus": r.get("genus", ""),
            "species": r.get("species", ""),
            "scientific_name": r.get("scientificName", ""), "country": r.get("countryCode", ""),
            "occurrence_license": r.get("license", ""), "media_license": m.get("license", ""),
            "rights_holder": m.get("rightsHolder") or r.get("rightsHolder", ""),
            "image_url": m["identifier"], "gbif_url": f"https://www.gbif.org/occurrence/{r['key']}"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/gbif_pilot.yaml")
    ap.add_argument("--per-class", type=int, default=None, help="override for quick tests")
    ap.add_argument("--out-dir", default=None,
                    help="override, so test runs do not mix into the pilot")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    per_class = args.per_class or cfg["per_class"]
    out_dir = Path(args.out_dir or cfg["out_dir"])
    rng = random.Random(cfg["seed"])
    base = dict(cfg["query"])

    manifest_path = out_dir / "manifest.csv"
    done = {}
    if manifest_path.exists():
        with open(manifest_path, encoding="utf-8", newline="") as f:
            done = {row["file"]: row for row in csv.DictReader(f)}

    rows = list(done.values())
    for class_key, label in cfg["classes"].items():
        have = [r for r in rows if r["label"] == label]
        if len(have) >= per_class:
            print(f"{label}: already have {len(have)}")
            continue
        insts = institutions_for(base, class_key)
        q = quotas(insts, per_class, cfg["max_institution_share"])
        cap = max(1, int(per_class * cfg["max_institution_share"]))
        pools = {inst: [candidates(base, class_key, inst, dict(insts)[inst], n, rng), 0, 0, 0]
                 for inst, n in q.items()}  # pool, next index, got, failures in a row
        picked = []

        def pull(inst: str, n: int) -> int:
            """Download up to n more images from one museum. Returns how many worked."""
            st = pools[inst]
            pool, got_before = st[0], st[2]
            with ThreadPoolExecutor(cfg["workers"]) as ex:
                while st[2] - got_before < n and st[1] < len(pool) and st[3] < DEAD_AFTER:
                    # Only ask for what is still missing, so I don't hammer museum servers for
                    # images I'd throw away.
                    size = max(1, min(cfg["workers"], n - (st[2] - got_before)))
                    batch = pool[st[1]:st[1] + size]
                    st[1] += size
                    files = [f"{label}/{r['key']}.jpg" for r in batch]
                    results = list(ex.map(
                        lambda rf: rf[1] in done or fetch_image(
                            rf[0]["_media"]["identifier"], out_dir / rf[1], cfg["max_side_px"],
                            cfg["jpeg_quality"]),
                        zip(batch, files)))
                    for r, file, good in zip(batch, files, results):
                        if good and st[2] - got_before < n:
                            picked.append(done[file] if file in done else row_for(r, label, file))
                            st[2] += 1
                            st[3] = 0
                        elif good and file not in done:
                            (out_dir / file).unlink(missing_ok=True)  # never leave orphans
                        elif not good:
                            st[3] += 1
                if st[3] >= DEAD_AFTER and st[2] == 0 and pool:
                    DEAD_HOSTS.add(urllib.parse.urlsplit(pool[0]["_media"]["identifier"]).hostname)
            return st[2] - got_before

        for inst, n in q.items():
            got = pull(inst, n)
            dead = "  (gave up, server refuses)" if pools[inst][3] >= DEAD_AFTER else ""
            print(f"  {label:<16} {inst:<12} wanted {n:>3}  got {got:>3}{dead}", flush=True)
        # Some museum image servers are down or block downloads (PRI answers 403 to everything).
        # Their share goes to the museums that work, still under the per-museum cap.
        while len(picked) < per_class:
            live = [i for i, st in pools.items()
                    if st[3] < DEAD_AFTER and st[1] < len(st[0]) and st[2] < cap]
            if not live:
                break
            for inst in live:
                if len(picked) >= per_class:
                    break
                need = min(per_class - len(picked), cap - pools[inst][2])
                if pull(inst, max(1, need // len(live))):
                    print(f"  {label:<16} {inst:<12} top-up, now {pools[inst][2]}", flush=True)
        rows = [r for r in rows if r["label"] != label] + picked
        with open(manifest_path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        print(f"{label}: {len(picked)} images from "
              f"{len({r['institution'] for r in picked})} museums", flush=True)
    print(f"done, manifest at {manifest_path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
