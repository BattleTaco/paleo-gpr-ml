"""Package the GBIF museum specimen photos as a Hugging Face dataset, and optionally push it.

    python -m src.data.build_hf_dataset                         # write metadata.csv + card only
    python -m src.data.build_hf_dataset --push USER/REPO --private

Two subsets, each a folder of JPEGs with a ``metadata.csv`` (Hugging Face ``imagefolder``):

- ``pilot``: the class-level pilot (experiments 04 to 06, note 14), 15 classes.
- ``genus_matched``: the genus-matched set (experiments 07 to 13), one photo per specimen.

Nothing about the photos changes: same files, same names as the manifests, plus the photo-type
filter, the duplicate groups and which photos the probes used, so the published results can be
rerun from the dataset alone. The card is written to ``data/hf/README.md`` and pushed as the
dataset's README. Pushing needs ``hf auth login`` first; nothing here stores a token.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import ROOT_DIR as PROJECT_ROOT

PHOTOS = PROJECT_ROOT / "data" / "raw" / "specimen_photos"
SUBSETS = {"pilot": PHOTOS / "gbif_pilot", "genus_matched": PHOTOS / "gbif_genus"}
CARD = PROJECT_ROOT / "data" / "hf" / "README.md"
CC0 = "CC0-1.0"
CCBY = "CC-BY-4.0"
DEFAULT_REPO = "BattleTaco/museum-fossil-photos"


def short_licence(url: str) -> str:
    url = (url or "").lower()
    if "publicdomain/zero" in url or "cc0" in url:
        return CC0
    if "licenses/by/4.0" in url:
        return CCBY
    return ""


def metadata(src: Path) -> pd.DataFrame:
    man = pd.read_csv(src / "manifest.csv", dtype=str, keep_default_na=False)
    pt = pd.read_csv(src / "_filter" / "photo_type.csv", dtype={"file": str})
    gr = pd.read_csv(src / "_groups" / "groups.csv", dtype={"file": str})
    df = man.merge(pt[["file", "photo_type", "keep"]], on="file", how="left", validate="1:1")
    df = df.merge(gr[["file", "group", "group_size", "use"]], on="file", how="left", validate="1:1")
    media = df["media_license"].map(short_licence)
    # FMNH states no licence on the image itself; the record (and dataset) licence is CC0.
    df["license"] = media.where(media != "", df["occurrence_license"].map(short_licence))
    df["license_source"] = (media != "").map({True: "media", False: "record"})
    df = df.rename(
        columns={
            "file": "file_name",
            "label": "class_label",
            "keep": "is_specimen_photo",
            "group": "duplicate_group",
            "use": "used_in_probes",
        }
    )
    if "cell_genus" in df:
        df = df.drop(columns=["genus_key"])
    assert df["license"].isin([CC0, CCBY]).all(), "every photo must be CC0 or CC BY 4.0"
    assert all((src / f).exists() for f in df["file_name"]), "manifest lists a missing photo"
    return df


def card(stats: dict[str, pd.DataFrame], repo: str) -> str:
    rows = []
    for name, df in stats.items():
        for inst, g in df.groupby("institution"):
            lic = ", ".join(sorted(g["license"].unique()))
            rows.append(f"| {name} | {inst} | {len(g):,} | {lic} |")
    total = sum(len(d) for d in stats.values())
    template = (PROJECT_ROOT / "src" / "data" / "hf_card_template.md").read_text(encoding="utf-8")
    return (
        template.replace("{{TOTAL}}", f"{total:,}")
        .replace("{{N_PILOT}}", f"{len(stats['pilot']):,}")
        .replace("{{N_GENUS}}", f"{len(stats['genus_matched']):,}")
        .replace("{{REPO}}", repo)
        .replace("{{LICENCE_ROWS}}", "\n".join(rows))
    )


def push(repo: str, private: bool) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo, repo_type="dataset", private=private, exist_ok=True)
    for name, src in SUBSETS.items():
        api.upload_folder(
            repo_id=repo,
            repo_type="dataset",
            folder_path=src,
            path_in_repo=name,
            allow_patterns=["*.jpg", "metadata.csv"],
            ignore_patterns=["_*/**"],
            commit_message=f"Add {name} photos and metadata",
        )
    api.upload_file(
        repo_id=repo,
        repo_type="dataset",
        path_or_fileobj=CARD,
        path_in_repo="README.md",
        commit_message="Dataset card",
    )
    print(f"pushed https://huggingface.co/datasets/{repo} (private={private})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--push", metavar="USER/REPO")
    ap.add_argument("--private", action="store_true")
    a = ap.parse_args()
    stats = {}
    for name, src in SUBSETS.items():
        df = metadata(src)
        df.to_csv(src / "metadata.csv", index=False)
        stats[name] = df
        print(name, len(df), df["license"].value_counts().to_dict())
    CARD.parent.mkdir(parents=True, exist_ok=True)
    CARD.write_text(card(stats, a.push or DEFAULT_REPO), encoding="utf-8")
    print("wrote", CARD)
    if a.push:
        push(a.push, a.private)


if __name__ == "__main__":
    main()
