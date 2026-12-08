"""Build the anonymised code-and-results archive for paper B's double-blind review.

    python scripts/make_review_archive.py

Takes the committed tree at HEAD (no git history, nothing untracked), leaves out what can't be
anonymised or isn't needed for review, and replaces every identifying string in the text files.
The identifiers aren't written here: they're read from CITATION.cff, the origin remote and the
commit author emails, so this file holds nothing it would have to scrub. After scrubbing, every
file, binary ones included, is searched again for the same strings and the build fails on a hit.

Left out: the assistant's memory (.claude/), the manuscripts (docs/paper/, which reviewers get
separately), CITATION.cff, the reference PDFs (not ours to redistribute), the exploratory GPR
notebooks (their outputs hold local paths) and this script. To stay under the journal's 30 MiB
upload limit it also leaves out rendered figures, paper A's GPR detection runs and the crops of
other authors' figures; the build fails if the zip is still over the limit.

Writes results/review_archive/paperB_review_archive.zip (git ignores the folder).
"""

from __future__ import annotations

import io
import re
import subprocess
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "review_archive" / "paperB_review_archive.zip"
TOP = "review_archive"
EXCLUDE = (
    ".claude/",
    "docs/paper/",
    "CITATION.cff",
    "papers/references/",
    "notebooks/",
    "scripts/make_review_archive.py",
    # size: Palaeontologia Electronica takes files up to 30 MiB. Rendered figures (paper B's two
    # are in the manuscript), paper A's GPR detection runs and the crops of other authors'
    # published figures are not needed to check paper B
    "results/figures/",
    "results/detection/",
    "papers/figures/",
)
MAX_MIB = 30
DOI = r"10\.5281/zenodo\.\d+|10\.15468/dd\.[a-z0-9]+|zenodo\.org/records?/\d+"
NOTE = """# Review archive

Anonymised for double-anonymous review: author names, contact details, account names, local
paths, the repository link and archive DOIs are replaced by placeholders such as [author] and
[withheld]. Git history is not included. Everything else is the code, pre-registrations
(docs/experiments), notes (docs/notes) and result files as committed, except rendered figures
(results/figures), the GPR detection runs of a separate study (results/detection) and crops of
other authors' published figures (papers/figures), left out to fit the upload limit.

Paper B's analyses are under src/vision, docs/experiments/experiment_04 to experiment_13 and
results/experiment_*. The README in this folder explains the layout and how to run things.
"""


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout


def identifiers() -> list[tuple[str, str]]:
    """(regex, replacement) pairs, longest and most specific first."""
    cff = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    family = re.search(r"family-names:\s*(\S+)", cff).group(1)
    given = re.search(r"given-names:\s*(\S+)", cff).group(1)
    orcid = re.search(r"orcid\.org/([\d-]+X?)", cff).group(1)
    remote = git("remote", "get-url", "origin")
    owner, repo = re.search(r"github\.com[/:]([^/]+)/([^/.\s]+)", remote).groups()
    emails = {e for e in git("log", "--format=%ae%n%ce").split() if "noreply" not in e}
    users = {e.split("@")[0] for e in emails}
    home = Path.home().name
    pairs = [
        (
            rf"https?://github\.com/{owner}/{repo}\S*?(?=[\s)>\]\"'`]|$)",
            "[repository link withheld]",
        ),
        (rf"https?://doi\.org/(?:{DOI})", "[DOI withheld for review]"),
        (DOI, "[DOI withheld for review]"),
        *[(re.escape(e), "[email withheld]") for e in sorted(emails, key=len, reverse=True)],
        (re.escape(orcid), "[ORCID withheld]"),
        (rf"{given}[ -_]{family}", "[author]"),
        (rf"(?i){given.lower()}-{family.lower()}", "author"),
        (family, "[author]"),
        (rf"{given}'s", "the author's"),
        (given, "the author"),
        (re.escape(owner), "[withheld]"),
        *[(re.escape(u), "anon") for u in sorted(users | {home}, key=len, reverse=True)],
        (re.escape(repo), "anon-repo"),
    ]
    return [(re.compile(p), r) for p, r in pairs]


def leftover(data: bytes, pats) -> list[str]:
    text = data.decode("latin-1")  # every byte maps, so this searches binaries too
    return [p.pattern for p, _ in pats if p.search(text)]


def main() -> None:
    pats = identifiers()
    tar = tarfile.open(
        fileobj=io.BytesIO(
            subprocess.run(
                ["git", "archive", "HEAD"], cwd=ROOT, capture_output=True, check=True
            ).stdout
        )
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    kept, scrubbed, hits = 0, 0, []
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{TOP}/REVIEW_ARCHIVE.md", NOTE)
        for m in tar.getmembers():
            if not m.isfile() or m.name.startswith(EXCLUDE):
                continue
            data = tar.extractfile(m).read()
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                text = None
            if text is not None:
                new = text
                for p, r in pats:
                    new = p.sub(r, new)
                if new != text:
                    scrubbed += 1
                    data = new.encode("utf-8")
            hits += [f"{m.name}: {h}" for h in leftover(data, pats)]
            z.writestr(zipinfo(f"{TOP}/{m.name}"), data)
            kept += 1
    if hits:
        OUT.unlink()
        raise SystemExit("identifying strings left, archive removed:\n" + "\n".join(hits))
    mib = OUT.stat().st_size / 2**20
    if mib > MAX_MIB:
        raise SystemExit(f"{OUT.name} is {mib:.1f} MiB, over the {MAX_MIB} MiB upload limit")
    print(f"{kept} files, {scrubbed} scrubbed, no identifiers left, {mib:.1f} MiB -> {OUT}")


def zipinfo(name: str) -> zipfile.ZipInfo:
    """Fixed timestamp, so the zip carries no build time."""
    info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    return info


if __name__ == "__main__":
    main()
