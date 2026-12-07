"""Build paper B's submission files for Methods in Ecology and Evolution as Word documents.

    python scripts/build_mee_docx.py

MEE takes any file type at first submission, single column, double spaced, with continuous line
numbers and page numbers, and a separate title page for double-anonymous review. This writes, in
docs/paper/submission/html/ (git ignores the folder):

    paper_b_mee_main_anonymised.docx   main document, no identifying information
    paper_b_mee_title_page.docx        title page, with the author and the withheld links
    paper_b_mee_supporting_information.docx   Table S1, built from the experiment 10c result file
    paper_b_cover_letter.docx

Figures use the 600 dpi files from results/figures/submission/paper_b/ when they exist (run
scripts/render_submission_figures.py), else the repo copies. Needs Word on Windows; Word runs
hidden with macros disabled (scripts/build_mee_docx.ps1). The two files reviewers see are searched
for the author's name, address and links, metadata included, and the build fails on a hit. Then
the four files, the figures and results/review_archive/paperB_review_archive.zip (build it with
scripts/make_review_archive.py) are copied into html/mee_upload/ for ScholarOne.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "docs" / "paper" / "submission"
OUT = SUB / "html" / "mee"
FIGS = ROOT / "results" / "figures" / "submission" / "paper_b"
ARCHIVE = ROOT / "results" / "review_archive" / "paperB_review_archive.zip"
TABLE_S1 = ROOT / "results" / "experiment_10c" / "explore_screen_sensitivity.json"
DOCS = (  # source, docx name, continuous line numbers
    ("paper_b_mee_main_anonymised", "paper_b_mee_main_anonymised", True),
    ("paper_b_mee_title_page", "paper_b_mee_title_page", False),
    ("paper_b_mee_supporting_information", "paper_b_mee_supporting_information", True),
    ("paper_b_cover_letter", "paper_b_cover_letter", False),
)
IMG = re.compile(r"!\[(Fig\. (\d+))\]\(([^)]+)\)")


def md() -> MarkdownIt:
    m = MarkdownIt("commonmark").enable("table")
    m.validateLink = lambda url: True  # our own files; markdown-it refuses file: URIs by default
    return m


def figures(text: str) -> str:
    """Point each figure at its 600 dpi file if rendered, else at the repo copy."""

    def fix(m: re.Match) -> str:
        hi = FIGS / f"Fig{m.group(2)}.png"
        f = hi if hi.exists() else (SUB / m.group(3)).resolve()
        if not f.exists():
            raise SystemExit(f"missing figure {f}")
        return f"![{m.group(1)}]({f.as_uri()})"

    return IMG.sub(fix, text)


def table_s1() -> str:
    """Supporting information: Table S1 from the experiment 10c screen, as markdown."""
    main = (SUB / "paper_b_mee_main_anonymised.md").read_text(encoding="utf-8")
    caption = main.split("**Table S1.**", 1)[1].split("\n\n", 1)[0]
    caption = " ".join(caption.split())
    d = json.loads(TABLE_S1.read_text(encoding="utf-8"))
    sets = {"all": "All photographs", "without_rock_closeup": "Without rock close-ups",
            "without_both": "Without rock close-ups or mask disagreements"}  # fmt: skip
    ratios = (
        ("C/F", "Cutout / full"),
        ("B/F", "Background / full"),
        ("Sm/S", "Smoothed / outline"),
        ("H/S", "Hull / outline"),
    )
    head = "| Model | Photographs | n | Cells | " + " | ".join(r[1] for r in ratios) + " |"
    rows = [head, "|" + "---|" * (4 + len(ratios))]
    for key, v in d.items():
        model, subset = key.split(" ", 1)
        name = {"dinov2": "DINOv2", "siglip2": "SigLIP 2"}[model]
        cis = [f"{v[r][0]:.2f} [{v[r][1]:.2f}, {v[r][2]:.2f}]" for r, _ in ratios]
        rows.append(
            f"| {name} | {sets[subset]} | {v['n']} | {v['cells']} | " + " | ".join(cis) + " |"
        )
    return (
        "# Supporting Information\n\n"
        "Frozen vision models name the museum: shortcut signals in fossil specimen photographs\n\n"
        f"**Table S1.** {caption} Ratios of normalised museum-probe scores with 95% bootstrap "
        "intervals over genus cells; cutout and background are against the full photograph, "
        "smoothed outline and convex hull against the SAM outline silhouette. Post hoc.\n\n"
        + "\n".join(rows)
        + "\n"
    )


def page(title: str, body: str) -> str:
    return (
        f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{title}</title></head>"
        f"<body>{body}</body></html>"
    )


def build_html() -> list[tuple[Path, Path, bool]]:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for src, name, lines in DOCS:
        if src.endswith("supporting_information"):
            text = table_s1()
        else:
            text = (SUB / f"{src}.md").read_text(encoding="utf-8")
        text = figures(text).replace("\n---\n", "\n")  # rules are for the markdown view only
        html = OUT / f"{name}.html"
        html.write_text(page(name, md().render(text)), encoding="utf-8")
        jobs.append((html, SUB / "html" / f"{name}.docx", lines))
    return jobs


def identifiers() -> list[str]:
    """What must not reach reviewers: the author, address and links, read from the title page."""
    title = (SUB / "paper_b_mee_title_page.md").read_text(encoding="utf-8")
    found = re.findall(r"orcid[^0-9]*([\d-]{19})|([\w.]+@[\w.]+)|(github\.com/[\w-]+)", title, re.I)
    ids = {x.rstrip(".") for row in found for x in row if x}
    ids |= {"Ramirez", "galvis", "BattleTaco", "Wayzata", "Golden Valley", "zenodo", "dd.b7rfce"}
    return sorted(ids)


def check_anonymous(docx: Path) -> None:
    """Fail if any identifier is in the text, the metadata or any other part of the file."""
    with zipfile.ZipFile(docx) as z:
        text = " ".join(
            z.read(f).decode("utf-8", "ignore")
            for f in z.namelist()
            if f.endswith((".xml", ".rels"))
        )
    hits = [i for i in identifiers() if i.lower() in text.lower()]
    if hits:
        raise SystemExit(f"{docx.name} is not anonymous: {hits}")
    print(f"{docx.name}: no identifiers found ({len(identifiers())} searched)")


def main() -> None:
    jobs = build_html()
    spec = ";".join(f"{h}|{d}|{int(n)}" for h, d, n in jobs)
    subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(ROOT / "scripts" / "build_mee_docx.ps1"),
            "-Jobs",
            spec,
        ],
        check=True,
    )
    for _, docx, _ in jobs:
        if "title_page" not in docx.name and "cover_letter" not in docx.name:
            check_anonymous(docx)
    collect(jobs)


def collect(jobs: list[tuple[Path, Path, bool]]) -> None:
    """Put everything ScholarOne needs in one folder, in upload order."""
    up = SUB / "html" / "mee_upload"
    shutil.rmtree(up, ignore_errors=True)
    up.mkdir(parents=True)
    files = [docx for _, docx, _ in jobs] + sorted(FIGS.glob("Fig*.png")) + [ARCHIVE]
    for f in files:
        if f.exists():
            shutil.copyfile(f, up / f.name)
            print(f"upload: {f.name}")
        else:
            print(f"missing, not copied: {f}")


if __name__ == "__main__":
    main()
