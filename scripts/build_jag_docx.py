"""Build paper A for the Journal of Applied Geophysics, and the arXiv preprint PDF.

    python scripts/build_jag_docx.py

The body, figures, appendices, abbreviations, data statement and references come from
docs/paper/submission/paper_a_remote_sensing.md. The title page, highlights, abstract, keywords
and Elsevier's declarations come from docs/paper/submission/paper_a_jag_front.md. Figures are the
600 dpi files from results/figures/submission/paper_a/ (run scripts/render_submission_figures.py
first). Word does the conversion through scripts/build_mee_docx.ps1 (needs Word on Windows; it
runs hidden with macros disabled). Output, in docs/paper/submission/html/jag_upload/ (git ignores
html/):

    paper_a_jag_manuscript.docx   single column, double spaced, line and page numbers
    paper_a_jag_highlights.docx   3 to 5 bullets, the word "highlights" in the name as JAG asks
    paper_a_jag_cover_letter.docx and .pdf
    paper_a_arxiv.pdf             the same manuscript, single spaced, no line numbers
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_mdpi_docx import figure_paths, md, sections  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "docs" / "paper" / "submission"
OUT = SUB / "html" / "jag_upload"
PARTS = SUB / "html" / "jag_parts"
BODY_END = "Supplementary Materials"  # first back-matter section of the MDPI source
AI = (
    "Declaration of generative AI and AI-assisted technologies in the manuscript preparation "
    "process"
)


def page(title: str, body: str) -> str:
    return (
        f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{title}</title></head>"
        f"<body>{body.replace('<code>', '').replace('</code>', '')}</body></html>"
    )


def manuscript(preprint: bool) -> str:
    """The whole manuscript as markdown, in Elsevier's order."""
    src = sections((SUB / "paper_a_remote_sensing.md").read_text(encoding="utf-8"))
    jag = sections((SUB / "paper_a_jag_front.md").read_text(encoding="utf-8"))
    title = re.search(r"^# (.+)$", src["_front"], re.M).group(1).strip()
    tp = [x.strip() for x in jag["Title page"].split("\n\n")]
    author, address, contact = tp
    names = list(src)
    body = [n for n in names[names.index("1. Introduction") : names.index(BODY_END)]]
    appx = [n for n in names if n.startswith("Appendix")]
    out = [f"# {title}", f"{author}<sup>a,*</sup>", f"<sup>a</sup> {address}", f"\\* {contact}"]
    if preprint:
        out.append("*Preprint submitted to the Journal of Applied Geophysics.*")
    out += ["## Abstract", jag["Abstract"], f"**Keywords:** {' '.join(jag['Keywords'].split())}"]
    out += [f"## {n}\n\n{figure_paths(src[n])}" for n in body]
    out += [f"## Supplementary material\n\n{src['Supplementary Materials']}"]
    for n in ("CRediT authorship contribution statement", "Funding",
              "Declaration of competing interest"):  # fmt: skip
        out.append(f"## {n}\n\n{jag[n]}")
    out.append(f"## Data availability\n\n{src['Data Availability Statement']}")
    out.append(f"## Abbreviations\n\n{src['Abbreviations']}")
    out += [f"## {n}\n\n{figure_paths(src[n])}" for n in appx]
    out.append(f"## {AI}\n\n{jag[AI]}")
    out.append(f"## References\n\n{src['References']}")
    return "\n\n".join(out) + "\n"


def highlights() -> str:
    jag = sections((SUB / "paper_a_jag_front.md").read_text(encoding="utf-8"))
    items = [x[2:].strip() for x in jag["Highlights"].splitlines() if x.startswith("- ")]
    if not 3 <= len(items) <= 5 or any(len(x) > 85 for x in items):
        raise SystemExit(f"highlights must be 3 to 5 bullets of at most 85 characters: {items}")
    return "# Highlights\n\n" + "\n".join(f"- {x}" for x in items) + "\n"


def check(text: str) -> None:
    """JAG limits: abstract at most 250 words, 1 to 7 keywords."""
    jag = sections((SUB / "paper_a_jag_front.md").read_text(encoding="utf-8"))
    words = len(jag["Abstract"].split())
    keys = [k for k in jag["Keywords"].replace("\n", " ").split(";") if k.strip()]
    if words > 250 or not 1 <= len(keys) <= 7:
        raise SystemExit(f"abstract {words} words (max 250), {len(keys)} keywords (1 to 7)")
    print(f"abstract {words} words, {len(keys)} keywords")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    PARTS.mkdir(parents=True, exist_ok=True)
    letter = (SUB / "paper_a_jag_cover_letter.md").read_text(encoding="utf-8")
    docs = (  # name, markdown, line numbers, style
        ("paper_a_jag_manuscript", manuscript(False), "1", ""),
        ("paper_a_jag_highlights", highlights(), "0", ""),
        ("paper_a_jag_cover_letter", letter, "0", "pdf"),
        ("paper_a_arxiv", manuscript(True), "0", "single+pdf"),
    )
    check(docs[0][1])
    jobs = []
    for name, text, lines, style in docs:
        html = PARTS / f"{name}.html"
        html.write_text(page(name, md().render(text)), encoding="utf-8")
        jobs.append(f"{html}|{OUT / (name + '.docx')}|{lines}|{style}")
    subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
         str(ROOT / "scripts" / "build_mee_docx.ps1"), "-Jobs", ";".join(jobs)],
        check=True,
    )  # fmt: skip
    (OUT / "paper_a_arxiv.docx").unlink(missing_ok=True)  # arXiv takes the PDF only
    for f in sorted(OUT.iterdir()):
        print(f"upload: {f.name} ({f.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
