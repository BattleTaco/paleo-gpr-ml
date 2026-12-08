"""Build paper B for Palaeontologia Electronica: the anonymised pre-review PDF and cover letter.

    python scripts/build_pe_docx.py

PE reviews double-blind and wants one PDF at first submission with text, figures and tables in a
single file, in this order: title page with keywords, abstract and plain language summary, text,
references, figure captions, figures, tables, appendices. Double spaced, line and page numbers,
first lines indented, first-order headings in bold capitals and centred, unnumbered sections.

The body, figures and tables come from docs/paper/submission/paper_b_mee_main_anonymised.md. The
title, keywords, abstract, plain language summary, review-archive note and PE-style references
come from paper_b_pe_front.md. Appendix 1 is Table S1, built from the experiment 10c result file.
Needs Word on Windows (scripts/build_mee_docx.ps1) and the 600 dpi figures from
scripts/render_submission_figures.py. The manuscript is searched for the author's name, address
and links, metadata included, and the build fails on a hit. Output, in
docs/paper/submission/html/pe_upload/ (git ignores html/):

    paper_b_pe_manuscript.pdf      upload for review (the .docx beside it is the editable copy)
    paper_b_pe_cover_letter.pdf
    paperB_review_archive.zip      the anonymised code and results archive
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_mdpi_docx import sections  # noqa: E402
from build_mee_docx import ARCHIVE, FIGS, check_anonymous, figures, md, page, table_s1  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "docs" / "paper" / "submission"
OUT = SUB / "html" / "pe_upload"
PARTS = SUB / "html" / "pe_parts"
BODY = ("1 | INTRODUCTION", "2 | MATERIALS AND METHODS", "3 | RESULTS", "4 | DISCUSSION")
FIG = re.compile(r"(!\[Fig\. (\d+)\]\([^)]+\))\n\n\*\*FIGURE \d+\*\* (.+?)(?:\n\n|$)", re.S)
TABLE = re.compile(r"(\*\*Table (\d+)\.\*\* .+?)\n\n((?:\|[^\n]*\n?)+)", re.S)


def heading(name: str) -> str:
    """'2 | MATERIALS AND METHODS' -> 'MATERIALS AND METHODS'; PE headings are not numbered."""
    return name.split("|", 1)[-1].strip()


def body(src: dict[str, str]) -> tuple[str, list[tuple[str, str, str]], list[str]]:
    """The text with figures and tables pulled out to the end, as PE's pre-review order asks."""
    figs: list[tuple[str, str, str]] = []
    tables: list[str] = []
    parts = []
    for name in BODY:
        text = src[name]

        def fig(m: re.Match) -> str:
            figs.append((m.group(2), m.group(1), " ".join(m.group(3).split())))
            return ""

        def tab(m: re.Match) -> str:
            tables.append(f"{m.group(1)}\n\n{m.group(3).strip()}")
            return ""

        text = TABLE.sub(tab, FIG.sub(fig, text))
        text = re.sub(r"^### [\d.]+ \| ", "### ", text, flags=re.M)
        parts.append(f"## {heading(name)}\n\n{text.strip()}")
    out = "\n\n".join(parts)
    out = re.sub(r"\bFig\. (\d)", r"Figure \1", out)
    out = out.replace("(Section 2.6)", "(see Use of AI tools)")
    out = out.replace("(Table S1)", "(Appendix 1)")
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out, figs, tables


def manuscript() -> str:
    src = sections((SUB / "paper_b_mee_main_anonymised.md").read_text(encoding="utf-8"))
    pe = sections((SUB / "paper_b_pe_front.md").read_text(encoding="utf-8"))
    text, figs, tables = body(src)
    env = "The full environment is frozen in the review archive."
    if env not in text:
        raise SystemExit("Software section changed: place the review-archive note by hand")
    text = text.replace(env, f"{env}\n\n{pe['Data and code for review']}", 1)
    appendix = table_s1().split("**Table S1.**", 1)[1]
    out = [
        f"# {pe['Title page']}",
        f"**Keywords:** {pe['Keywords']}",
        f"## ABSTRACT\n\n{pe['Abstract']}",
        f"## PLAIN LANGUAGE SUMMARY\n\n{pe['Plain language summary']}",
        text,
        f"## REFERENCES\n\n{pe['References']}",
        f"## DATA SOURCES\n\n{src['DATA SOURCES']}",
        "## FIGURE CAPTIONS\n\n" + "\n\n".join(f"**Figure {n}.** {cap}" for n, _, cap in figs),
        "## FIGURES\n\n" + "\n\n".join(f"{img}\n\n**Figure {n}.**" for n, img, _ in figs),
        "## TABLES\n\n" + "\n\n".join(tables),
        f"## APPENDIX 1\n\n**Appendix 1.**{appendix}",
    ]
    return figures("\n\n".join(out)) + "\n"


def check(text: str) -> None:
    """PE limits: abstract at most 250 words, at most 6 keywords."""
    pe = sections((SUB / "paper_b_pe_front.md").read_text(encoding="utf-8"))
    words = len(pe["Abstract"].split())
    keys = [k for k in pe["Keywords"].split(";") if k.strip()]
    if words > 250 or not 1 <= len(keys) <= 6:
        raise SystemExit(f"abstract {words} words (max 250), {len(keys)} keywords (max 6)")
    prose = re.sub(r"!\[Fig\. \d+\]", "", text)  # image alt text is not seen
    if "Fig. " in prose or "Section 2." in prose or "Table S1" in prose or "### 3." in prose:
        raise SystemExit("an MEE cross-reference is left in the text")
    print(f"abstract {words} words, {len(keys)} keywords")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    PARTS.mkdir(parents=True, exist_ok=True)
    text = manuscript()
    check(text)
    letter = (SUB / "paper_b_pe_cover_letter.md").read_text(encoding="utf-8")
    jobs = []
    for name, src, lines, style in (
        ("paper_b_pe_manuscript", text, "1", "pdf+pe"),
        ("paper_b_pe_cover_letter", letter, "0", "pdf"),
    ):
        html = PARTS / f"{name}.html"
        html.write_text(page(name, md().render(src)), encoding="utf-8")
        jobs.append(f"{html}|{OUT / (name + '.docx')}|{lines}|{style}")
    subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
         str(ROOT / "scripts" / "build_mee_docx.ps1"), "-Jobs", ";".join(jobs)],
        check=True,
    )  # fmt: skip
    check_anonymous(OUT / "paper_b_pe_manuscript.docx")
    pdf = (OUT / "paper_b_pe_manuscript.pdf").read_bytes().lower()
    if any(i.lower().encode() in pdf for i in ("Ramirez", "galvis", "BattleTaco")):
        raise SystemExit("paper_b_pe_manuscript.pdf is not anonymous")
    (OUT / "paper_b_pe_cover_letter.docx").unlink(missing_ok=True)
    if ARCHIVE.exists():
        shutil.copyfile(ARCHIVE, OUT / ARCHIVE.name)
    if not list(FIGS.glob("Fig*.png")):
        print("note: 600 dpi figures missing, the repo copies were used")
    for f in sorted(OUT.iterdir()):
        print(f"upload: {f.name} ({f.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
