"""Build the arXiv version of paper B (museum photos) from the anonymised manuscript.

    python scripts/build_arxiv_paper_b.py

The anonymised manuscript (paper_b_mee_main_anonymised.md) is the single source for the body,
figures and tables. This script puts the author, the repository and Zenodo links and the GBIF
derived-dataset DOI back in, swaps the numbered MEE abstract for the one-paragraph abstract in
paper_b_pe_front.md (the same text arXiv shows as metadata), merges each figure with its caption,
adds the acknowledgements from paper_b_mee_title_page.md, and writes plain section headings.

Needs pandoc and pdflatex. Output, in docs/paper/submission/html/arxiv/ (git ignores html/):

    paper_b.md        the de-anonymised Markdown
    main.tex          the LaTeX source arXiv compiles (pdflatex)
    main.pdf          local build, to check against arXiv's preview
    paper_b_arxiv.tar.gz   main.tex plus the two figures, ready to upload

The build fails if any anonymisation placeholder is left in the text.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "docs" / "paper" / "submission"
OUT = SUB / "html" / "arxiv"
FIGS = ("museum_photo_summary", "paperb_f3_same_genus")
REPO = "https://github.com/BattleTaco/paleo-gpr-ml"
ZENODO = "https://doi.org/10.5281/zenodo.24955059"
GBIF_DOI = "https://doi.org/10.15468/dd.b7rfce"
AUTHOR = (
    r"Michael Ramirez\\ \small Independent researcher, Golden Valley, Minnesota, USA\\ "
    r"\small \texttt{galvis14306@gmail.com}\quad ORCID 0009-0009-6923-1062"
)
HEADER = r"""\usepackage[margin=1in]{geometry}
\usepackage{microtype}
\usepackage{float}
\floatplacement{figure}{htbp}
\usepackage{booktabs,longtable}
\usepackage[hidelinks]{hyperref}
\usepackage{xurl}
\setlength{\emergencystretch}{8em}
\renewcommand{\arraystretch}{1.15}
"""


def section(text: str, name: str) -> str:
    """Body of a '## name' section, up to the next '## ' heading."""
    m = re.search(rf"^## {re.escape(name)}\n\n(.+?)(?=\n## |\Z)", text, re.S | re.M)
    if not m:
        raise SystemExit(f"section {name!r} not found")
    return m.group(1).strip()


def replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise SystemExit(f"expected exactly one {old[:60]!r}, found {text.count(old)}")
    return text.replace(old, new)


def deanonymise(t: str) -> tuple[str, str]:
    title = t.splitlines()[0].removeprefix("# ").strip()
    t = "\n".join(t.splitlines()[1:])
    t = t.replace("Article type: Research Article\n", "")

    pe = (SUB / "paper_b_pe_front.md").read_text(encoding="utf-8")
    abstract = " ".join(section(pe, "Abstract").split())
    start = t.index("## Abstract")
    code = t.index("**Code and data for peer review.**")
    end = t.index("\n\n", code)
    t = (
        t[:start]
        + f"## Abstract\n\n{abstract}\n\n**Code and data.** Code, pre-registrations, embeddings' "
        + f"hashes and every result file are at {REPO} (MIT licence), archived on Zenodo as "
        + f"release v1.2, {ZENODO}. The photographs are public occurrence media on GBIF, CC0 or "
        + f"CC BY 4.0 depending on the museum, registered as a derived dataset, {GBIF_DOI}; the "
        + "eight source datasets are cited in the Data sources section."
        + t[end:]
    )
    t = replace_once(
        t,
        "(link withheld for\nanonymous review; the files are in the review archive under "
        "`docs/experiments/`)",
        f"({REPO}, under `docs/experiments/`)",
    )
    t = replace_once(
        t,
        "The code it wrote is in the review archive; the commit history is\nleft out of it for "
        "anonymity and is public with the repository after review.",
        "The code it wrote and the full commit history are in the public repository.",
    )
    t = replace_once(t, "[DOI withheld for anonymous review]", GBIF_DOI)
    t = t.replace("in the same archive", "in the same repository")
    t = t.replace("review archive", "repository")
    t = t.replace("---\n", "").replace("**Key-words:**", "**Keywords:**")

    def heading(m: re.Match) -> str:
        name = m.group(3)
        return f"{m.group(1)} {m.group(2)} {name.capitalize() if name.isupper() else name}"

    t = re.sub(r"^(#{2,3}) ([\d.]+) \| (.+)$", heading, t, flags=re.M)
    for name in ("REFERENCES", "DATA SOURCES", "SUPPORTING INFORMATION"):
        t = t.replace(f"## {name}", f"## {name.capitalize()}")

    tp = (SUB / "paper_b_mee_title_page.md").read_text(encoding="utf-8")
    ack = section(tp, "Acknowledgements")
    t = replace_once(
        t,
        "## References",
        f"## Acknowledgements\n\n{ack}\n\n## Conflict of interest\n\nThe author declares no "
        "conflict of interest.\n\n## References",
    )
    t = re.sub(
        r"!\[Fig\. \d+\]\(([^)]+)\)\n\n\*\*FIGURE \d+\*\* (.+?)(?=\n\n|$)",
        lambda m: f"![{' '.join(m.group(2).split())}]({Path(m.group(1)).name})",
        t,
        flags=re.S,
    )
    left = [w for w in ("withheld", "anonymi", "review archive") if w in t.lower()]
    if left:
        raise SystemExit(f"anonymisation left in the text: {left}")
    return title, t


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    title, body = deanonymise((SUB / "paper_b_mee_main_anonymised.md").read_text(encoding="utf-8"))
    (OUT / "paper_b.md").write_text(body, encoding="utf-8")
    (OUT / "header.tex").write_text(HEADER, encoding="utf-8")
    for name in FIGS:
        shutil.copy(ROOT / "results" / "figures" / f"{name}.png", OUT / f"{name}.png")
    subprocess.run(
        [
            "pandoc", "paper_b.md", "-f", "markdown+autolink_bare_uris-auto_identifiers",
            "--standalone", "-t", "latex", "-V", "documentclass=article", "-V", "fontsize=11pt",
            "-V", "linestretch=1.1", "-H", "header.tex", "-M", f"title={title}",
            "-M", "author=AUTHOR", "-M", "date=December 2026", "-o", "main.tex",
        ],
        cwd=OUT,
        check=True,
    )
    tex = (OUT / "main.tex").read_text(encoding="utf-8")
    tex = replace_once(tex, r"\author{AUTHOR}", r"\author{" + AUTHOR + "}")
    tex = replace_once(tex, r"\subsection{Abstract}", r"\section*{Abstract}")
    (OUT / "main.tex").write_text(tex, encoding="utf-8")
    for _ in range(2):
        subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
            cwd=OUT,
            check=True,
            stdout=subprocess.DEVNULL,
        )
    with tarfile.open(OUT / "paper_b_arxiv.tar.gz", "w:gz") as tar:
        for name in ("main.tex", *(f"{f}.png" for f in FIGS)):
            tar.add(OUT / name, arcname=name)
    print(f"wrote {OUT / 'main.pdf'} and {OUT / 'paper_b_arxiv.tar.gz'}")


if __name__ == "__main__":
    main()
