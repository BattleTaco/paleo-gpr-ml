"""Build paper A's submission .docx in MDPI's own Remote Sensing Word template.

    python scripts/build_mdpi_docx.py --template PATH/remotesensing-template.dot

The template comes from the journal's Instructions for Authors page (it is MDPI's file, so it isn't
in the repo). This script splits docs/paper/submission/paper_a_remote_sensing.md into the parts
the template has slots for, writes them as HTML in docs/paper/submission/html/mdpi_parts/, then
runs scripts/build_mdpi_docx.ps1, which opens the template in Word (macros disabled), fills the
first page, pours in the body, back matter, appendices and references with MDPI's paragraph
styles, and embeds the 600 dpi figures from results/figures/submission/paper_a/ (run
scripts/render_submission_figures.py first). Output:
docs/paper/submission/html/paper_a_remote_sensing_MDPI.docx (git ignores the folder), and the
cover letter as html/paper_a_cover_letter.docx.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]
SUB_DIR = ROOT / "docs" / "paper" / "submission"
SRC = SUB_DIR / "paper_a_remote_sensing.md"
OUT_DIR = ROOT / "docs" / "paper" / "submission" / "html"
PARTS = OUT_DIR / "mdpi_parts"
FIGS = ROOT / "results" / "figures" / "submission" / "paper_a"
DOCX = OUT_DIR / "paper_a_remote_sensing_MDPI.docx"
BACK = (  # MDPI back matter, in MDPI's order, set as one paragraph each with a bold label
    "Supplementary Materials",
    "Author Contributions",
    "Funding",
    "Institutional Review Board Statement",
    "Informed Consent Statement",
    "Data Availability Statement",
    "Acknowledgments",
    "Conflicts of Interest",
)
SUPPLEMENTARY = (
    "The following supporting information can be downloaded at: "
    "https://www.mdpi.com/article/10.3390/xxx/s1, Video S1: Wavefield of a pulse meeting a dense "
    "cylinder and an air void, showing the lens. The project notes cited as Note N are archived "
    "with the code [14]."
)


def md() -> MarkdownIt:
    m = MarkdownIt("commonmark").enable("table")
    m.validateLink = lambda url: True  # our own files; markdown-it refuses file: URIs by default
    return m


def inline(text: str) -> str:
    """Render one paragraph of markdown inline, dropping code formatting (MDPI sets plain text)."""
    return md().renderInline(" ".join(text.split())).replace("<code>", "").replace("</code>", "")


def sections(text: str) -> dict[str, str]:
    """Top-level '## ' sections by heading, in order; the part before the first is '_front'."""
    out, name, buf = {}, "_front", []
    for line in text.splitlines():
        if line.startswith("## "):
            out[name] = "\n".join(buf).strip()
            name, buf = line[3:].strip(), []
        elif line.strip() != "---":
            buf.append(line)
    out[name] = "\n".join(buf).strip()
    return out


def figure_paths(text: str) -> str:
    """Point each figure at its 600 dpi file, named by its journal number."""

    def fix(m: re.Match) -> str:
        n = m.group(1).replace("Figure ", "Figure")
        f = FIGS / f"{n}.png"
        if not f.exists():
            raise SystemExit(f"missing {f}: run scripts/render_submission_figures.py first")
        return f"![{m.group(1)}]({f.as_uri()})"

    return re.sub(r"!\[(Figure A?\d+)\]\([^)]+\)", fix, text)


def bullets(block: str) -> list[str]:
    items, cur = [], []
    for line in block.splitlines():
        if line.startswith("- "):
            if cur:
                items.append(" ".join(cur))
            cur = [line[2:]]
        elif line.strip() and cur:
            cur.append(line.strip())
    if cur:
        items.append(" ".join(cur))
    return items


def references(block: str) -> list[str]:
    refs, cur = [], []
    for line in block.splitlines():
        m = re.match(r"^\d+\.\s+(.*)", line)
        if m:
            if cur:
                refs.append(" ".join(cur))
            cur = [m.group(1)]
        elif line.strip() and cur:
            cur.append(line.strip())
    if cur:
        refs.append(" ".join(cur))
    return [inline(r) for r in refs]


def page(body: str) -> str:
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'></head><body>{body}</body></html>"


def build_parts() -> dict:
    text = SRC.read_text(encoding="utf-8")
    s = sections(text)
    front = s["_front"]
    title = re.search(r"^# (.+)$", front, re.M).group(1).strip()
    hl = s["Highlights"]
    i = hl.index("**What are the implications")
    abstract = " ".join(s["Abstract"].split("**Keywords:**")[0].split())
    keywords = " ".join(s["Abstract"].split("**Keywords:**")[1].split())
    names = list(s)
    first_body, refs_at = names.index("1. Introduction"), names.index("References")
    body_names = [n for n in names[first_body:refs_at] if n not in BACK and n != "Abbreviations"]
    main = [n for n in body_names if not n.startswith("Appendix")]
    appx = [n for n in body_names if n.startswith("Appendix")]
    render = md().render
    body_html = "".join(f"<h2>{n}</h2>" + render(figure_paths(s[n])) for n in main)
    appx_html = "".join(f"<h2>{n}</h2>" + render(figure_paths(s[n])) for n in appx)
    back = []
    for n in BACK:
        txt = SUPPLEMENTARY if n == "Supplementary Materials" else inline(s[n])
        back.append(f"<p><b>{n}:</b> {txt}</p>")
    abbr_rows = re.findall(r"^\| (\S[^|]*?) \| ([^|]+?) \|$", s["Abbreviations"], re.M)
    abbr = "".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in abbr_rows if a != "---")
    back_html = (
        "".join(back)
        + "<h2>Abbreviations</h2><p>The following abbreviations are used in this manuscript:</p>"
        + f"<table>{abbr}</table>"
    )
    PARTS.mkdir(parents=True, exist_ok=True)
    refs_html = "".join(f"<p>{r}</p>" for r in references(s["References"]))
    for name, html in (
        ("body", body_html),
        ("back", back_html),
        ("appendix", appx_html),
        ("refs", refs_html),
    ):
        (PARTS / f"{name}.html").write_text(
            page(html.replace("<code>", "").replace("</code>", "")), encoding="utf-8"
        )
    meta = {
        "title": title,
        "author": re.search(r"^\*\*(.+)\*\*$", front, re.M).group(1),
        "affiliation": re.search(r"^(Independent Researcher, [^\n]*?@[^;\s]+)", front, re.M).group(
            1
        ),
        "findings": [inline(b) for b in bullets(hl[:i])],
        "implications": [inline(b) for b in bullets(hl[i:])],
        "abstract": inline(abstract),
        "keywords": keywords,
        "references": references(s["References"]),
    }
    (PARTS / "meta.json").write_text(
        json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--template", type=Path, required=True, help="remotesensing-template.dot")
    a = ap.parse_args()
    meta = build_parts()
    print(f"parts in {PARTS}: {len(meta['references'])} references")
    subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(ROOT / "scripts" / "build_mdpi_docx.ps1"),
            "-Template",
            str(a.template.resolve()),
            "-Parts",
            str(PARTS),
            "-Out",
            str(DOCX),
        ],
        check=True,
    )
    letter()


def letter() -> None:
    """The cover letter as its own .docx, through the same Word step as paper B's files."""
    src = SUB_DIR / "paper_a_cover_letter.md"
    html = PARTS / "paper_a_cover_letter.html"
    html.write_text(page(md().render(src.read_text(encoding="utf-8"))), encoding="utf-8")
    subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(ROOT / "scripts" / "build_mee_docx.ps1"),
            "-Jobs",
            f"{html}|{OUT_DIR / 'paper_a_cover_letter.docx'}|0",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
