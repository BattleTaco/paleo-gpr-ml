"""Turn the submission manuscripts in docs/paper/submission into HTML that Word can open.

There is no pandoc on this machine, so this goes through markdown-it-py (already pinned in
requirements.txt). Open each HTML file in Word and save it as .docx (Word keeps the tables and
images). Image links are rewritten to absolute file paths so Word finds the figures; use Word's
"Edit Links to Files" and tick "Save picture in document" before sending the .docx anywhere.

    python scripts/build_submission_html.py
"""

from __future__ import annotations

import re
from pathlib import Path

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "paper" / "submission"
OUT = SRC / "html"
CSS = (
    "body{font-family:'Times New Roman',serif;font-size:12pt;line-height:2;max-width:46em;"
    "margin:2em auto}table{border-collapse:collapse;font-size:10pt;line-height:1.3}"
    "td,th{border:1px solid #999;padding:2px 6px}img{max-width:100%}"
)
IMG = re.compile(r"(!\[[^\]]*\]\()([^)]+)(\))")


def absolute_images(text: str, base: Path) -> str:
    """Rewrite relative image paths in markdown to absolute file URIs."""

    def fix(m: re.Match) -> str:
        target = m.group(2)
        if "://" in target:
            return m.group(0)
        return m.group(1) + (base / target).resolve().as_uri() + m.group(3)

    return IMG.sub(fix, text)


def build(md_file: Path, out_dir: Path = OUT) -> Path:
    text = absolute_images(md_file.read_text(encoding="utf-8"), md_file.parent)
    md = MarkdownIt("commonmark").enable("table")
    md.validateLink = lambda url: True  # our own files; markdown-it refuses file: URIs by default
    body = md.render(text)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{md_file.stem}.html"
    out.write_text(
        f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{md_file.stem}</title>"
        f"<style>{CSS}</style></head><body>{body}</body></html>",
        encoding="utf-8",
    )
    return out


def main() -> None:
    for f in sorted(SRC.glob("*.md")):
        if f.name.lower() == "readme.md":
            continue
        print(f"wrote {build(f)}")


if __name__ == "__main__":
    main()
