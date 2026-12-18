# Submission manuscripts

Decided 2026-12-07: paper A goes to *Remote Sensing* (MDPI), paper B to *Methods in Ecology and
Evolution* (MEE, British Ecological Society). These files are the working drafts in
`docs/paper/` rearranged into each journal's required structure. The numbers and claims are the
drafts' own; if a draft changes, change the submission file too.

Changed the same evening: paper A goes to the *Journal of Applied Geophysics* (Elsevier) instead,
on the subscription route, which has no publication fee, with a preprint on arXiv
(physics.geo-ph). *Remote Sensing* is open access only, with a 2,700 CHF APC, and I can't pay
that. The MDPI draft was filled in but never submitted. The JAG build takes the body, figures,
appendices and references from `paper_a_remote_sensing.md` and the JAG-only parts (title page,
highlights, 250-word abstract, 7 keywords, Elsevier's declarations) from `paper_a_jag_front.md`:

    python scripts/build_jag_docx.py

That writes `html/jag_upload/`: the manuscript (double spaced, line numbers), the highlights
file, the cover letter and `paper_a_arxiv.pdf`, the single-spaced preprint. Elsevier allows the
preprint and it does not count as prior publication.

2026-12-08: the top-level README and Michael's LinkedIn no longer name the journal next to paper B, because PE reviews double-blind and a reviewer searching the title would land on them. Put the venue back after a decision. The submission files in this folder still name PE; that is expected.

## Status (2026-12-17)

- **Paper A:** under review at the *Journal of Applied Geophysics* (APPGEO-D-26-02077). The arXiv
  preprint (submit/8494147, physics.geo-ph with cs.CV) went on hold on 2026-12-12. I asked
  arXiv moderation about it on 2026-12-17.
- **Paper B:** PE declined it on 2026-12-14 as outside their publishing priorities, not on the
  science. I submitted the preprint to arXiv on 2026-12-17 (submit/8511639, cs.CV with cs.LG),
  endorsed for cs.CV by Sara Beery. Next journal: *Paleobiology* (single-anonymous review), with
  TMLR as the backup.
- **Fixed in the paper B sources on 2026-12-17:** Table 1 row 05 (DINOv2 is 0.5649, so 0.56 and not
  0.57), Table S1 now has its rows, the three reported experiment 13 verdicts (07 M2, 10b O1 and
  O3) are spelled out, and the photo licences are right: FMNH, USNM and YPM photos are CC0, while
  LACM, MNHNL and NHMUK photos are CC BY 4.0 and credited to their rights holders. The arXiv v1
  went out before the licence fix, so it still says all photos are CC0. Replace it with v2 once
  arXiv's monthly limit resets.

Build the arXiv version (needs pandoc and pdflatex):

    python scripts/build_arxiv_paper_b.py

That writes `html/arxiv/`: the de-anonymised Markdown, `main.tex`, a local `main.pdf`, and
`paper_b_arxiv.tar.gz`, which is what gets uploaded.

Paper B changed too: it goes to *Palaeontologia Electronica* (PE), which charges no submission or
publication fees. MEE has been fully open access since 2023 with an APC of about 3,500 USD. PE
reviews double-blind and takes one anonymised PDF at first submission, with figures, tables and
Appendix 1 (Table S1) at the end, an abstract of at most 250 words, a plain language summary, up
to 6 keywords and its own reference style. The build takes the body from
`paper_b_mee_main_anonymised.md` and the PE-only parts from `paper_b_pe_front.md`:

    python scripts/build_pe_docx.py

That writes `html/pe_upload/`: the manuscript PDF (and its .docx), the cover letter PDF and the
review archive. The manuscript is searched for the author's name, address and links and the build
fails on a hit. Some long author lists in the references are still "et al."; PE wants them in
full at the final submission.

| File | For | What it is |
|---|---|---|
| `paper_a_remote_sensing.md` | Remote Sensing | Full manuscript: highlights, abstract, keywords, IMRaD, back matter, numbered references |
| `paper_a_cover_letter.md` | Remote Sensing | Cover letter with the two statements MDPI requires word for word |
| `paper_a_jag_front.md` | J. Applied Geophysics | Title page, highlights, abstract, keywords and Elsevier declarations |
| `paper_a_jag_cover_letter.md` | J. Applied Geophysics | Cover letter |
| `paper_b_mee_main_anonymised.md` | MEE | Main document, anonymised for double-anonymous review |
| `paper_b_mee_title_page.md` | MEE | Separate title page file: author, address, running headline, statements |
| `paper_b_cover_letter.md` | MEE | Cover letter |
| `paper_b_pe_front.md` | Palaeontologia Electronica | Title, keywords, abstract, plain language summary, review-archive note, PE-style references |
| `paper_b_pe_cover_letter.md` | Palaeontologia Electronica | Cover letter |

Build Word-ready HTML (no pandoc needed, the output goes to `html/`, which git ignores):

    python scripts/build_submission_html.py

Open each HTML file in Word, then: File > Save As > .docx; Edit Links to Files > tick "Save
picture in document"; Layout > Line Numbers > Continuous (MEE requires it); Insert > Page Number.
The HTML is already double spaced.

Paper A's submission file goes straight into MDPI's own Word template instead. Download
`remotesensing-template.dot` from the journal's instructions page (it is MDPI's file, so it is not
in the repo), render the 600 dpi figures, then build on Windows with Word installed:

    python scripts/render_submission_figures.py --photo-dir data/raw/specimen_photos/gbif_genus
    python scripts/build_mdpi_docx.py --template PATH/remotesensing-template.dot

That writes `html/paper_a_remote_sensing_MDPI.docx` with MDPI's paragraph styles, the figures
embedded and the references numbered, plus `html/paper_a_cover_letter.docx`. Videos S1 to S3
(`results/figures/showcase/wavefield_lens.gif`, `wavefield_shapes.gif`, `wavefield_vertebra.gif`)
are uploaded separately as supplementary files.

Paper B's files for MEE are built as Word documents, also on Windows with Word installed:

    python scripts/build_mee_docx.py

That writes the anonymised main document, the title page, the supporting information (Table S1,
built from `results/experiment_10c/explore_screen_sensitivity.json`) and the cover letter as
.docx: A4, Times New Roman 12 pt, double spaced, page numbers, and continuous line numbers on the
main document and supporting information. The main document and supporting information are
searched for the author's name, address, ORCID, email, repository and DOIs, document properties
included, and the build fails on a hit. Everything to upload, with the 600 dpi figures and the
review archive, is copied into `html/mee_upload/`.

## What changed from the drafts

**Both.** Figures are renumbered in order of first mention, figure and table captions are written
out in full, file paths are out of the running text, and project notes are cited as "Note N" with
the archive that holds them named once in the methods.

**Paper A (Remote Sensing).**

- Figure numbers: F1 is Figure 1, F6 (the fidelity check) is now Figure 2 because the methods cite
  it first, F2 to F5 are Figures 3 to 6. T1 is Table 1, T1b is Table 2. The small-cluster table is
  Table A1 (Appendix A), the amendment log (S3) is Table A2 (Appendix B), the two AP-against-r
  plots are Figures A1 and A2 (Appendix C), and the wavefield animation is Video S1.
- Added 2026-12-07 after the length check below: amendments A11 to A13 in Section 3.2 with
  Appendix E (Figures A5 to A7: the exact-solution comparison, the vertebra model, the vertebra
  B-scans), the thickness sweep in Appendix F (Figure A8), and Videos S2 and S3. Supplementary
  material is now the three videos.
- Related work is folded into the introduction, as MDPI's section list has no related-work
  section. The physics, data, gate, detectors and protocol are Materials and Methods; the
  physics baseline and small-cluster check stay in Results. Limitations sit under the Discussion,
  and a short Conclusions section restates the findings and adds nothing new.
- Abstract defines AP, IoU and FDTD, as MDPI asks. Pre-registration link given, as MDPI requires.
  GenAI use is stated in Methods (Section 2.10) and in Acknowledgments in MDPI's wording.
- References are numbered in order of first citation in MDPI style. Free-format submission allows
  "et al." lists for now; at revision MDPI will ask for full author lists.

**Paper B (MEE).**

- Anonymised: no name, ORCID, email, GitHub, Zenodo or GBIF derived-dataset DOI in the main
  document (checked by search). They are on the title page.
- Abstract numbered 1 to 4 (274 words, cap 350), "Code and data for peer review" statement under
  it, key-words in alphabetical order (8, the cap).
- Author-date citations with "&", references alphabetical with https DOIs, GBIF source datasets in
  a Data sources section as MEE asks for multi-source data.
- British spelling (catalogue, digitised), numbers one to nine spelled out, "Fig. 1" in text,
  figures renumbered (the same-genus panel was "Figure 3" with no Figure 2; it is now Fig. 2).
- LLM use stated in Methods (Section 2.6) with the models named, as MEE requires.
- The statement on inclusion, required at submission, is in the title page's author
  contributions.

## Still open before submitting

Things only Michael can do or decide:

1. ~~**Postal address.**~~ Done 2026-12-07: the full address on paper B's title page and paper A's
   cover letter, city, postcode, state and country on paper A's front page, as MDPI asks.
2. ~~**Model versions.**~~ Done 2026-12-07. The coding assistant was Claude Code with Claude Opus
   5.5 (`claude-opus-5-5`). Paper B's annotator C was Claude Sonnet 5.5 (`claude-sonnet-5-5`),
   as experiment 04's log records.
3. ~~**Paper B review archive.**~~ Done 2026-12-07. `python scripts/make_review_archive.py` writes
   `results/review_archive/paperB_review_archive.zip` (about 58 MB, git ignores it). It is HEAD
   without git history, minus `.claude/`, `docs/paper/`, `CITATION.cff`, the reference PDFs and
   the notebooks, with names, emails, ORCID, account, local paths, repository link and DOIs
   replaced by placeholders. The build searches every file again and fails on any hit. Upload it
   to ScholarOne as a file for review only. Rebuild it after any change that should reach
   reviewers.
4. ~~**Paper B Zenodo release.**~~ Done 2026-12-07: GitHub release v1.1-paper-b (commit
   11777c3), archived by Zenodo as doi:10.5281/zenodo.24921988, cited on the title page.
   Superseded 2026-12-07 by release v1.2 (commit bd5e2b5), doi:10.5281/zenodo.24955059, which
   adds experiment 13 and paper A's thickness sweep and A11 to A13. Both papers now cite v1.2.
5. ~~**Figures at 600 dpi without the "F1" to "F6" title prefixes.**~~ Done 2026-12-07. The
   in-image titles no longer carry the draft labels, and the repo PNGs (150 to 200 dpi, embedded
   in the manuscripts) are redrawn. The 600 dpi files come from
   `python scripts/render_submission_figures.py --photo-dir data/raw/specimen_photos/gbif_genus`,
   which writes `results/figures/submission/paper_a/Figure1.png` to `Figure6.png`, `FigureA1.png`
   to `FigureA4.png`,
   `paper_b/Fig1.png` and `Fig2.png` under the journal numbers, and
   `paper_a_figures.zip` for MDPI. Git ignores that folder. It needs the gprMax outputs, the
   `results/transfer_cv` predictions and the A8 crops, which live in the gprmax checkout. Fig. 2's
   photos are 400 px thumbnails, so 600 dpi doesn't make them sharper.
6. ~~**Paper A length.**~~ MDPI asks that an Article "comprise at least 18 pages" (Technical
   Notes are "less than 18 pages"). Checked 2026-12-07 in MDPI's own Word template
   (`remotesensing-template.dot` from the journal's instructions page: Palatino 10 pt on exact
   14 pt lines, 4.6 cm text indent, margins 2.5 cm top and 1.6 cm bottom). The main text alone came
   to 16 pages. The small-cluster table, the amendment log and the AP-against-r plots moved into
   Appendices A to C, and the two A7 antenna figures, which Section 3.2 described without a figure,
   became Appendix D (Figures A3 and A4). With figures at full width, as the template's figure
   style places them, it is 19 pages; at text width it is 17. An earlier estimate of about 20 in a
   home-made layout was wrong: that layout squeezed the tables into the text column.
   The final file from `scripts/build_mdpi_docx.py` is 18 pages: one author, so no second
   affiliation or correspondence lines, and the back matter set as one paragraph per item.
   With the thickness sweep and A11 to A13 added later the same day it is 22 pages.
7. ~~**Dates**~~ Done 2026-12-07 (cover letter, Ultralytics "accessed on").

## Journal requirements (read 2026-12-07)

*Remote Sensing*: mdpi.com/journal/remotesensing/instructions. Free format at first
submission, Word or LaTeX template encouraged, figures after first citation, 600 dpi figures in a
zip, data availability statement mandatory, preregistration links required, GenAI use disclosed
in Methods and Acknowledgments, submitted at susy.mdpi.com.

*MEE*: besjournals.onlinelibrary.wiley.com/hub/journal/2041210x/author-guidelines. Research
Article up to 7,000 to 8,000 words including references, any file type at first submission,
single column, double spaced, continuous line and page numbers, separate title page with a
running headline of at most 45 characters, double-anonymous review, code and data available to
reviewers in anonymised form, submitted at mc.manuscriptcentral.com/mee-besjournals.
Pre-submission enquiries are welcome at coordinator@methodsinecologyandevolution.org.
