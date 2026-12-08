# Paper A: front matter for the Journal of Applied Geophysics

Decided 2026-12-07: paper A goes to the *Journal of Applied Geophysics* (Elsevier) on the
subscription route, which has no publication fee, with a preprint on arXiv. *Remote Sensing*
charges a 2,700 CHF APC and the draft there was never submitted. The body, figures, appendices and
references are the same as `paper_a_remote_sensing.md`; `scripts/build_jag_docx.py` takes them
from there and takes the parts below from this file. JAG wants an abstract of at most 250 words,
1 to 7 keywords and 3 to 5 highlights of at most 85 characters each, in a separate file.

## Title page

Michael Ramirez

Independent Researcher, 5100 Wayzata Blvd, Golden Valley, MN 55416, USA

Corresponding author: Michael Ramirez, galvis14306@gmail.com, ORCID 0009-0009-6923-1062

## Highlights

- Detectors trained on simulated voids still find most dense buried targets
- They box the base echo of a dense target instead of its top
- At equal strength, flipping the reflection sign costs almost no AP
- A lens-focused base echo, not polarity, explains the transfer loss
- Field radargrams over bone denser than its host are still needed

## Abstract

Ground-penetrating radar (GPR) can image fossil bone, but there is no labelled fossil GPR to train
a detector on. Labelled data exists only for voids and utilities, and a void reflects with the
opposite sign to bone denser than its host. I tested whether that sign flip breaks transfer. In 800
B-scans simulated with gprMax, I swept the target's reflection coefficient from void-like to dense
in two hosts, holding geometry fixed, and trained 225 detectors (YOLOv8n and RT-DETR-l,
geometry-grouped 5-fold cross-validation, 5 seeds) under a protocol registered in git before each
run. A void-trained detector loses 0.10 [0.06, 0.14] average precision (AP) to a dense-trained one
when a detection only has to hit the target's column, right at the bar I registered, and 0.76
[0.66, 0.82] at an intersection over union (IoU) of 0.5. A control of equal strength and opposite
sign differs by 0.02 [-0.02, 0.06]. The loss comes from echo geometry instead: a dense cylinder
focuses energy onto its base, and the detector boxes the base echo. That holds with a sign-free
input, with a second detector family and under 3D models of two commercial antennas, and the lens
matches the exact series solution. A scanned fossil vertebra, thin under the antenna, returns a
late echo only about as strong as its top. On five crops from published fossil radargrams the
detector scored bone no higher than bare host, and none of those bones is denser than its host, so
the dense-bone prediction is untested on field data.

## Keywords

ground-penetrating radar; fossil detection; object detection; domain shift; gprMax; reflection
polarity; sim-to-real transfer

## CRediT authorship contribution statement

Michael Ramirez: Conceptualization, Methodology, Software, Validation, Formal analysis,
Investigation, Data curation, Writing (original draft), Writing (review and editing),
Visualization, Project administration.

## Funding

This research did not receive any specific grant from funding agencies in the public, commercial,
or not-for-profit sectors.

## Declaration of competing interest

The author declares no known competing financial interests or personal relationships that could
have appeared to influence the work reported in this paper.

## Declaration of generative AI and AI-assisted technologies in the manuscript preparation process

During the preparation of this work the author used Claude Code (Anthropic) with Claude Opus 5.5
(claude-opus-5-5) to write and run analysis code and to draft notes, pre-registrations and parts
of the text. After using this tool, the author reviewed and edited the content as needed and takes
full responsibility for the content of the published article.
