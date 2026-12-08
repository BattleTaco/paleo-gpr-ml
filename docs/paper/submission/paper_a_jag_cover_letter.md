Michael Ramirez\
Independent Researcher, 5100 Wayzata Blvd, Golden Valley, Minnesota 55416, USA\
galvis14306@gmail.com, ORCID 0009-0009-6923-1062

7 December 2026

To the Editors of the *Journal of Applied Geophysics*

Please consider the enclosed manuscript, "The Detector Finds the Bone and Boxes the Wrong Echo: A
Controlled Study of Void-to-Fossil Transfer in GPR Object Detection", for publication as a
Research paper.

Ground-penetrating radar has found fossil bone in the field, including the whale skeleton
Schettino et al. mapped in the Ica Desert, but there is no labelled fossil radar data to train a
detector on. The labelled data that exists is voids and utilities, and a void reflects with the
opposite sign to bone that is denser than its host. The manuscript asks whether that sign flip is
what stops a void-trained detector from finding dense bone.

I built a gprMax benchmark that varies only the target's signed reflection coefficient, with
mirror pairs of equal strength and opposite sign as the control, and trained 225 detectors in two
families under a protocol registered in a public repository before each run. The answer is no.
At equal strength the sign costs 0.02 AP at column hit, and the interval includes zero. The detector
still finds most dense targets but boxes their base echo, because a dense cylinder focuses energy
onto its base. That holds with a sign-free input, with a second detector family and under 3D
models of two commercial antennas, and the lens matches the exact solution to within 0.3%. On a
scanned mosasaur vertebra the picture is mixed, and the manuscript says so. A check on published
fossil radargrams came back negative, and the manuscript says plainly that the dense-bone
prediction is untested on field data and what data would settle it.

The work fits the journal's emphasis on methodological developments in near-surface geophysics:
it is a controlled forward-modelling study of how GPR reflection physics shapes what a learned
detector reports, with a practical lesson for anyone labelling or scoring dense buried targets.
The generator, the sweep, the prediction files behind every table and the full amendment log are
openly archived on Zenodo. The use of a generative AI coding assistant is disclosed in Section
2.10 and in the declaration before the references.

A preprint of this manuscript is being posted on arXiv, as Elsevier's preprint policy allows. The
manuscript is not published elsewhere and is not under consideration at any other journal. A
separate manuscript on museum photographs of fossils, which shares no data, methods or results with
this one, is being submitted to another journal. I declare no competing interests, and the work
received no specific funding.

Sincerely,

Michael Ramirez
