Michael Ramirez\
Independent Researcher, 5100 Wayzata Blvd, Golden Valley, Minnesota 55416, USA\
galvis14306@gmail.com, ORCID 0009-0009-6923-1062

7 December 2026

To the Editors of *Remote Sensing*

Please consider the enclosed manuscript, "The Detector Finds the Bone and Boxes the Wrong Echo: A
Controlled Study of Void-to-Fossil Transfer in GPR Object Detection", for publication as an
Article.

Ground-penetrating radar has found fossil bone in the field, including the whale skeleton
Schettino et al. mapped in the Ica Desert (*Remote Sensing* 2024, 16, 3858), but there is no
labelled fossil radar data to train a detector on. The labelled data that exists is voids and
utilities, and a void reflects with the opposite sign to bone that is denser than its host. The
manuscript asks whether that sign flip is what stops a void-trained detector from finding dense
bone.

I built a gprMax benchmark that varies only the target's signed reflection coefficient, with
mirror pairs of equal strength and opposite sign as the control, and trained 225 detectors in two
families under a protocol registered in a public repository before each run. The answer is no.
At equal strength the sign costs 0.02 AP at column hit, and the interval includes zero. The detector
still finds most dense targets but boxes their base echo, because a dense cylinder focuses energy
onto its base. That holds with a sign-free input, with a second detector family and under 3D
models of two commercial antennas, and the lens matches the exact solution to within 0.3%. On a
scanned mosasaur vertebra the picture is mixed, and the manuscript says so. A check on published
fossil radargrams came back negative,
and the manuscript says plainly that the dense-bone prediction is untested on field data and what
data would settle it.

The work fits the journal's scope in GPR processing and machine learning for subsurface sensing,
and it builds directly on fossil GPR work the journal has published. The generator, the sweep,
the prediction files behind every table and the full amendment log are openly archived on Zenodo.
The use of a generative AI coding assistant is disclosed in Section 2.10 and the Acknowledgments.

The manuscript has not been submitted to any MDPI journal before. A separate manuscript on museum
photographs of fossils, which shares no data, methods or results with this one, is being submitted
to another journal.

We confirm that neither the manuscript nor any parts of its content are currently under
consideration for publication with or published in another journal.

All authors have approved the manuscript and agree with its submission to Remote Sensing.

Sincerely,

Michael Ramirez
