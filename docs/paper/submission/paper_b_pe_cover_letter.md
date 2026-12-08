Michael Ramirez\
Independent Researcher, 5100 Wayzata Blvd, Golden Valley, Minnesota 55416, USA\
galvis14306@gmail.com, ORCID 0009-0009-6923-1062

7 December 2026

To the Editors of *Palaeontologia Electronica*

Please consider the enclosed manuscript, "Frozen vision models name the museum: shortcut signals
in fossil specimen photographs", for publication as a Regular Article.

Museum photographs published through GBIF are the largest open source of fossil images, and they
are the obvious training data for fossil recognition models. Each photograph is taken by one
museum, with its own setup, preparation habits and holdings. The manuscript asks whether frozen
vision models learn the fossil or the museum, and then takes the photograph apart to find where
the museum signal sits.

Across fourteen experiments, each registered before it ran, a class probe on DINOv2 or SigLIP 2
embeddings loses about 0.3 balanced accuracy on a museum it has never seen. The museum stays
readable inside a single genus and, where it can be tested, inside a single species, so it is not
which taxa a museum holds. Cutting the fossil out on white keeps 83 to 86% of the museum signal,
and most of what is left is gross shape. A third model family, trained with class labels, gives
the same verdict on every registered result. Four experiments failed their own quality gates and
are reported as failed.

I think the paper suits the journal because it is a methods result for palaeontologists who want
to use digitised collections: hold out whole museums when testing a model, and don't assume that
removing the background removes the museum. It also raises a palaeontological question it leaves
open, why fossils of one species differ in shape between museums. It uses only CC0 photographs
already published through GBIF.

The manuscript is prepared for double-blind review, with no identifying information in the PDF or
its properties. The code, pre-registrations and result files are uploaded as an anonymised
archive, `paperB_review_archive.zip`, for reviewers; the public repository and its archived
release will be cited after review. The use of AI tools is described in the Materials and Methods,
under Use of AI tools, as the journal's policy asks.

The manuscript is not published or under consideration elsewhere. A separate manuscript on
ground-penetrating radar detection of fossil bone, which shares no data, methods or results with
this one, is under consideration at the *Journal of Applied Geophysics*. I declare no competing
interests, and the work received no specific funding.

Sincerely,

Michael Ramirez
