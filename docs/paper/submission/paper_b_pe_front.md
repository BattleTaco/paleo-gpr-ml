# Paper B: front matter for Palaeontologia Electronica

Decided 2026-12-07: paper B goes to *Palaeontologia Electronica* (PE), which charges no submission
or publication fees, instead of *Methods in Ecology and Evolution*, which has been fully open
access since 2023 with an APC of about 3,500 USD. The body, figures and tables are the same as
`paper_b_mee_main_anonymised.md`; `scripts/build_pe_docx.py` takes them from there and takes the
parts below from this file. PE reviews double-blind and wants one anonymised PDF at first
submission, with text, figures and tables in one file: title page with up to 6 keywords, an
abstract of at most 250 words with no references, a plain language summary, the text, references,
a list of figure captions, then figures, tables and appendices. Double spaced, line numbers,
first-order headings in bold capitals and centred.

## Title page

Frozen vision models name the museum: shortcut signals in fossil specimen photographs

## Keywords

museum collections; shortcut learning; dataset bias; fossils; GBIF; computer vision

## Abstract

Museum photographs published through the Global Biodiversity Information Facility (GBIF) are the
largest open source of fossil images and a natural training set for fossil recognition, but each
photograph is taken by one museum, with its own setup, preparation habits and holdings. I asked
whether frozen vision models learn the fossil or the museum. I embedded openly licensed fossil photographs (CC0 or CC BY 4.0)
from six museums with frozen DINOv2 and SigLIP 2 and read them with linear probes over
specimen-grouped folds, across fourteen pre-registered experiments. A class probe loses 0.29
[0.26, 0.30] and 0.32 [0.29, 0.33] balanced accuracy on a museum it has never seen. The museum
stays readable inside a single genus (47 genera) and, where it can be tested, inside a single
species, so it is not which taxa a museum holds. The background alone keeps all of the museum
signal, the fossil cut out on white keeps 83 to 86% of it, and inside the cutout most of it is
gross shape: a convex hull of the outline keeps 84 to 86%. A ConvNeXt trained with class labels
gives the same verdict on all eight registered results. Four experiments failed their own quality
gates and are reported as failed. Why fossils from different museums differ in shape is left
open; preparation, completeness and which pieces get photographed are all candidates. Anyone
training on museum photographs should hold out whole museums when testing, and should not assume
that cutting out the background removes the museum.

## Plain language summary

Museums have put photographs of many thousands of fossils online for anyone to use, and these
photographs are an obvious way to teach computers to recognise fossils. But each museum
photographs its fossils in its own way. I tested whether computer vision models pick up which
museum took a photograph instead of what the fossil is. They do. A model that learns fossil types
from some museums does much worse on photographs from a museum it has not seen. The museum can
still be recognised when every photograph shows the same genus or even the same species, when the
background is removed, and when only the outline of the fossil is left. Anyone building fossil
recognition tools from museum photographs should test them on museums the tool has never seen.

## Data and code for review

The analysis code, the pre-registrations, the embeddings' hashes and every result file are
provided to reviewers as an anonymised archive, `paperB_review_archive.zip`, uploaded with the
submission. The public repository and its archived release are cited after review. The
photographs are public occurrence media on GBIF, CC0 or CC BY 4.0 depending on the museum; the eight source datasets are listed under
Data Sources.

## References

Beery, S., Van Horn, G., and Perona, P. 2018. Recognition in terra incognita, p. 456--473. In
Ferrari, V., Hebert, M., Sminchisescu, C., and Weiss, Y. (eds.), Computer Vision, ECCV 2018.
Springer, Cham. https://doi.org/10.1007/978-3-030-01270-0_28

Belrose, N., Schneider-Joseph, D., Ravfogel, S., Cotterell, R., Raff, E., and Biderman, S. 2023.
LEACE: perfect linear concept erasure in closed form. Advances in Neural Information Processing
Systems, 36. https://arxiv.org/abs/2306.03819

DeGrave, A.J., Janizek, J.D., and Lee, S.-I. 2021. AI for radiographic COVID-19 detection selects
shortcuts over signal. Nature Machine Intelligence, 3:610--619.
https://doi.org/10.1038/s42256-021-00338-7

Geirhos, R., Jacobsen, J.-H., Michaelis, C., Zemel, R., Brendel, W., Bethge, M., and Wichmann,
F.A. 2020. Shortcut learning in deep neural networks. Nature Machine Intelligence, 2:665--673.
https://doi.org/10.1038/s42256-020-00257-z

GBIF.org. 2026. Derived dataset of 8,623 occurrence records from 8 datasets, accessed through the
GBIF occurrence API, 7 December 2026. DOI withheld for anonymous review.

Hedrick, B.P., et al. 2020. Digitization and the future of natural history collections.
BioScience, 70:243--251. https://doi.org/10.1093/biosci/biz163

Koh, P.W., et al. 2021. WILDS: a benchmark of in-the-wild distribution shifts. Proceedings of the
38th International Conference on Machine Learning, PMLR, 139:5637--5664.

Liu, Z. and He, K. 2025. A decade's battle on dataset bias: are we there yet? International
Conference on Learning Representations (ICLR 2025). https://arxiv.org/abs/2403.08632

Liu, Z., Mao, H., Wu, C.-Y., Feichtenhofer, C., Darrell, T., and Xie, S. 2022. A ConvNet for the
2020s. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR),
11976--11986. https://doi.org/10.1109/CVPR52688.2022.01167

Oquab, M., et al. 2024. DINOv2: learning robust visual features without supervision. Transactions
on Machine Learning Research. https://openreview.net/forum?id=a68SUt6zFt

Ravi, N., et al. 2025. SAM 2: segment anything in images and videos. International Conference on
Learning Representations (ICLR 2025). https://arxiv.org/abs/2408.00714

Torralba, A. and Efros, A.A. 2011. Unbiased look at dataset bias. Proceedings of the IEEE
Conference on Computer Vision and Pattern Recognition (CVPR), 1521--1528.
https://doi.org/10.1109/CVPR.2011.5995347

Tschannen, M., et al. 2025. SigLIP 2: multilingual vision-language encoders with improved semantic
understanding, localization, and dense features. arXiv. https://arxiv.org/abs/2502.14786

Wightman, R. 2019. PyTorch Image Models. Computer software, GitHub.
https://github.com/huggingface/pytorch-image-models

Zech, J.R., Badgeley, M.A., Liu, M., Costa, A.B., Titano, J.J., and Oermann, E.K. 2018. Variable
generalization performance of a deep learning model to detect pneumonia in chest radiographs: a
cross-sectional study. PLOS Medicine, 15:e1002683. https://doi.org/10.1371/journal.pmed.1002683

Zheng, P., et al. 2024. Bilateral reference for high-resolution dichotomous image segmentation.
CAAI Artificial Intelligence Research, 3:9150038. https://doi.org/10.26599/AIR.2024.9150038
