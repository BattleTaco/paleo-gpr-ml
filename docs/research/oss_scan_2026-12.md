# Open-source tools and recent work worth knowing (scan, 2026-12-04)

A quick web scan (search results and abstracts, not full papers or code reviews) for tools that
could help with synthesis, labelling, explainability and sim-to-real. Each entry says what it
would do for **this** project and whether I'd use it. Nothing here has been installed or run.
It complements the literature report in `docs/research/gpr_readout_and_transfer/report.md`.

## Ranked for the paper

| # | What | Use here | Verdict |
|---|---|---|---|
| 1 | gprMax's built-in commercial antenna models (GSSI 1.5 GHz-like, MALA 1.2 GHz-like); Edinburgh work matched modelled and measured crosstalk to about 98% ([gprMax antenna docs](https://gprmax.readthedocs.io/en/latest/examples_antennas.html), [Northumbria](https://nrl.northumbria.ac.uk/id/eprint/31274/)) | Robustness check: does the lens effect (base echo over top, box slide) survive a real antenna instead of a Hertzian dipole? Answers "your source is idealized". These models are 3D, so it's a GPU job on a handful of cells, not the whole sweep. | **Do it**, after A6 |
| 2 | Res-SAM, click-prompted Segment Anything for GPR anomalies ([arXiv:2504.18802](https://arxiv.org/abs/2504.18802)); SAM-SP and its Seg-GPR set ([arXiv:2408.12364](https://arxiv.org/pdf/2408.12364v1)) | H1d: draw bone extents on real figure crops from one click instead of by hand, which makes the real-data boxes less subjective. Self-reported accuracy (>85%), so check on a few crops first. | **Try** for H1d labelling |
| 3 | EigenCAM via pytorch-grad-cam, or the YOLOv8_Explainer wrapper ([pytorch-grad-cam](https://github.com/UCDvision/pytorch-grad-cam), [YOLOv8_Explainer](https://github.com/Spritan/YOLOv8_Explainer), [Datature tutorial](https://www.datature.io/blog/understanding-your-yolov8-model-with-eigen-cam)) | Supplementary heatmaps. The occlusion test (note 15) already answers the causal question more directly; EigenCAM is class-agnostic and descriptive only. | Optional figure |
| 4 | Labelled real B-scan sets on Roboflow Universe, listed as CC BY 4.0 (unverified) ([GPR_Hyperbola](https://universe.roboflow.com/model-training-wsbjq/gpr_hyperbola-9iabm), [gpr work](https://universe.roboflow.com/ad15/gpr-work)) | A real-clutter check of the detector's false-positive rate (Cnull is 0.54 per image on synthetic nulls). Not bone, so not evidence for H1d. Licences and labels need checking before use. | Maybe |
| 5 | PCFlow, physics-conditioned flow matching trained on gprMax data ([arXiv:2609.07300](https://arxiv.org/pdf/2609.07300)); a DDPM patch generator ([Drexel/SPIE 2025](https://researchdiscovery.drexel.edu/esploro/outputs/conferenceProceeding/Synthetic-ground-penetrating-radar-image-generation-using/991022078780904721)) | Fast synthetic B-scans. For this paper they'd add a confound (a learned generator between the physics and the detector), and gprMax is already cheap here (800 B-scans in a few hours on CPU). | **Not** for the core claims |
| 6 | Deep-learning forward solvers: encoder-decoder B-scan surrogate, about 12 ms per B-scan ([arXiv:2207.06527](https://arxiv.org/pdf/2207.06527)); an automated ML forward solver built on gprMax ([gprMax PR #294](https://github.com/gprMax/gprMax/pull/294), merge status unknown); UA-Net using one inside inversion ([arXiv:2601.10284](https://arxiv.org/abs/2601.10284)) | Only worth it for very large sweeps or inversion. Not our bottleneck. | Skip for now |
| 7 | readgssi and GPRPy for raw GSSI files ([readgssi](https://pypi.org/project/readgssi/)) | Only if we get raw field data (for example a measured dataset like Stadler et al., in the report). Published figures are images, not raw traces. | Later |

## What the scan did not find

- No public GitHub repo for diffusion-based synthetic B-scan generation (only papers).
- No study combining domain randomization of antenna and ground with detector transfer.
- No labelled real fossil-bone B-scan dataset. The digitized-figure route in
  `docs/planning/h1d_real_anchor_plan.md` remains the only option for H1d.

These gaps line up with the report's finding that polarity and sign-free inputs are untested in
GPR deep learning, so the A5 result stands as new.
