# Paper figures and tables (experiment_03, section 9 plan)

Everything here is on the A9 geometry-grouped folds, 800 MHz, with intervals from a bootstrap
over the 16 geometry groups (10,000 draws). Regenerate T1 and F2 to F4 with
`python -m src.visualization.paper_figures`; an arm whose summary isn't written yet is left out.

| item | file | status |
|---|---|---|
| T1 condition x metric table | `t1_h1_by_arm.md`, `t1_h1_by_arm.csv` | all four arms, including RT-DETR (A10) |
| T1b recall at 0.1 FP per image | `t1b_recall_by_arm.md`, `t1b_recall_by_arm.csv` | registered secondary metric, no verdicts (the 0.10 bar is for AP) |
| S-P1 small-cluster check (post hoc) | `s_small_cluster_check.md`, `.json` | leave one group out, sign-flip test, BCa, for H1a and D on every A9 arm (`python -m src.models.small_cluster_check`) |
| F6 fidelity against an exact 1D prediction | `f6_fidelity.png` | Schettino-style layers, 400 MHz (`python -m src.visualization.plot_f6_fidelity`) |
| S3 amendment timeline | `s3_amendments.md` | every protocol change with its registering commit |
| F1 synthetic examples and the polarity flip | `f1_examples.png` (`python -m src.visualization.plot_f1_examples`) | done |
| F2 transfer gap H1a, both architectures | `f2_h1a_by_arm.png` | YOLOv8n arms and RT-DETR |
| F3 sign control (mirror D) | `f3_mirror_d_by_arm.png` | same |
| F4 recovery H1c | `f4_h1c_recovery.png` | main arm only (DA baseline dropped, D5) |
| F5 real anchor (H1d, A8) | `f5_real_anchor.png` (`python -m src.visualization.plot_a8_anchor`) | done, A9 detectors; Schettino pixels (CC BY 4.0), Garilli as scores only |
| F6 fidelity against published data | `../gprmax_fidelity_schettino_triplet.png` | exists |
| supporting: AP against signed r | `../transfer_vs_r_iou05_a9.png`, `../transfer_vs_r_hit_a9.png` | A9 folds |
| supporting: antenna check (A7) | `../a7_antenna_ascans_limestone.png`, `../a7_antenna_bscans_limestone.png` | exists |

How to read F2 and F3 together: the IoU 0.5 points are large in every arm, so the detector does
mislocalize dense targets. The column-hit points are the test of whether it finds them at all.
In F3 they sit on zero in every arm, so the reflection sign by itself costs nothing at detection
level.
