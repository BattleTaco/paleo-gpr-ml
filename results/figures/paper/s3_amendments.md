# S3. Every change to the experiment 03 protocol, in order

Full text of each entry: `docs/experiments/experiment_03_transfer.md`, section 11. The commit is
the first one that contains the entry, so its timestamp is when the change was fixed in the
public repository. "Before" says which data existed when it was written.

| ID | Registered (commit, date) | Written before | What changed | Effect on reported verdicts |
|---|---|---|---|---|
| A1 | 67690c5, 2026-12-03 | the full synthetic set | The bone class becomes a sweep of signed r relative to the host, with mirror pairs ±0.1, ±0.2, ±0.3 as the sign control. Prompted by Schettino et al.'s bone being low-eps | Defines H1a, H1b and H1d as reported |
| D1 to D3 | 45772f2, 2026-12-03 | the full synthetic set | 400 MHz reported but not gated (tuning regime); hyperbola velocity reported as biased, kinematics gated on a full-space control; Schettino check against an exact 1D prediction | 400 MHz out of every claim |
| A2 | 3d02006, 2026-12-04 | any training | Grouped 5-fold CV over scene cells, 5 seeds | Replaced by A9 |
| A3 | c923d9a, 2026-12-04 | any training | Label boxes fixed (top echo through one host period past the base); IoU 0.3 reported for sensitivity | Label convention for the main arms |
| A4 | 9521983, 2026-12-04 | any training | Column-hit check that must agree with IoU 0.5; null images as negatives in every set; the four verdict categories | Defines "box-confounded" and "hit-only" |
| D4 | 9d91ac0, 2026-12-04 | any training | Hilbert wrap-around bug in the gate readout fixed; all 720 rows diffed, only the 4 broken rows changed | Gate passes on the full set |
| A5 | fa696b2, 2026-12-04 | any envelope image | Sign-free envelope input arm | Same verdicts as the signed input |
| A6 | f4ad71f, 2026-12-04 | any physics label | Labels drawn from the target's own velocity, detectors retrained | H1a at column hit falls to 0.04 (box-confounded) on this arm |
| A7 | e6a556b, 2026-12-04 | any antenna run | 3D GSSI-like and MALA-like antenna models | Lens holds 8 of 8; box slide 2 of 4 cells |
| A8 | 4d13096, 2026-12-05 | any crop | H1d rewritten to test the controlled predictions on published radargrams | Detection not supported; dense half untestable |
| A9 | 8a2d639, 2026-12-05 | any retraining | Folds and bootstrap grouped by geometry (16 groups) after a leak check | H1a to supported, H1c to hit-only; A9 is the reported protocol |
| A10 | 8a2d639, 2026-12-05 | any RT-DETR run | Second detector family, RT-DETR-l | Same verdicts as YOLOv8n |
| D5 | 8a2d639, 2026-12-05 | any DA run | Adversarial domain-adaptation baseline (C3c) dropped | None; reason in the entry |
| Recall | 6f27234, 2026-12-06 | (computed late) | The registered secondary metric, recall at 0.1 FP per image, had not been computed; added as T1b | None; T1b carries no verdicts |
| P1 | 5461c1b, 2026-12-06 | the P1 run | Post hoc small-cluster check (leave one group out, sign-flip test, BCa) | None by design; flags that the column-hit H1a clears 0.10 only with all 16 groups |

Fifteen rows: the ten amendments A1 to A10, deviations D1 to D5, the late recall metric and P1. Every entry that changed how a
result is computed was committed before the data it governs existed, except the recall entry,
which adds a registered metric that had been left out, and P1, which is post hoc by label.
