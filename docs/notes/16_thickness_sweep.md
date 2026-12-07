# Thickness sweep: where the first arrival stops carrying the sign of r

**Date**: 2026-12-07 (sweep started 2026-12-04, finished 2026-12-07)
**Pre-registration**: `docs/experiments/thickness_sweep_prereg.md` (commits 3691399 and cd60fb8,
both before any sweep model ran)
**Code**: `src/data/run_thickness_sweep.py`, `tests/test_run_thickness_sweep.py`,
`configs/thickness_sweep.yaml`
**Tables**: `results/tables/thickness_sweep_points.csv` (per point),
`results/tables/thickness_sweep.csv` (fractions), `results/tables/thickness_sweep_summary.json`
(verdict), `results/tables/thickness_sweep_anchor.json` (method check 1),
`results/tables/thickness_sweep_dx_check.json` (method check 2)
**Figures**: `results/figures/thickness_sweep_fractions.png`, `results/figures/thickness_sweep_theta.png`
**Feeds**: paper A, deviation D1 (Section 2.3, Limitations, Appendix C, Table A2).

---

## Short version

- **The frozen arc rule passes.** No wrong sign call outside the predicted band
  B_pred = [1/8, 1/2] in h / lambda_in. In fact no wrong call anywhere: 128 of 192 points decided,
  all 128 right, 64 abstained.
- The one wrong call I know of is still the failed confirmation point (sand, r = -0.20, 400 MHz,
  theta -21 deg). It sits at h / lambda_in = 0.32, inside B_pred, and between two sweep grid values
  (0.27 and 0.37), so the sweep itself never landed on it. That fits the tuning explanation; it
  doesn't prove it.
- What the rule does in the hard region is abstain, not guess. Abstentions run from the thinnest
  point up to h / lambda_in = 0.52, and they are heaviest at the thin end, 0.05 to 0.14, which is
  the thin-bed regime the arc rule was built for. That part I didn't predict.
- From h / lambda_in = 0.37 up, every point is decided and right except two limestone abstentions
  at 0.52.

## What ran

Two hosts (dry sand eps 4, limestone eps 8.4), r = +0.20, +0.10, -0.10, -0.20, 400 and 800 MHz,
12 thicknesses log-spaced from h / lambda_in = 0.05 to 2. One apex A-scan per point plus null and the
three signed reference models, 960 single-trace gprMax runs on the GPU. The rule was imported
unchanged from `check_gprmax_fidelity.py` at ae9953c.

**Method check 1 (anchor)** passed before the sweep: the single-trace rebuild of the failed
confirmation point gives theta -21.0 deg, the same as the B-scan, trace correlation 0.99999999.

**Method check 2 (dx)**: the thinnest point (limestone, r = -0.20, 800 MHz, 0.5 mm against 1 mm) and
one point inside B_pred (sand, r = -0.20, 400 MHz, h / lambda_in 0.27, 2 mm against 1 mm) give the same
theta to the degree (-54 and -36) and the same call (abstain). No flips, so no points are flagged.

**Interrupted run.** The first run on 2026-12-04 stopped at model 325 of 960, after the
pre-registration and before anything was read. One output file was corrupt (half written when it
stopped). I renamed it to `dry_sand_rm010_f0800_h06/target.h5.corrupt_20261204`, and the resumed run
on 2026-12-07 simulated it again along with the 630 models still missing. Nothing in the rule, the
grid or the criterion changed between the two runs.

## Result

Decided and correct fraction per thickness, all 16 points per value (both hosts, both frequencies,
all four r):

| h / lambda_in | 0.05 | 0.07 | 0.10 | 0.14 | 0.19 | 0.27 | 0.37 | 0.52 | 0.73 | 1.02 | 1.43 | 2.00 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| decided | 8 | 1 | 3 | 6 | 8 | 8 | 16 | 14 | 16 | 16 | 16 | 16 |
| wrong | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

- Outside B_pred: 128 points, 0 wrong, 38 abstained (36 of them below 1/8). **Pass.**
- Abstentions by r: -0.20: 24, -0.10: 20, +0.10: 11, +0.20: 9. Dense targets abstain about twice as
  often as low-eps ones.
- 400 and 800 MHz give nearly the same abstention pattern per host when plotted in h / lambda_in,
  so the scaling holds even though the top depth and antenna offset aren't scaled with wavelength.
  Limestone abstains a little further up (to 0.52) than sand (to 0.27).

## What I make of it

The prediction I registered was about wrong calls, and it held: the first-arrival sign is never
called wrong outside the tuning band, and the only known wrong call is inside it. But the sweep
also says something I didn't write down beforehand. The rule's weak spot isn't only tuning. Below
about h / lambda_in = 0.14 it mostly abstains, so for thin targets the phase lands near one of the
arc boundaries instead of on the 90 deg rotation the thin-bed picture gives. I don't have a clean
explanation for that yet. My guess is the antenna offset and the near field at an 11 cm top depth,
which the 1D thin-bed argument ignores, but that's a guess and I'm not testing it here.

For the paper this changes D1 from "one failed point, explained by tuning" to "a frozen rule that
never calls the sign wrong across a 40x range of thickness, abstains in about a third of cases, and
abstains most for thin targets". That's a more useful statement for anyone who wants to read r's
sign from field data: the rule is safe, not always decisive.

## Still open

- Why thin targets abstain (offset, near field, or the first-window cut at 0.2 of the peak).
- Whether a grid point at 0.32 would reproduce the wrong call. I'm not adding one now; the sweep
  grid was fixed in advance and the anchor already is that point.
