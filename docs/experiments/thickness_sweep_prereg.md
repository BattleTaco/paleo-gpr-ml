# Thickness sweep: frozen rule and criterion (pre-registration)

**Written and committed 2026-12-04, before any thickness-sweep model was simulated.**
Context: note 15 ("Result: the arc rule fails its confirmation") and deviation D1 in
experiment_03. Write-up of the results goes in `docs/notes/16_thickness_sweep.md`.

## Why this sweep

At 400 MHz on 8 to 10 cm targets the arc rule failed its held-out check (12 of 14 decided, 1
wrong: sand, r = -0.20, theta -21 deg). My explanation was tuning: the target thickness is near a
quarter wavelength inside the target, the top and base echoes merge, and the first arrival stops
carrying the sign of r. That explanation came from two points. This sweep tests it over the whole
range of thickness, with the rule frozen exactly as it was on 2026-12-03.

## The frozen rule

Nothing below gets changed after any sweep result is seen. All of it is imported unchanged from
`src/data/check_gprmax_fidelity.py` at commit ae9953c.

- **Readout trace.** Scattered field at the apex: `target - null`, where `null` is the same scene
  with the target eps set to the host eps (target sigma 0, as the generator writes it).
- **References.** `signed_references`: flat host-over-air (r > 0) and host-over-PEC (r = -1)
  reflectors at the target's top depth, seen from the same antenna pair, same domain, same dx, same
  time window, minus the empty half-space.
- **Phase.** `phase_polarity` -> `phase_rotation`: best constant phase rotation theta of the air
  reference's first arrival onto the target's first arrival, lags within a quarter period, first
  arrival cut by `_first_window` (`FIRST_PEAK_REL = 0.2`).
- **Rule.** `arc_sign(theta_air)` with `ARC_BOUNDARIES_DEG = (-45, 135)` and
  `ARC_ABSTAIN_DEG = 20`. +1 on (-45, 135), -1 on the other arc, 0 (abstain) within 20 deg of
  either boundary.

The band rule (`sign`, both references within 60 / beyond 120 deg) is reported next to it as a
diagnostic, same as in note 15. It is not tested here.

## The criterion

This is the criterion the 400 MHz confirmation failed (note 15): **pass = no wrong sign among
gated points (|r| >= 0.10); the abstain rate is reported whatever it is.** Every point in this
sweep has |r| >= 0.10, so every point is gated. A point is wrong when `arc_sign` is nonzero and
differs from the sign of r. An abstention is not wrong.

## Where the sign is predicted not to be observable (fixed now, from physics)

If I let the data define the band and then test the rule outside it, the test passes by
construction. So the band the pass/fail is scored against is set now, from the thin-bed physics,
with h the target thickness (cylinder diameter) and lambda_in = c / (f sqrt(eps_target)), f the
Ricker centre frequency:

- Below h / lambda_in = 1/8 the target is a thin bed (Widess 1973). The echo is close to
  r tau w'(t), a 90 deg rotated wavelet whose rotation direction carries the sign of r. That is
  what the arc rule was built for.
- Above h / lambda_in = 1/2 the base echo arrives at least one period (2h / v_in = 2 (h /
  lambda_in) / f) after the top, which is about the length of the readout window (half a period
  before the pick to one period after). The first arrival is then the top echo on its own.
- Between them is tuning: top and base echoes overlap inside the readout window.

**Predicted band B_pred = [1/8, 1/2] in h / lambda_in.**

### Primary test

The frozen rule **passes** if it makes no wrong call on any point with h / lambda_in outside
B_pred (both hosts, both frequencies, all four r pooled). One wrong call outside B_pred is a fail.
Abstentions outside B_pred are reported, not failures.

### Reported, not tested

- Per point: theta (air and PEC references), arc_sign, right or wrong, abstain.
- Decided fraction and correct fraction per h / lambda_in value, overall and per host and
  frequency.
- **Empirical band**: the smallest interval on the sweep grid that contains every wrong call,
  pooled and per (host, frequency). Also the span where any point abstains. This is the answer to
  "where is the first-arrival sign not observable", but it is descriptive: it is not used to score
  the rule.
- Whether 400 and 800 MHz collapse onto one curve in h / lambda_in (they should if this is only
  tuning; the fixed top depth and antenna offset are not scaled with wavelength, so they may not).

## Design (also fixed now)

- Hosts: dry sand eps 4.0, limestone eps 8.4. r in {+0.20, +0.10, -0.10, -0.20}, target eps from
  `eps_for_reflection`. Frequencies 400 and 800 MHz.
- h / lambda_in: 12 log-spaced values from 1/20 to 2. h is varied through the cylinder radius at
  fixed frequency, radius = h / 2.
- Geometry: 2D, as in the A1 set. Target top fixed at 0.11 m below the surface (the top depth of
  the failed confirmation point), target centred under the antenna pair (tx and rx at x0 -+ 0.02 m),
  air gap 0.04 m, host sigma 0.005 S/m, target sigma 0.
- Domain grows with the target and stays at least as big as the A1 domain: margin
  m = max(0.10 m, lambda_host / 2); width = max(0.50, h + 2 m); ground depth =
  max(0.30, 0.11 + h + m). That keeps the target fully inside the ground with at least m of host
  between it and the PML (the A1 generator only asked for 3 cm).
- dx: the largest of 2, 1, 0.5 or 0.25 mm that puts at least 16 cells across h. 2 mm everywhere
  except the thinnest targets.
- Time window: max(12 ns, t_base + 5 / f), where t_base is the two-way time to the target base.
  Long enough to record the base echo, as the 12 ns window did for the confirmation set.
- Only the apex A-scan is simulated (the readout only uses the apex trace): target, null and the
  three reference models (empty, air, PEC) per point, 5 single-trace models x 192 points = 960
  runs, all on the GPU (gprMax 4.0.2, OpenCL). No CPU solver runs.

### Method checks before the sweep counts

1. **Apex-only shortcut.** Rebuild the failed confirmation point (sand, r = -0.20, radius 4 cm,
   centre 15 cm, 400 MHz, the A1 domain and antenna position) as a single-trace model on the GPU
   and read it the same way. It has to give theta within 5 deg of the B-scan's -21 deg. If it
   doesn't, the sweep isn't run until I know why.
2. **dx.** Re-run the thinnest point and one point inside B_pred at half the dx. Reported, and if
   any arc_sign flips, the affected points get flagged in the write-up.

## Amendment, 2026-12-04, before any sweep point was simulated

Only method check 1 had run when I made these (it passed: single-trace theta -21.0 deg, same as
the B-scan, trace correlation 0.99999999). No sweep point had been simulated or read.

- **dx floor is 0.5 mm, not 0.25 mm.** `layered_in` in `check_gprmax_fidelity.py`, which
  `signed_references` uses for the reference models, writes dx and positions with 4 decimals, so
  0.25 mm would be written as 0.0003 and the references would sit on a different grid from the
  target. I can't edit that file. So dx choices are 2, 1 and 0.5 mm. The thinnest targets at 800
  MHz (h under 8 mm) get fewer than 16 cells across h, down to about 8.6 at the very thinnest.
- **dx check direction.** For the thinnest point, already at the 0.5 mm floor, check 2 compares
  against 2x dx (1 mm) instead of half. The point inside B_pred is still compared at half its dx.
- The generator's `build_input_file` writes 3 decimals, so the sweep writes its own cylinder
  model (`cylinder_in`), the same lines with more decimals. A test checks the two agree on an A1
  scene.

Rule, criterion and B_pred are unchanged.
