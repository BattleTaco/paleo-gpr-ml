# 17. Why the Schettino FDTD peaks came out 1.19 to 1.31 times the 1D prediction

Date: 2026-12-04. Branch `gprmax-5090`.

## What was open

Decision D3 (note 15) moved check 4 to a waveform match against an exact 1D layer-stack
prediction. All six variants pass with r between 0.961 and 0.990. But the FDTD peaks ran 1.19 to
1.31 times the 1D peaks, and I left that open and ungated. It bothered me because I expected a
finite slab to come out smaller than an infinite interface, not bigger. H1 leans on
amplitude-matched mirror pairs, so I didn't want an unexplained scale factor sitting in the
simulator.

The setup: a 40 cm wide slab (x 0.10 to 0.50 m) at 30 cm depth in eps 4.5 sediment, 400 MHz
Ricker, 2 mm grid, source and receiver 4 cm apart over the slab centre. `stack_prediction()` takes
the run's own flat host-over-air reflection (`ref_pos`, an air half-space across the whole
domain at the same depth), divides by r_ref = 0.359, and multiplies by the exact stack response.

All new runs were single A-scans on the 5090 through OpenCL, because the CPU was busy with the
800-model job. GPU and CPU agree to 5e-6 of the peak on the same model, same as in note 15.
Scratch runs are in `data/processed/synthetic/fidelity/amp_offset/`.

## Answer

It's the slab width. A 40 cm slab at 30 cm depth is close to the width where a finite reflector
returns the most energy. The 1D prediction describes a laterally infinite layer, and that layer
returns less. Once I run the same stacks across the full domain width, FDTD and 1D agree to
within 4% in peak and r goes up to 0.991 to 0.999.

| variant | r vs 1D, 40 cm slab | peak ratio, 40 cm | r vs 1D, full width | peak ratio, full width | width gain (40 cm / full) |
|:-|:-|:-|:-|:-|:-|
| porous 2.5 | 0.984 | 1.300 | 0.991 | 0.986 | 1.319 |
| porous 2.5 on Mn | 0.990 | 1.225 | 0.996 | 0.962 | 1.274 |
| bone 9 | 0.981 | 1.310 | 0.999 | 1.026 | 1.277 |
| bone 9 on Mn | 0.978 | 1.189 | 0.996 | 0.980 | 1.213 |
| bone 15 | 0.984 | 1.306 | 0.998 | 1.033 | 1.264 |
| bone 15 on Mn | 0.961 | 1.185 | 0.996 | 1.001 | 1.184 |

The width gain on its own accounts for the whole offset. What's left on the full-width runs
(0.96 to 1.03) is the reference-contrast effect in hypothesis 2 below.

## Why a finite slab can be bigger

I had the intuition backwards. A wider reflector isn't always a stronger one. The part of an
infinite interface that reflects in phase at the receiver is the first Fresnel zone. At 400 MHz in
eps 4.5 the wavelength is 0.353 m, so at 30 cm depth the first zone (two-way path within a
quarter wavelength of the vertical) is 0.49 m wide. The zones further out come back partly out of
phase and pull the peak down. Cut the reflector off near the edge of the first zone and you drop
those cancelling parts. The edge diffractions then land on top of the main pulse instead of
fighting it.

To check this wasn't a story I made up after the fact, I swept the slab width in a 1.6 m wide
domain (same depth, same source, slab centred under the antenna pair). Peak ratio against the
same 1D prediction:

| slab width (m) | bone 9 | porous 2.5 |
|:-|:-|:-|
| 0.10 | 0.557 | |
| 0.20 | 0.985 | 0.904 |
| 0.30 | 1.293 | 1.242 |
| 0.36 | 1.344 | 1.319 |
| 0.40 | 1.310 | 1.300 |
| 0.44 | 1.231 | 1.228 |
| 0.50 | 1.079 | 1.065 |
| 0.60 | 0.972 | 0.923 |
| 0.80 | 1.023 | 0.983 |
| 1.00 | 1.026 | 0.986 |
| 1.20 | 1.026 | 0.986 |
| full | | 0.986 |

That's the textbook Fresnel zone curve: it rises, peaks at about 0.36 m, dips under 1 just past
the first zone width, overshoots a little, then settles at the infinite-layer value from about
1 m on. The 40 cm slab in check 4 sits right next to the peak. The 40 cm entries in the 1.6 m
domain (1.310, 1.300) match the original 0.6 m domain runs (1.310, 1.300) to three decimals, so
the domain size and the PML play no part.

## The other hypotheses

**1. Finite slab width.** Explains it, see above.

**2. Reference interface behaves differently from a slab top.** Real, but small. I ran flat
half-spaces at 30 cm with eps 1, 2.5, 9, 15 and 65, and divided each peak by its own |r|. In
1D those numbers would be identical. In FDTD they're 241 (air), 254, 248, 252 and 257. So the
"unit response" drifts by up to 6% with contrast, with the air reference at the low end. That's
why the full-width runs land at 0.96 to 1.03 and not at exactly 1.00. My guess at the mechanism
is the wide-angle part of a 2D line source this close to the reflector (the depth is less than
one wavelength). Past the critical angle the reflection coefficient goes complex, so those
components don't stack on the peak, and the critical angle depends on the contrast. I didn't try
to prove that. Swapping in a reference with the same contrast as the slab top moves the full-width
peak ratios to 0.94 to 0.99 (corr 0.995 to 1.000), so the reference choice is worth a few percent
and not 30.

I also ran the case that matters for H1: flat mirror pairs at +r and -r, peak divided by r.

| r | +r / -r at 400 MHz | +r / -r at 800 MHz |
|:-|:-|:-|
| 0.1 | 1.062 | 1.030 |
| 0.2 | 1.003 | 1.005 |
| 0.3 | 0.969 | 0.990 |

**3. Deconvolution window or wavelet cut.** Not involved. The amplitude ratio is taken on the raw
scattered trace against the raw prediction, and the Wiener deconvolution only feeds the spike
strings. The ratio over the whole trace equals the ratio inside the 6 to 11.5 ns window for every
variant. The FDTD and 1D peaks sit at the same times (within 0.07 ns). It's also not the grid:
the ratios are the same to three decimals at 2, 1 and 0.5 mm.

**4. Loss.** Not involved. With the host sigma at 0 instead of 0.005, the bone 9 ratio is 1.317
instead of 1.310. Loss takes 22% off the reference peak, but the reference and the slab share the
same path, so it cancels.

**5. Anything else.** Nothing else showed up. The empty run on the GPU matches the cached CPU run
to 5e-6, so it isn't a backend difference either.

## What this means for the gate

The correlation criterion (`SCHETTINO_MIN_CORR_1D = 0.90`) isn't affected. Correlation doesn't
care about scale, and the full-width runs correlate better than the 40 cm ones (0.991 to 0.999
against 0.961 to 0.990). The lower r on the finite slab is the edge diffractions bending the
waveform a little. So the 40 cm slab is the harder test, and I'm keeping it as the gated scene.
The gate threshold and the gated numbers don't change, and the A1 gate stays `pass: true`.

## What this means for H1's mirror pairs

The mirror-pair test compares a +|r| target with a -|r| target of the same size and shape, so the
geometric gain is the same on both sides and cancels to first order. What doesn't cancel is how
much the gain depends on the material. On these slabs the gain runs 1.26 to 1.32 for single slabs
and 1.18 to 1.27 with the Mn layer under them. The flat-interface contrast effect at 800 MHz (the
gated frequency) is within 3% between +r and -r. Both are well inside the [0.8, 1.25] pair window,
so the gate's pair test holds.

Two things I want to keep in mind going forward:

- A simulated amplitude from a finite target isn't a reflection coefficient. Its size relative
  to the 1D |r| depends on target width against the Fresnel zone, from 0.56 (10 cm slab) to 1.34
  (36 cm slab) here. Anything that reads |r| off a simulated or real amplitude, or calibrates one
  against the other, has to carry that factor. Comparing within a matched geometry is fine.
- The 800 MHz cylinder pairs in the A1 set come out at 0.92 to 1.02 (the low-eps member a bit
  weaker at r 0.3). That's more than the 1% I see on flat interfaces at r 0.3, so this note
  doesn't explain it. It passes the window, and I haven't chased it.

## Code change

`src/data/check_gprmax_fidelity.py`:

- `schettino_variant_boxes()` builds every check 4 model. Each 40 cm slab gets a `_fullwidth`
  twin that spans the whole domain, PML included.
- `schettino_scenes()` now reports three extra numbers per variant, none of them gated:
  `_corr_1d_fullwidth`, `_amp_ratio_1d_fullwidth` and `_width_gain`. The convergence runs skip
  the twins.
- `run_gprmax()` takes a `backend` (via `gprmax_cmd()`, same flags as `run_gprmax_models.py`),
  and `main()` has `--backend` and `--schettino-only`. The second reruns check 4 and swaps its
  block into the existing summary JSON, so I don't have to rerun the whole A1 gate for it.
- The `stack_prediction()` docstring now says it only holds for a laterally infinite stack.

Tests in `tests/test_check_gprmax_fidelity.py`: the backend flags, the full-width twins (same
depths and materials, full span, absent when switched off), and the summary update recomputing
the gate. I reran check 4 with
`python -m src.data.check_gprmax_fidelity --tag a1 --schettino-only --backend opencl`. The six
new twins took about a minute on the 5090, and the existing 2 mm runs came from the cache.
`results/tables/gprmax_fidelity_summary_a1.json` got the new fields and nothing else changed.
