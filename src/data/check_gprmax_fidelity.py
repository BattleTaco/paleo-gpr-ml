"""Fidelity check for the controlled gprMax B-scans (experiment_03 section 3.2).

What I check, and why
---------------------
Before any synthetic B-scan is used for training I need to know the simulator is giving me the
physics I think it is. Every scene in the controlled set has a ``null`` twin with the exact same
geometry and the target eps set equal to the host, so ``target - null`` is the field scattered by
the target alone (the direct wave and everything else cancel exactly). All checks below run on
that scattered field.

1. **Polarity.** I don't trust "positive" or "negative" in the abstract, because the sign of a
   recorded pulse depends on the source and the receiver. Air in sand or limestone has r > 0 for
   certain, so the void's top reflection at the apex trace defines "positive" and bone and
   anti_bone are read against it with an aligned correlation. Separately, two flat interfaces
   (host over air, host over eps 9) must come out opposite, as a plane-interface sanity check.
   Expected: anti_bone positive, bone negative, in every scene cell.
   (My first version compared the cylinders to the flat-interface pulse instead. In 2D a plane
   reflection and a curved-target diffraction differ in pulse phase, so that read side lobes.
   Logged in note 15.)
2. **Magnitude match of the control.** anti_bone is built to have the same |r| as bone at the
   target's top. Expected: anti_bone / bone first-arrival amplitude within [0.8, 1.25].
3. **Hyperbola shape.** I pick the first arrival in every trace and fit the travel-time curve of
   a buried cylinder (center x0, center depth zc, velocity v, known radius). Expected: fitted v
   within 5% of c / sqrt(eps_host), zc within 1 cm, x0 within one trace step (4 mm).
4. **Schettino triplet.** Schettino et al. (2024) report a + - + triplet over the Ica whale bones.
   Reading the paper closely (note 15), that triplet comes from low-eps porous bone sitting on a
   thin Mn-oxide layer (eps 60-70), not from an isolated high-eps bone. So I simulate that
   stratigraphy directly (low-eps bone slab over a 1 cm Mn layer) next to bone-alone controls,
   deconvolve the trace with the simulator's own reference wavelet, and read the spike signs.
   Under amendment A1 the porous bone is eps 2.5 (it was 2.2 in the pilot run), and the same slab
   at eps 9 (fluorapatite) and 15 (iron-mineralized) must give the mirror - + -.

A1 sweep cells (void plus one target per signed r, see generate_gprmax_models) get the sweep
version of checks 1 and 2, as written in experiment_03 section 3.2 under A1: every target with
|r| >= 0.10 must correlate with void with the sign of r, and each mirror pair (+|r|, -|r|) with
|r| >= 0.10 must have a top-amplitude ratio in the same [0.8, 1.25] window. The |r| = 0.05 points
are reported, not gated. Check 3 (hyperbola) isn't run on sweep cells while the readout is still
an open question.

I wrote the thresholds in 2 and 3 down before looking at any fitted numbers. They are my own
operational version of "report the match" from section 3.2, not part of the original
pre-registration, and note 15 says so.

Run (after run_gprmax_models.py has produced the merged B-scans):
    python -m src.data.check_gprmax_fidelity
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import hilbert

from src.config import PROCESSED_DATA_DIR, RESULTS_DIR
from src.data.forward_model_1d import C_M_PER_NS, reflection_coefficient
from src.data.process_gprmax_output import read_merged_bscan, time_gain
from src.data.run_gprmax_models import BACKEND_FLAGS

FIG_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"

# Thresholds, fixed before looking at the fitted numbers (see module docstring).
AMP_RATIO_RANGE = (0.8, 1.25)
V_TOL_FRAC = 0.05
ZC_TOL_M = 0.01
X0_TOL_M = 0.004

# Decisions of 2026-12-03 (note 15, experiment_03 deviations D1-D3). They were made after the
# results they act on, so they are logged as deviations, not as pre-registered thresholds.
# D1: polarity and sweep gates count 800 MHz only. 400 MHz on 8-10 cm targets is the tuning
# regime (thickness near lambda/4 inside the target): reported, never gated, never a polarity test.
GATE_FREQS_MHZ = (800.0,)
# D2: kinematics are gated by the full-space control (check 3b). Check 3 on the half-space cells
# is reported as the air-ground moveout bias, not gated (H1 uses no velocity).
# D3: check 4 gates on waveform agreement with an exact 1D stack prediction.
SCHETTINO_WINDOW_NS = (6.0, 11.5)
SCHETTINO_MIN_CORR_1D = 0.90
SCHETTINO_SUMMARY_SUFFIXES = (
    "_sequence",
    "_pass",
    "_hand_match",
    "_corr_1d",
    "_amp_ratio_1d",
    "_corr_1d_fullwidth",
    "_amp_ratio_1d_fullwidth",
    "_width_gain",
)


# ---------------------------------------------------------------------------------------------
# Small gprMax helpers
# ---------------------------------------------------------------------------------------------


def gprmax_cmd(in_name: str, backend: str = "cpu") -> list[str]:
    """Command line for one single-trace gprMax model on *backend* (cpu, opencl or cuda)."""
    flags = BACKEND_FLAGS[backend]
    return [sys.executable, "-m", "gprMax", in_name, "--hide-progress-bars", *flags]


def run_gprmax(in_path: Path, threads: int = 8, backend: str = "cpu") -> Path:
    """Run a single-trace gprMax model and return the output .h5 path."""
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    cmd = gprmax_cmd(in_path.name, backend)
    log = in_path.with_suffix(".log")
    with log.open("w") as fh:
        subprocess.run(
            cmd, cwd=in_path.parent, env=env, stdout=fh, stderr=subprocess.STDOUT, check=True
        )
    return in_path.with_suffix(".h5")


def read_ascan(path: Path) -> tuple[np.ndarray, float]:
    import h5py

    with h5py.File(path, "r") as f:
        return np.asarray(f["rxs"]["rx1"]["Ez"][()], dtype=float), float(f.attrs["dt"])


def layered_in(
    title: str,
    width: float,
    ground: float,
    air: float,
    dx: float,
    time_window_ns: float,
    freq_mhz: float,
    src_x: float,
    rx_x: float,
    host_eps: float,
    host_sigma: float,
    boxes: list[tuple[float, float, float, float, float, float]],
) -> str:
    """A 2D single-trace model: host half-space plus rectangular inclusions.

    ``boxes`` holds (x0, y_top_depth, x1, y_bottom_depth, eps, sigma), with depths measured down
    from the surface. Later boxes overwrite earlier ones, same as gprMax. ``eps=None`` makes the
    box gprMax's built-in perfect conductor (``pec``, r = -1 from any host).
    """
    surface = ground
    lines = [
        f"#title: {title}",
        f"#domain: {width:.4f} {ground + air:.4f} {dx:.4f}",
        f"#dx_dy_dz: {dx:.4f} {dx:.4f} {dx:.4f}",
        f"#time_window: {time_window_ns * 1e-9:.3e}",
        f"#material: {host_eps:.4g} {host_sigma:.4g} 1 0 host",
    ]
    for i, (_, _, _, _, eps, sig) in enumerate(boxes):
        if eps is not None:
            lines.append(f"#material: {eps:.4g} {sig:.4g} 1 0 m{i}")
    lines += [
        f"#waveform: ricker 1 {freq_mhz * 1e6:.4g} my_ricker",
        f"#hertzian_dipole: z {src_x:.4f} {surface:.4f} 0 my_ricker",
        f"#rx: {rx_x:.4f} {surface:.4f} 0",
        f"#box: 0 0 0 {width:.4f} {surface:.4f} {dx:.4f} host",
    ]
    for i, (x0, d_top, x1, d_bot, eps, _) in enumerate(boxes):
        y0, y1 = max(surface - d_bot, 0.0), surface - d_top
        mat = "pec" if eps is None else f"m{i}"
        lines.append(f"#box: {x0:.4f} {y0:.4f} 0 {x1:.4f} {y1:.4f} {dx:.4f} {mat}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------
# Signal readouts
# ---------------------------------------------------------------------------------------------


def envelope_pick(trace: np.ndarray, frac: float = 0.5) -> int:
    """Index of the first local envelope max after the envelope crosses ``frac`` of its max."""
    env = np.abs(hilbert(trace))
    i = int(np.argmax(env >= frac * env.max()))
    while i + 1 < env.size and env[i + 1] >= env[i]:
        i += 1
    return i


def wiener_deconvolve(trace: np.ndarray, wavelet: np.ndarray, noise: float = 0.02) -> np.ndarray:
    """Spike deconvolution with a known wavelet (frequency-domain Wiener filter).

    This is the FDTD analogue of Schettino's trace modeling: they fit a sum of shifted wavelets to a
    trace and read the spikes. Here the wavelet is the simulator's own reflection off a flat
    interface, so the spikes come out in units of that reference reflection.
    """
    n = trace.size + wavelet.size
    W = np.fft.rfft(wavelet, n)
    S = np.fft.rfft(trace, n)
    reg = noise * np.max(np.abs(W)) ** 2
    spikes = np.fft.irfft(S * np.conj(W) / (np.abs(W) ** 2 + reg), n)
    return spikes[: trace.size]


# ---------------------------------------------------------------------------------------------
# The checks
# ---------------------------------------------------------------------------------------------


def apex_index(row: dict) -> int:
    mid0 = (float(row["src_x0_m"]) + float(row["rx_x0_m"])) / 2.0
    return int(math.floor((float(row["target_x_m"]) - mid0) / float(row["trace_step_m"]) + 0.5))


def reference_wavelets(row: dict, cfg: dict, work: Path, depth: float = 0.15) -> dict:
    """Simulate empty / host-over-air / host-over-eps9 A-scans at the apex antenna position."""
    d, t = cfg["domain"], cfg["target"]
    i = apex_index(row)
    src_x = float(row["src_x0_m"]) + i * float(row["trace_step_m"])
    rx_x = float(row["rx_x0_m"]) + i * float(row["trace_step_m"])
    common = dict(
        width=float(d["width_m"]),
        ground=float(d["ground_depth_m"]),
        air=float(d["air_gap_m"]),
        dx=float(d["dx_m"]),
        time_window_ns=float(cfg["antenna"]["time_window_ns"]),
        freq_mhz=float(row["freq_mhz"]),
        src_x=src_x,
        rx_x=rx_x,
        host_eps=float(row["host_eps"]),
        host_sigma=float(t["host_sigma_s_m"]),
    )
    tag = f"{row['host_name']}_f{int(float(row['freq_mhz'])):04d}"
    out = {}
    ground = float(d["ground_depth_m"])
    for name, boxes in {
        "empty": [],
        "pos": [(0.0, depth, common["width"], ground, 1.0, 0.0)],
        "neg": [(0.0, depth, common["width"], ground, 9.0, 0.0)],
    }.items():
        p = work / f"ref_{tag}_{name}.in"
        h5 = p.with_suffix(".h5")
        if not h5.exists():
            p.write_text(layered_in(f"ref_{tag}_{name}", boxes=boxes, **common))
            run_gprmax(p)
        out[name], out["dt"] = read_ascan(h5)
    out["pos_s"] = out["pos"] - out["empty"]
    out["neg_s"] = out["neg"] - out["empty"]
    out["depth"] = depth
    out["src_x"], out["rx_x"] = src_x, rx_x
    return out


def signed_references(row: dict, cfg: dict, work: Path) -> dict:
    """Flat reflectors of known sign at the target's top depth, seen from the apex antennas.

    ``air``: host over air (r > 0, void-like). ``pec``: host over a perfect conductor (r = -1).
    Same host, frequency, antenna pair and two-way time as the target's top reflection. These
    replace the 10 cm void as the polarity reference: at 400 MHz the void is thin compared with
    the wavelength inside it, so its echo is a ~90 degree rotated (derivative-like) wavelet and
    can't define "positive" (Widess 1973; Zeng & Backus 2005; literature sweep, 2026-12-03).
    """
    d, t = cfg["domain"], cfg["target"]
    i = apex_index(row)
    src_x = float(row["src_x0_m"]) + i * float(row["trace_step_m"])
    rx_x = float(row["rx_x0_m"]) + i * float(row["trace_step_m"])
    host_eps = float(row["host_eps"])
    top = float(row["depth_m"]) - float(row["radius_m"])
    ground = float(d["ground_depth_m"])
    common = dict(
        width=float(d["width_m"]),
        ground=ground,
        air=float(d["air_gap_m"]),
        dx=float(d["dx_m"]),
        time_window_ns=float(cfg["antenna"]["time_window_ns"]),
        freq_mhz=float(row["freq_mhz"]),
        src_x=src_x,
        rx_x=rx_x,
        host_eps=host_eps,
        host_sigma=float(t["host_sigma_s_m"]),
    )
    # Everything that changes the trace goes in the cache name (the old refs keyed on host name
    # only, which would mix limestone 6 and 8.4).
    tag = (
        f"e{host_eps:g}_f{int(float(row['freq_mhz'])):04d}_top{int(round(top * 1000)):03d}"
        f"_x{int(round(src_x * 1000)):03d}"
    ).replace(".", "p")
    out = {}
    for name, boxes in {
        "empty": [],
        "air": [(0.0, top, common["width"], ground, 1.0, 0.0)],
        "pec": [(0.0, top, common["width"], ground, None, 0.0)],
    }.items():
        p = work / f"sref_{tag}_{name}.in"
        h5 = p.with_suffix(".h5")
        if not h5.exists():
            p.write_text(layered_in(f"sref_{tag}_{name}", boxes=boxes, **common))
            run_gprmax(p)
        out[name], out["dt"] = read_ascan(h5)
    return {"air": out["air"] - out["empty"], "pec": out["pec"] - out["empty"], "dt": out["dt"]}


PHASE_SAME_DEG = 60.0  # |theta| <= this: same sign as the reference
PHASE_OPPOSITE_DEG = 120.0  # |theta| >= this: opposite sign; in between: undetermined


def phase_rotation(trace: np.ndarray, ref: np.ndarray, dt: float, freq_mhz: float):
    """Best constant phase rotation (deg) that maps *ref*'s first arrival onto *trace*'s.

    Both first arrivals are cut out (``_first_window``). The reference is rotated by theta,
    cos(theta) ref - sin(theta) H(ref), and correlated with the target over lags within a quarter
    period. theta near 0 means same sign, near 180 opposite, near +-90 a derivative-like
    (thin-bed or curved-target) wavelet where the sign is not defined. Returns (theta, corr).
    """
    a0, a1 = _first_window(trace, dt, freq_mhz)
    b0, b1 = _first_window(ref, dt, freq_mhz)
    n = min(a1 - a0, b1 - b0)
    a = trace[a0 : a0 + n]
    ref_an = hilbert(ref)
    q = max(int(round(0.25 / (freq_mhz * 1e6) / dt)), 1)
    thetas = np.deg2rad(np.arange(-179.0, 181.0, 1.0))
    best = (0.0, -np.inf)
    for lag in range(-q, q + 1):
        lo = b0 + lag
        if lo < 0 or lo + n > ref.size:
            continue
        seg = ref_an[lo : lo + n]
        rot = (
            np.cos(thetas)[:, None] * seg.real[None, :]
            - np.sin(thetas)[:, None] * seg.imag[None, :]
        )
        cc = rot @ a / (np.linalg.norm(rot, axis=1) * np.linalg.norm(a) + 1e-30)
        k = int(np.argmax(cc))
        if cc[k] > best[1]:
            best = (float(np.rad2deg(thetas[k])), float(cc[k]))
    return best


# Thin-bed-aware rule (written 2026-12-03 after the band rule above was run on the pilot and the
# A1 sweep, so it gets confirmed on held-out geometry before it counts, see note 15). A thin layer
# returns about r * tau * w'(t), a 90 degree rotated wavelet whose rotation direction follows the
# sign of r; a thick one returns +-w. So r > 0 lives on the arc 0..+90 degrees from the air
# reference and r < 0 on 180..270 (= -180..-90). Boundaries sit at the arc midpoints, -45 and +135,
# with an abstain margin either side.
ARC_BOUNDARIES_DEG = (-45.0, 135.0)
ARC_ABSTAIN_DEG = 20.0


def arc_sign(theta_air_deg: float) -> int:
    """Sign of r from the rotation against the air reference, thin-bed aware; 0 = abstain."""
    th = (theta_air_deg + 180.0) % 360.0 - 180.0
    lo, hi = ARC_BOUNDARIES_DEG
    if min(abs(th - lo), abs(th - hi), abs(th - hi + 360.0)) < ARC_ABSTAIN_DEG:
        return 0
    return 1 if lo < th < hi else -1


def phase_polarity(trace: np.ndarray, refs: dict, dt: float, freq_mhz: float) -> dict:
    """Sign of the target's top reflection from the known-sign references, or 0 (undetermined).

    Reads the rotation against the air reference (r > 0) and against the PEC reference (r < 0)
    separately. Each votes +1 / -1 or abstains (60 to 120 degrees); the result is their common
    vote, and 0 if either abstains or they disagree.
    """
    th_air, c_air = phase_rotation(trace, refs["air"], dt, freq_mhz)
    th_pec, c_pec = phase_rotation(trace, refs["pec"], dt, freq_mhz)

    def vote(theta: float, ref_sign: int) -> int:
        if abs(theta) <= PHASE_SAME_DEG:
            return ref_sign
        if abs(theta) >= PHASE_OPPOSITE_DEG:
            return -ref_sign
        return 0

    v_air, v_pec = vote(th_air, +1), vote(th_pec, -1)
    sign = v_air if (v_air == v_pec and v_air != 0) else 0
    return {
        "arc_sign": arc_sign(th_air),
        "theta_air_deg": th_air,
        "theta_pec_deg": th_pec,
        "corr_air": c_air,
        "corr_pec": c_pec,
        "sign": sign,
    }


FIRST_PEAK_REL = 0.2  # an envelope peak counts as an arrival from this fraction of the max


def _first_window(trace: np.ndarray, dt: float, freq_mhz: float) -> tuple[int, int]:
    """Sample range covering the first strong arrival: half a period before the envelope pick
    to one period after it. This is the target's top reflection, before any bottom echo.

    The pick is the half-amplitude point of the *first* envelope peak above FIRST_PEAK_REL of
    the trace max, not of the global max. A high-eps cylinder focuses energy onto its base like a
    lens, and the base echo (opposite sign) can be over twice the top reflection. Picking against
    the global max then skipped the top and read the base (found on the A1 sweep, note 15).
    """
    period = int(round(1.0 / (freq_mhz * 1e6) / dt))
    env = np.abs(hilbert(trace, N=2 * trace.size))[: trace.size]  # padded: no wrap-around
    thr = FIRST_PEAK_REL * env.max()
    peak = int(np.argmax(env))
    for i in range(1, env.size - 1):
        if env[i] >= thr and env[i] >= env[i - 1] and env[i] > env[i + 1]:
            peak = i
            break
    # Walk back from the peak to its own half-amplitude point. Searching forward from sample 0
    # instead broke on the full A1 set: the record ends while a strong multiple is still arriving,
    # the Hilbert transform wraps that energy round to t = 0, and the wrapped envelope there was
    # above half the top echo, so the window landed on empty trace (note 15, 2026-12-04).
    i0 = peak
    while i0 > 0 and env[i0 - 1] >= 0.5 * env[peak]:
        i0 -= 1
    return max(i0 - period // 2, 0), min(i0 + period, trace.size)


def aligned_corr(trace: np.ndarray, template: np.ndarray, dt: float, freq_mhz: float) -> float:
    """Normalized correlation of two first arrivals after aligning their envelope picks.

    Each first arrival is cut out (see _first_window), and the correlation is taken at the best
    lag within +/- a quarter period. A quarter period is short enough that a flipped pulse can't
    line up with a shifted copy of itself, so the sign of the result is the relative polarity.
    """
    a0, a1 = _first_window(trace, dt, freq_mhz)
    b0, b1 = _first_window(template, dt, freq_mhz)
    a, b = trace[a0:a1], template[b0:b1]
    n = min(a.size, b.size)
    a, b = a[:n], b[:n]
    q = max(int(round(0.25 / (freq_mhz * 1e6) / dt)), 1)
    best = 0.0
    for lag in range(-q, q + 1):
        x = a[max(lag, 0) : n + min(lag, 0)]
        y = b[max(-lag, 0) : n - max(lag, 0)]
        c = float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-30))
        if abs(c) > abs(best):
            best = c
    return best


def top_amplitude(trace: np.ndarray, dt: float, freq_mhz: float) -> float:
    """Peak envelope of the first arrival (the top reflection)."""
    a0, a1 = _first_window(trace, dt, freq_mhz)
    return float(np.abs(hilbert(trace))[a0:a1].max())


_THETA = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 721)


def cylinder_path_m(xs: np.ndarray, xr: np.ndarray, x0: float, zc: float, radius: float):
    """Exact bistatic specular path length (m) from surface antennas to a cylinder and back.

    The reflection point is the point on the circle (center x0, depth zc, radius R) that
    minimises |tx - p| + |p - rx|. That's exact for any offset, unlike the usual
    "nearest point from each antenna" shortcut, which is only exact at the apex. Grid search over
    the upper half circle, refined with a parabola through the best three samples.
    """
    px = x0 + radius * np.sin(_THETA)[None, :]
    pz = zc - radius * np.cos(_THETA)[None, :]
    L = np.hypot(xs[:, None] - px, pz) + np.hypot(xr[:, None] - px, pz)
    i = np.clip(np.argmin(L, axis=1), 1, _THETA.size - 2)
    rows = np.arange(L.shape[0])
    y0, y1, y2 = L[rows, i - 1], L[rows, i], L[rows, i + 1]
    den = y0 - 2 * y1 + y2
    return y1 - np.where(den > 0, (y0 - y2) ** 2 / (8 * den), 0.0)


def track_arrivals(scat: np.ndarray, dt: float, ia: int, freq_mhz: float, min_corr: float = 0.7):
    """Phase-consistent first-arrival times, relative to the apex trace (ns).

    The template is the apex trace's own top reflection (``_first_window``). Every other trace is
    cross-correlated with it inside a short lag window centred on its neighbour's pick, walking
    outward from the apex, so the same phase is tracked in every trace and the base echo is never
    in reach. Sub-sample lag by a parabola through the correlation peak. Traces where the best
    correlation drops below *min_corr* stop the walk on that side.
    This replaces the envelope pick, which drifted along the limbs (Wunderlich et al. 2022 show
    onset-type picks bias velocity; a consistent phase doesn't).
    """
    n_tr = scat.shape[1]
    a0, a1 = _first_window(scat[:, ia], dt, freq_mhz)
    tmpl = scat[a0:a1, ia]
    tmpl = tmpl / (np.linalg.norm(tmpl) + 1e-30)
    m = tmpl.size
    reach = max(int(round(0.6 / (freq_mhz * 1e6) / dt)), 4)  # max lag change between traces
    rel = np.full(n_tr, np.nan)
    corr = np.zeros(n_tr)
    rel[ia], corr[ia] = 0.0, 1.0
    for direction in (1, -1):
        prev = 0.0
        j = ia + direction
        while 0 <= j < n_tr:
            c0 = int(round(prev))
            lags = np.arange(c0 - reach, c0 + reach + 1)
            lags = lags[(a0 + lags >= 0) & (a0 + lags + m <= scat.shape[0])]
            if lags.size < 3:
                break
            segs = np.stack([scat[a0 + k : a0 + k + m, j] for k in lags])
            cc = segs @ tmpl / (np.linalg.norm(segs, axis=1) + 1e-30)
            k = int(np.argmax(cc))
            if cc[k] < min_corr:
                break
            frac = 0.0
            if 0 < k < cc.size - 1:
                den = cc[k - 1] - 2 * cc[k] + cc[k + 1]
                if den < 0:
                    frac = 0.5 * (cc[k - 1] - cc[k + 1]) / den
            prev = float(lags[k] + frac)
            rel[j], corr[j] = prev, float(cc[k])
            j += direction
    apex_env = np.abs(hilbert(scat[:, ia]))
    t_apex = float(a0 + np.argmax(apex_env[a0:a1]))  # samples, for plotting only
    return rel * dt * 1e9, corr, t_apex * dt * 1e9


def fit_hyperbola(scat: np.ndarray, dt: float, row: dict) -> dict:
    """Velocity, depth and x position of a buried cylinder from its diffraction hyperbola.

    Picks: ``track_arrivals`` (same phase in every trace, relative to the apex). Model: exact
    bistatic specular path to a cylinder of the known radius, as a time *difference* from the
    apex trace, t_j - t_apex = (L_j - L_apex) / v. Taking differences removes the wavelet delay
    (time zero), so it isn't a free parameter any more. Free: x0, zc, v. Aperture: traces whose
    scattered envelope is at least 25% of the apex's, as before. Metres and nanoseconds.

    Before 2026-12-03 this used half-max envelope picks, the nearest-point travel time and a free
    time zero, and read velocity 10 to 17% high on the pilot (note 15).
    """
    n_tr = scat.shape[1]
    step = float(row["trace_step_m"])
    xs = float(row["src_x0_m"]) + step * np.arange(n_tr)
    xr = float(row["rx_x0_m"]) + step * np.arange(n_tr)
    radius = float(row["radius_m"])
    freq = float(row.get("freq_mhz", 800.0))
    ia = apex_index(row)
    rel_ns, corr, t_apex_ns = track_arrivals(scat, dt, ia, freq)
    env_max = np.abs(hilbert(scat, axis=0)).max(axis=0)
    keep = np.isfinite(rel_ns) & (env_max >= 0.25 * env_max[ia])

    def model_rel(p, idx):
        x0, zc, v = p
        L = cylinder_path_m(xs, xr, x0, zc, radius)
        return (L[idx] - L[ia]) / v

    v0 = C_M_PER_NS / math.sqrt(float(row["host_eps"]))  # m/ns
    idx = np.flatnonzero(keep)
    x_guess = 0.5 * (xs[ia] + xr[ia])
    res = least_squares(
        lambda p: model_rel(p, idx) - rel_ns[idx],
        x0=[x_guess, 0.15, v0 * 0.8],
        bounds=([x_guess - 0.05, radius + 0.005, 0.2 * v0], [x_guess + 0.05, 0.3, 3.0 * v0]),
        x_scale=[0.01, 0.05, 0.02],
    )
    x0, zc, v = res.x
    all_idx = np.arange(n_tr)
    model_abs = t_apex_ns + model_rel(res.x, all_idx)
    tau = t_apex_ns - (cylinder_path_m(xs[ia : ia + 1], xr[ia : ia + 1], x0, zc, radius)[0] / v)
    return {
        "x0_m": float(x0),
        "zc_m": float(zc),
        "v_m_per_ns": float(v),
        "tau_ns": float(tau),  # implied delay of the picked phase, for information
        "v_true_m_per_ns": v0,
        "zc_true_m": float(row["depth_m"]),
        "x0_true_m": float(row["target_x_m"]),
        "n_picks": int(keep.sum()),
        "rms_resid_ns": float(np.sqrt(np.mean(res.fun**2))),
        "picks_ns": np.where(np.isfinite(rel_ns), t_apex_ns + rel_ns, np.nan).tolist(),
        "keep": keep.tolist(),
        "model_ns": model_abs.tolist(),
    }


def run_bscan(in_path: Path, n_traces: int, threads: int = 8) -> Path:
    """Run a multi-trace gprMax model and merge it into ``<stem>_merged.h5`` (cached)."""
    from gprMax.toolboxes.Utilities.outputfiles_merge import merge_files

    merged = in_path.with_name(f"{in_path.stem}_merged.h5")
    if merged.exists():
        return merged
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    cmd = [sys.executable, "-m", "gprMax", in_path.name, "-n", str(n_traces)]
    cmd.append("--hide-progress-bars")
    with in_path.with_suffix(".log").open("w") as fh:
        subprocess.run(
            cmd, cwd=in_path.parent, env=env, stdout=fh, stderr=subprocess.STDOUT, check=True
        )
    parts = [in_path.with_name(f"{in_path.stem}{i}.h5") for i in range(1, n_traces + 1)]
    merge_files([str(q) for q in parts], str(merged), removefiles=True)
    return merged


def fullspace_control(cfg: dict, work: Path, host_eps: float = 4.0, depth: float = 0.20) -> dict:
    """Check 3b: hyperbola kinematics with no air-ground interface.

    Same scene as a pilot cell (800 MHz void, 10 cm cylinder) but the host fills the whole
    domain, so the antennas sit inside a homogeneous medium. Here the straight-ray cylinder model
    is exact, so the fitted velocity and depth test the simulator and the readout and nothing
    else. Found 2026-12-03 (note 15): with the antennas on the air-ground interface the moveout is
    3.5 to 6% flatter than straight-ray geometry even near the apex, and the fit turns that into
    +15 to 21% velocity. In full space the same readout is within 0.3%.
    """
    from src.data.generate_gprmax_models import Scene, _geometry, build_input_file

    work = work / "fullspace"
    work.mkdir(parents=True, exist_ok=True)
    stem = f"fs_e{host_eps:g}_d{int(depth * 100):03d}".replace(".", "p")
    merged = {}
    geo = None
    for tt, eps in (("void", 1.0), ("null", host_eps)):
        sc = Scene(stem, tt, eps, 0.0, "fullspace", host_eps, depth, 0.05, 800.0, 0.25)
        geo = _geometry(sc, cfg)
        lines = [
            ln
            for ln in build_input_file(sc, geo, cfg).splitlines()
            if not ln.startswith("#geometry_view")
        ]
        full_box = f"#box: 0 0 0 {geo.domain_x:.3f} {geo.domain_y:.3f} {geo.dx:.3f} host"
        lines = [full_box if ln.startswith("#box:") else ln for ln in lines]
        p = work / f"{stem}__{tt}.in"
        if not p.exists():
            p.write_text("\n".join(lines) + "\n")
        merged[tt] = run_bscan(p, geo.n_traces)
    b, dt = read_merged_bscan(merged["void"])
    n, _ = read_merged_bscan(merged["null"])
    row = {
        "trace_step_m": geo.trace_step,
        "src_x0_m": geo.src_x,
        "rx_x0_m": geo.rx_x,
        "radius_m": 0.05,
        "host_eps": host_eps,
        "depth_m": depth,
        "target_x_m": 0.25,
        "freq_mhz": 800.0,
    }
    fit = fit_hyperbola(b - n, dt, row)
    v_err = fit["v_m_per_ns"] / fit["v_true_m_per_ns"] - 1
    zc_err = fit["zc_m"] - depth
    x0_err = fit["x0_m"] - 0.25
    return {
        "host_eps": host_eps,
        "depth_m": depth,
        "v_err_frac": float(v_err),
        "zc_err_m": float(zc_err),
        "x0_err_m": float(x0_err),
        "n_picks": fit["n_picks"],
        "pass": bool(
            abs(v_err) <= V_TOL_FRAC and abs(zc_err) <= ZC_TOL_M and abs(x0_err) <= X0_TOL_M
        ),
    }


def schettino_convergence(work: Path, dxs=(0.002, 0.001, 0.0005)) -> dict:
    """Grid convergence of check 4: sign sequence and peak amplitude per variant at each dx."""
    out = {}
    for dx in dxs:
        r = schettino_scenes(work, dx=dx, full_width=False)
        out[f"{dx:g}"] = {
            n: {
                "sequence": " ".join(sg for sg, _, _ in r[f"{n}_sequence"]),
                "spike_times_ns": [t for _, t, _ in r[f"{n}_sequence"]],
                "peak": float(np.abs(r["traces"][n]).max()),
            }
            for n in SCHETTINO_VARIANTS
        }
    ref = out[f"{dxs[-1]:g}"]
    pairs = [(f"{dx:g}", n) for dx in dxs for n in SCHETTINO_VARIANTS]
    out["max_peak_change_vs_finest"] = max(
        abs(out[k][n]["peak"] / ref[n]["peak"] - 1) for k, n in pairs
    )
    out["sequences_stable"] = all(out[k][n]["sequence"] == ref[n]["sequence"] for k, n in pairs)
    return out


def check_cell(scene_id: str, rows: dict, raw_dir: Path, cfg: dict, work: Path) -> dict:
    """Run checks 1-3 on one scene cell (void, bone, anti_bone, null with the same geometry)."""
    null, dt = read_merged_bscan(raw_dir / f"{scene_id}__null_merged.h5")
    r0 = rows["bone"]
    freq = float(r0["freq_mhz"])
    ref = reference_wavelets(r0, cfg, work)
    # The flat references: host-over-air and host-over-eps9 must come out opposite. That is the
    # plane-interface sign check. I do NOT use them as the polarity template for the cylinders,
    # because in 2D a plane reflection and a curved-target diffraction differ in pulse phase
    # (my first version did that and it read side lobes, see note 15).
    ref_xc = aligned_corr(ref["neg_s"], ref["pos_s"], dt, freq)

    v_host = C_M_PER_NS / math.sqrt(float(r0["host_eps"]))  # m/ns
    ia = apex_index(r0)
    out = {
        "scene_id": scene_id,
        "host": r0["host_name"],
        "freq_mhz": freq,
        "depth_m": float(r0["depth_m"]),
        "flat_ref_neg_vs_pos_corr": ref_xc,
        "ref_neg_is_opposite": bool(ref_xc < 0),
    }
    scattered = {}
    for ttype in ("void", "bone", "anti_bone"):
        b, _ = read_merged_bscan(raw_dir / f"{scene_id}__{ttype}_merged.h5")
        scattered[ttype] = b - null
    # Polarity anchor: void. Air in sand or limestone has r > 0 for certain, so the void top
    # reflection defines "positive". Bone and anti_bone are read relative to it.
    void_apex = scattered["void"][:, ia]
    srefs = signed_references(r0, cfg, work)
    for ttype in ("void", "bone", "anti_bone"):
        scat = scattered[ttype]
        pp = phase_polarity(scat[:, ia], srefs, dt, freq)  # reported, not gated (note 15)
        out[f"{ttype}_phase_sign"] = pp["sign"]
        out[f"{ttype}_arc_sign"] = pp["arc_sign"]
        out[f"{ttype}_theta_air_deg"] = pp["theta_air_deg"]
        xc = aligned_corr(scat[:, ia], void_apex, dt, freq)
        out[f"{ttype}_corr_vs_void"] = xc
        out[f"{ttype}_polarity"] = int(math.copysign(1.0, xc))
        out[f"{ttype}_amp"] = top_amplitude(scat[:, ia], dt, freq)
        out[f"{ttype}_r_theory"] = reflection_coefficient(
            float(r0["host_eps"]), float(rows[ttype]["eps_target"])
        )
        fit = fit_hyperbola(scat, dt, rows[ttype])
        for k in ("x0_m", "zc_m", "v_m_per_ns", "rms_resid_ns", "n_picks"):
            out[f"{ttype}_{k}"] = fit[k]
        out[f"{ttype}_fit"] = fit
    out["v_true_m_per_ns"] = v_host
    out["anti_over_bone_amp"] = out["anti_bone_amp"] / out["bone_amp"]
    out["void_over_bone_amp"] = out["void_amp"] / out["bone_amp"]
    out["void_over_bone_r"] = abs(out["void_r_theory"] / out["bone_r_theory"])

    pol_ok = (
        out["void_polarity"] == 1
        and out["anti_bone_polarity"] == 1
        and out["bone_polarity"] == -1
        and out["ref_neg_is_opposite"]
    )
    amp_ok = AMP_RATIO_RANGE[0] <= out["anti_over_bone_amp"] <= AMP_RATIO_RANGE[1]
    hyp_ok = all(
        abs(out[f"{t}_v_m_per_ns"] / out["v_true_m_per_ns"] - 1) <= V_TOL_FRAC
        and abs(out[f"{t}_zc_m"] - out["depth_m"]) <= ZC_TOL_M
        and abs(out[f"{t}_x0_m"] - float(r0["target_x_m"])) <= X0_TOL_M
        for t in ("void", "bone", "anti_bone")
    )
    out.update({"polarity_pass": pol_ok, "amp_match_pass": amp_ok, "hyperbola_pass": hyp_ok})
    out["_scattered"], out["_null"], out["_dt"], out["_ref"], out["_apex"] = (
        scattered,
        null,
        dt,
        ref,
        ia,
    )
    return out


SWEEP_GATE_ABS_R = 0.10  # A1: points with |r| below this are reported, not gated


def sweep_verdict(points: dict[str, dict]) -> dict:
    """Pass/fail for one A1 sweep cell from per-target readouts.

    *points* maps target_type to {"r": signed r, "corr": aligned corr vs void, "amp": top
    amplitude}. ``void`` and ``null`` are ignored here (void is the template, null has no
    reflection). Mirror pairs are found by name: ``rpXXX`` with ``rmXXX``.
    """
    sign_rows, pair_rows = [], []
    for tt, p in sorted(points.items(), key=lambda kv: -kv[1]["r"]):
        if tt in ("void", "null"):
            continue
        gated = abs(p["r"]) >= SWEEP_GATE_ABS_R - 1e-9
        ok = int(math.copysign(1.0, p["corr"])) == int(math.copysign(1.0, p["r"]))
        sign_rows.append(
            {"target_type": tt, "r": p["r"], "corr": p["corr"], "gated": gated, "sign_ok": ok}
        )
    for tt, p in points.items():
        if not tt.startswith("rp"):
            continue
        mirror = "rm" + tt[2:]
        if mirror not in points:
            continue
        ratio = p["amp"] / points[mirror]["amp"]
        gated = abs(p["r"]) >= SWEEP_GATE_ABS_R - 1e-9
        ok = AMP_RATIO_RANGE[0] <= ratio <= AMP_RATIO_RANGE[1]
        pair_rows.append(
            {
                "pair": f"{tt}/{mirror}",
                "abs_r": abs(p["r"]),
                "amp_ratio": ratio,
                "gated": gated,
                "amp_ok": ok,
            }
        )
    pair_rows.sort(key=lambda d: d["abs_r"])
    return {
        "signs": sign_rows,
        "pairs": pair_rows,
        "sign_pass": all(d["sign_ok"] for d in sign_rows if d["gated"]),
        "pair_pass": all(d["amp_ok"] for d in pair_rows if d["gated"]),
        "n_gated_signs": sum(d["gated"] for d in sign_rows),
        "n_gated_pairs": sum(d["gated"] for d in pair_rows),
    }


def check_sweep_cell(
    scene_id: str, rows: dict, raw_dir: Path, cfg: dict | None = None, work: Path | None = None
) -> dict:
    """Sweep versions of checks 1-2 on one A1 cell (void, null and the r targets).

    With *cfg* and *work* it also reports the phase-rotation sign against known-sign flat
    references (``phase_polarity``) for every point. That is a diagnostic, not part of the gate.
    """
    null, dt = read_merged_bscan(raw_dir / f"{scene_id}__null_merged.h5")
    r0 = rows["void"]
    freq = float(r0["freq_mhz"])
    ia = apex_index(r0)
    traces = {}
    for tt in rows:
        if tt == "null":
            continue
        b, _ = read_merged_bscan(raw_dir / f"{scene_id}__{tt}_merged.h5")
        traces[tt] = (b - null)[:, ia]
    void_apex = traces["void"]
    points = {
        tt: {
            "r": float(rows[tt]["r_target"]),
            "eps": float(rows[tt]["eps_target"]),
            "corr": aligned_corr(tr, void_apex, dt, freq),
            "amp": top_amplitude(tr, dt, freq),
        }
        for tt, tr in traces.items()
    }
    if cfg is not None and work is not None:
        srefs = signed_references(r0, cfg, work)
        for tt, tr in traces.items():
            pp = phase_polarity(tr, srefs, dt, freq)
            points[tt]["phase_sign"] = pp["sign"]
            points[tt]["arc_sign"] = pp["arc_sign"]
            points[tt]["theta_air_deg"] = pp["theta_air_deg"]
    v = sweep_verdict(points)
    return {
        "scene_id": scene_id,
        "host": r0["host_name"],
        "host_eps": float(r0["host_eps"]),
        "freq_mhz": freq,
        "depth_m": float(r0["depth_m"]),
        "points": points,
        **v,
        "_traces": traces,
        "_dt": dt,
    }


def plot_sweep_cell(cell: dict, out_png: Path) -> None:
    """Correlation with void and top amplitude against signed r for one sweep cell."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts = {k: p for k, p in cell["points"].items() if k != "void"}
    r = np.array([p["r"] for p in pts.values()])
    c = np.array([p["corr"] for p in pts.values()])
    a = np.array([p["amp"] for p in pts.values()])
    o = np.argsort(r)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    ax1.axvspan(-SWEEP_GATE_ABS_R, SWEEP_GATE_ABS_R, color="0.92", label="not gated")
    ax1.plot(r[o], c[o], "o-", color="tab:blue")
    ax1.axhline(0, color="k", lw=0.5)
    ax1.axvline(0, color="k", lw=0.5)
    ax1.set_xlabel("signed r (host -> target)")
    ax1.set_ylabel("aligned corr vs void")
    ax1.legend(fontsize=8)
    ax2.plot(r[o], a[o], "o-", color="tab:red", label="top amplitude")
    ax2.plot(-r[o], a[o], "x", color="tab:red", alpha=0.4, label="mirrored")
    ax2.set_xlabel("signed r")
    ax2.set_ylabel("top amplitude (scattered)")
    ax2.legend(fontsize=8)
    verdict = f"signs {'PASS' if cell['sign_pass'] else 'FAIL'}, pairs " + (
        "PASS" if cell["pair_pass"] else "FAIL"
    )
    fig.suptitle(f"{cell['scene_id']} (host eps {cell['host_eps']:g}): {verdict}")
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


# Schettino check variants (A1): name -> (slab eps, on a Mn-oxide layer?, hand-written spike signs).
# The eps is in the name so a cached .h5 from an older eps can never be picked up by mistake.
# The hand-written triplets are kept as a report only. Since 2026-12-03 the check gates on the
# waveform match with an exact 1D stack prediction (note 15): the triplet string was wrong for the
# Mn variants (host -> bone -> Mn is two eps increases, so the physics reads - - + then a
# reverberation) and the spike readout itself makes side lobes above its 25% threshold.
SCHETTINO_VARIANTS: dict[str, tuple[float, bool, str]] = {
    "porous_e2p5": (2.5, False, "+ - +"),
    "porous_e2p5_mn": (2.5, True, "+ - +"),
    "bone_e9": (9.0, False, "- + -"),
    "bone_e9_mn": (9.0, True, "- + -"),
    "bone_e15": (15.0, False, "- + -"),
    "bone_e15_mn": (15.0, True, "- + -"),
}
SCHETTINO_LABELS = {
    "porous_e2p5": "porous bone eps 2.5",
    "porous_e2p5_mn": "porous bone eps 2.5 + 1 cm Mn oxide (eps 65)",
    "bone_e9": "fluorapatite bone eps 9",
    "bone_e9_mn": "fluorapatite bone eps 9 + 1 cm Mn oxide",
    "bone_e15": "iron-mineralized bone eps 15",
    "bone_e15_mn": "iron-mineralized bone eps 15 + 1 cm Mn oxide",
}


SCHETTINO_GEOMETRY = dict(width=0.60, ground=0.60, top=0.30, thick=0.04, mn=0.01, x0=0.10, x1=0.50)


def schettino_variant_boxes(full_width: bool = True) -> dict[str, list]:
    """Boxes of every check 4 model, keyed by the name used in the .in file stem.

    ``empty`` and ``ref_pos`` (full-width host over air) are the baseline and the reference.
    Each variant is a 40 cm slab (x 0.10 to 0.50). With *full_width*, each variant also gets a
    ``<name>_fullwidth`` twin whose slab spans the whole domain, PML included: that is the scene
    the 1D stack prediction actually describes. Note 17: the 40 cm slab is about one first
    Fresnel zone wide at 30 cm and 400 MHz, so it returns 1.18 to 1.32 times more peak than the
    infinite layer. The twin separates that geometric gain from the simulator's amplitude.
    """
    g = SCHETTINO_GEOMETRY
    top, thick, mn = g["top"], g["thick"], g["mn"]
    out = {"empty": [], "ref_pos": [(0.0, top, g["width"], g["ground"], 1.0, 0.0)]}
    spans = {"": (g["x0"], g["x1"])}
    if full_width:
        spans["_fullwidth"] = (0.0, g["width"])
    for suffix, (x0, x1) in spans.items():
        for name, (eps, on_mn, _) in SCHETTINO_VARIANTS.items():
            boxes = [(x0, top, x1, top + thick, eps, 0.0)]
            if on_mn:
                boxes.append((x0, top + thick, x1, top + thick + mn, 65.0, 0.01))
            out[name + suffix] = boxes
    return out


def schettino_scenes(
    work: Path,
    freq_mhz: float = 400.0,
    dx: float = 0.002,
    backend: str = "cpu",
    full_width: bool = True,
) -> dict:
    """Check 4: the Ica-style stratigraphy, as a set of single A-scans over a buried slab.

    Host is diatomaceous sediment (eps 4.5, Schettino's value). Bone is a 4 cm slab at 30 cm depth,
    alone or on a 1 cm Mn-oxide layer (eps 65). Variants and expected signs: ``SCHETTINO_VARIANTS``.

    *dx* is the grid step. 2 mm is under the lambda/10 rule inside the eps 65 layer at the upper
    end of a 400 MHz Ricker's band, so the convergence runs use 1 and 0.5 mm (note 15).

    *full_width* adds the full-width twins (``schettino_variant_boxes``) and reports, per variant,
    ``_amp_ratio_1d_fullwidth``, ``_corr_1d_fullwidth`` and ``_width_gain`` (finite slab peak over
    full-width peak). None of these is gated (note 17). *backend* picks the gprMax solver.
    """
    g = SCHETTINO_GEOMETRY
    width, ground, air = g["width"], g["ground"], 0.04
    host_eps, host_sig = 4.5, 0.005
    thick, mn = g["thick"], g["mn"]
    common = dict(
        width=width,
        ground=ground,
        air=air,
        dx=dx,
        time_window_ns=20.0,
        freq_mhz=freq_mhz,
        src_x=0.28,
        rx_x=0.32,
        host_eps=host_eps,
        host_sigma=host_sig,
    )
    variants = schettino_variant_boxes(full_width)
    tag = "" if abs(dx - 0.002) < 1e-9 else f"_dx{dx * 1e4:03.0f}"  # 2 mm keeps the old names
    traces = {}
    for name, boxes in variants.items():
        p = work / f"schettino_{name}{tag}.in"
        h5 = p.with_suffix(".h5")
        if not h5.exists():
            p.write_text(layered_in(f"schettino_{name}{tag}", boxes=boxes, **common))
            run_gprmax(p, backend=backend)
        traces[name], dt = read_ascan(h5)
    scat_all = {k: v - traces["empty"] for k, v in traces.items() if k != "empty"}
    scat = {k: v for k, v in scat_all.items() if not k.endswith("_fullwidth")}

    # Reference wavelet: the flat host-over-air reflection, cut around its main pulse and scaled
    # so one unit of spike = a reflection with r_ref.
    r_ref = reflection_coefficient(host_eps, 1.0)
    ref = scat["ref_pos"]
    pk = int(np.argmax(np.abs(ref)))
    half = int(round(1.5 / (freq_mhz * 1e6) / dt))
    wav = np.zeros_like(ref)
    wav[: 2 * half] = ref[pk - half : pk + half]
    lag = half  # the spike for a wavelet starting at index s sits at s + half

    out = {"dt": dt, "dx": dx, "r_ref": r_ref, "freq_mhz": freq_mhz, "traces": scat, "spikes": {}}
    out["predicted"] = {}
    t_ns = np.arange(ref.size) * dt * 1e9
    win = (t_ns > SCHETTINO_WINDOW_NS[0]) & (t_ns < SCHETTINO_WINDOW_NS[1])
    for name, (eps, on_mn, expected) in SCHETTINO_VARIANTS.items():
        spikes = wiener_deconvolve(scat[name], wav) * r_ref
        spikes = np.roll(spikes, lag)
        out["spikes"][name] = spikes
        seq = spike_sequence(spikes, dt)
        out[f"{name}_sequence"] = seq
        # Reported only: the hand-written triplet (note 15, 2026-12-03 decision).
        out[f"{name}_hand_match"] = " ".join(sg for sg, _, _ in seq) == expected
        # Gate: the FDTD trace against an exact 1D layered prediction, multiples included,
        # built from this run's own flat host-over-air reflection as the wavelet.
        stack = [(eps, thick)] + ([(65.0, mn)] if on_mn else [])
        pred = stack_prediction(ref, dt, host_eps, stack, r_ref)
        out["predicted"][name] = pred
        a, b = scat[name][win], pred[win]
        out[f"{name}_corr_1d"] = float(a @ b / np.sqrt((a @ a) * (b @ b)))
        out[f"{name}_amp_ratio_1d"] = float(np.abs(a).max() / np.abs(b).max())
        out[f"{name}_pass"] = out[f"{name}_corr_1d"] >= SCHETTINO_MIN_CORR_1D
        if full_width:
            # Reported only (note 17): the same comparison on the scene the 1D model describes.
            fw = scat_all[f"{name}_fullwidth"][win]
            out[f"{name}_corr_1d_fullwidth"] = float(fw @ b / np.sqrt((fw @ fw) * (b @ b)))
            out[f"{name}_amp_ratio_1d_fullwidth"] = float(np.abs(fw).max() / np.abs(b).max())
            out[f"{name}_width_gain"] = float(np.abs(a).max() / np.abs(fw).max())
    out["schettino_pass"] = all(out[f"{n}_pass"] for n in SCHETTINO_VARIANTS)
    return out


def stack_reflectivity(omega: np.ndarray, host_eps: float, stack: list) -> np.ndarray:
    """Exact normal-incidence reflection response R(omega) of a layer stack in a host.

    *stack* is ``[(eps, thickness_m), ...]`` top to bottom, with host on both sides. Lossless,
    all multiples included (the usual recursion, e^{-i omega t} delay convention, r taken as
    (n_above - n_below) / (n_above + n_below) like ``reflection_coefficient``).
    """
    ns = [math.sqrt(host_eps)] + [math.sqrt(e) for e, _ in stack] + [math.sqrt(host_eps)]
    big_r = np.full(omega.shape, (ns[-2] - ns[-1]) / (ns[-2] + ns[-1]), dtype=complex)
    for j in range(len(stack) - 1, -1, -1):
        rj = (ns[j] - ns[j + 1]) / (ns[j] + ns[j + 1])
        ph = np.exp(-2j * omega * ns[j + 1] * stack[j][1] / (C_M_PER_NS * 1e9))
        big_r = (rj + big_r * ph) / (1 + rj * big_r * ph)
    return big_r


def stack_prediction(ref: np.ndarray, dt: float, host_eps: float, stack: list, r_ref: float):
    """Predicted trace for *stack* whose top sits where the flat reference interface sits.

    *ref* is the scattered trace of a flat interface with known coefficient *r_ref* at the same
    depth, so ref / r_ref is the unit-reflection response of this geometry and source. That holds
    for a laterally infinite stack only. A finite slab differs by a geometric (Fresnel zone)
    factor, and in this near-field 2D geometry the unit response itself drifts by a few percent
    with the contrast of the reference (note 17).
    """
    n = ref.size
    nfft = 4 * n
    omega = 2 * np.pi * np.fft.rfftfreq(nfft, dt)
    spec = stack_reflectivity(omega, host_eps, stack) / r_ref * np.fft.rfft(ref, nfft)
    return np.fft.irfft(spec, nfft)[:n]


def spike_sequence(spikes: np.ndarray, dt: float, rel: float = 0.25, min_sep_ns: float = 0.6):
    """Signs and times of the strong spikes, in time order (strong = >= rel of the max)."""
    a = np.abs(spikes)
    thr = rel * a.max()
    min_sep = int(round(min_sep_ns * 1e-9 / dt))
    peaks = []
    for i in np.argsort(a)[::-1]:
        if a[i] < thr:
            break
        if all(abs(i - j) >= min_sep for j in peaks):
            peaks.append(int(i))
    peaks.sort()
    return [
        ("+" if spikes[i] > 0 else "-", round(i * dt * 1e9, 2), round(float(spikes[i]), 3))
        for i in peaks
    ]


# ---------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------


def plot_cell(cell: dict, out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dt_ns = cell["_dt"] * 1e9
    scat, null, ia = cell["_scattered"], cell["_null"], cell["_apex"]
    n_s, n_tr = null.shape
    ext = [0, n_tr - 1, n_s * dt_ns, 0]
    fig, axes = plt.subplots(2, 4, figsize=(17, 8.5))

    raw = {"null": null}
    raw.update({k: v + null for k, v in scat.items()})
    for ax, k in zip(axes[0], ("void", "bone", "anti_bone", "null")):
        img = time_gain(raw[k])
        lim = np.percentile(np.abs(img), 99)
        ax.imshow(img, aspect="auto", cmap="gray", extent=ext, vmin=-lim, vmax=lim)
        ax.set_title(f"{k} (raw, time gain)")
        ax.set_xlabel("trace")
    axes[0, 0].set_ylabel("time (ns)")

    lim = max(np.abs(s).max() for s in scat.values())
    for ax, k in zip(axes[1, :3], ("void", "bone", "anti_bone")):
        ax.imshow(scat[k], aspect="auto", cmap="seismic", extent=ext, vmin=-lim, vmax=lim)
        fit = cell[f"{k}_fit"]
        tr = np.arange(n_tr)
        keep = np.array(fit["keep"])
        ax.plot(tr[keep], np.array(fit["picks_ns"])[keep], ".", ms=3, color="k", label="picks")
        ax.plot(tr, fit["model_ns"], "-", lw=1, color="lime", label="cylinder fit")
        ax.set_title(
            f"{k} minus null\nv={fit['v_m_per_ns']:.4f} m/ns (true {cell['v_true_m_per_ns']:.4f}),"
            f" zc={fit['zc_m'] * 100:.1f} cm",
            fontsize=9,
        )
        ax.set_xlabel("trace")
        ax.set_ylim(n_s * dt_ns, 0)
    axes[1, 0].set_ylabel("time (ns)")
    axes[1, 0].legend(fontsize=7, loc="lower left")

    ax = axes[1, 3]
    t = np.arange(n_s) * dt_ns
    ref = cell["_ref"]
    norm = np.abs(ref["pos_s"]).max()
    ax.plot(t, ref["pos_s"] / norm, color="0.6", lw=1, label="flat ref, r>0")
    ax.plot(t, ref["neg_s"] / norm, color="0.6", lw=1, ls="--", label="flat ref, r<0")
    norm_t = max(np.abs(s[:, ia]).max() for s in scat.values())
    for k, c in (("void", "tab:blue"), ("bone", "tab:red"), ("anti_bone", "tab:green")):
        ax.plot(t, scat[k][:, ia] / norm_t, color=c, lw=1.3, label=f"{k} apex")
    ax.set_xlabel("time (ns)")
    ax.set_title("apex trace vs flat-interface references", fontsize=9)
    ax.legend(fontsize=7)
    fig.suptitle(
        f"{cell['scene_id']}: polarity {'PASS' if cell['polarity_pass'] else 'FAIL'}, "
        f"anti/bone amp {cell['anti_over_bone_amp']:.2f}, "
        f"hyperbola {'PASS' if cell['hyperbola_pass'] else 'FAIL'}"
    )
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


def plot_schettino(p: dict, out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dt_ns = p["dt"] * 1e9
    names = tuple(SCHETTINO_VARIANTS)
    labels = SCHETTINO_LABELS
    fig, axes = plt.subplots(len(names), 1, figsize=(9, 2.6 * len(names)), sharex=True)
    for ax, n in zip(axes, names):
        tr = p["traces"][n]
        t = np.arange(tr.size) * dt_ns
        sp = p["spikes"][n]
        ax.plot(t, tr / np.abs(tr).max(), color="0.3", lw=1, label="FDTD trace (minus empty)")
        if n in p.get("predicted", {}):
            pr = p["predicted"][n]
            ax.plot(t, pr / np.abs(tr).max(), color="tab:blue", lw=1, ls="--", label="exact 1D")
        ax.vlines(t, 0, sp / np.abs(sp).max(), color="tab:red", lw=1, label="deconvolved spikes")
        seq = " ".join(s for s, _, _ in p[f"{n}_sequence"])
        c1d = p.get(f"{n}_corr_1d")
        extra = "" if c1d is None else f",  r vs exact 1D {c1d:.3f}"
        ax.set_title(f"{labels[n]}:  strong spikes {seq}{extra}", fontsize=10)
        ax.set_xlim(4, 14)
        ax.axhline(0, color="k", lw=0.5)
    axes[0].legend(fontsize=8, loc="upper right")
    axes[-1].set_xlabel("time (ns)")
    fig.suptitle("Schettino-style check, 400 MHz, 4 cm slab at 30 cm in eps 4.5 sediment")
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------


def schettino_summary(per: dict) -> dict:
    """The JSON-safe part of a ``schettino_scenes`` result that goes into the summary."""
    out = {
        k: v
        for k, v in per.items()
        if k.endswith(SCHETTINO_SUMMARY_SUFFIXES) and k != "schettino_pass"
    }
    out["schettino_pass"] = per["schettino_pass"]
    return out


def update_schettino_summary(summary: dict, block: dict) -> dict:
    """Swap a new check 4 block into an existing summary and recompute the D1-D3 gate."""
    summary = dict(summary, schettino=block, schettino_pass=block["schettino_pass"])
    gate = dict(summary["gate"], schettino_vs_1d=block["schettino_pass"])
    if gate.get("sweep_signs") is not None:
        gate["pass"] = bool(
            gate["sweep_signs"]
            and gate["sweep_pairs"]
            and gate["kinematics_fullspace_3b"]
            and gate["schettino_vs_1d"]
        )
    summary["gate"] = gate
    return summary


def main() -> None:
    import yaml

    base = PROCESSED_DATA_DIR / "synthetic" / "controlled"
    ap = argparse.ArgumentParser(description="Fidelity check for controlled gprMax B-scans.")
    ap.add_argument("--raw-dir", type=Path, default=base)
    ap.add_argument("--config", type=Path, default=Path("configs/synthetic_controlled.yaml"))
    ap.add_argument("--work-dir", type=Path, default=PROCESSED_DATA_DIR / "synthetic" / "fidelity")
    ap.add_argument(
        "--tag",
        default="",
        help="suffix for the summary JSON, so a run on another set (e.g. a1) keeps the pilot's",
    )
    ap.add_argument(
        "--convergence",
        action="store_true",
        help="also run check 4 at 1 and 0.5 mm (slow: ~6 min) and write the convergence table",
    )
    ap.add_argument(
        "--backend",
        choices=sorted(BACKEND_FLAGS),
        default="cpu",
        help="gprMax solver for the single-trace models that are not cached yet",
    )
    ap.add_argument(
        "--schettino-only",
        action="store_true",
        help="rerun check 4 only and update its block in the existing summary JSON",
    )
    a = ap.parse_args()
    cfg = yaml.safe_load(a.config.open())
    a.work_dir.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = TABLE_DIR / f"gprmax_fidelity_summary{'_' + a.tag if a.tag else ''}.json"

    if a.schettino_only:
        per = schettino_scenes(a.work_dir, backend=a.backend)
        plot_schettino(per, FIG_DIR / "gprmax_fidelity_schettino_triplet.png")
        summary = update_schettino_summary(
            json.loads(summary_path.read_text()), schettino_summary(per)
        )
        summary_path.write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary["schettino"], indent=2))
        print(f"GATE pass: {summary['gate']['pass']}")
        return

    rows = list(csv.DictReader((a.raw_dir / "manifest.csv").open()))
    cells: dict[str, dict] = {}
    for r in rows:
        cells.setdefault(r["scene_id"], {})[r["target_type"]] = r

    results, sweep_results = [], []
    for scene_id, cell_rows in cells.items():
        if not all((a.raw_dir / f"{scene_id}__{t}_merged.h5").exists() for t in cell_rows):
            print(f"[skip] {scene_id}: not all B-scans of the cell are merged yet")
            continue
        if not {"void", "bone", "anti_bone", "null"} <= set(cell_rows):
            sw = check_sweep_cell(scene_id, cell_rows, a.raw_dir, cfg, a.work_dir)
            plot_sweep_cell(sw, FIG_DIR / f"gprmax_fidelity_sweep_{scene_id}.png")
            sweep_results.append(sw)
            print(
                f"{scene_id} (sweep): signs {sw['sign_pass']} ({sw['n_gated_signs']} gated), "
                f"mirror amps {sw['pair_pass']} ("
                + ", ".join(f"{d['pair']} {d['amp_ratio']:.2f}" for d in sw["pairs"])
                + ")"
            )
            continue
        if not all((a.raw_dir / f"{scene_id}__{t}_merged.h5").exists() for t in cell_rows):
            print(f"[skip] {scene_id}: not all four B-scans are merged yet")
            continue
        res = check_cell(scene_id, cell_rows, a.raw_dir, cfg, a.work_dir)
        plot_cell(res, FIG_DIR / f"gprmax_fidelity_{scene_id}.png")
        results.append(res)
        print(
            f"{scene_id}: polarity v/b/a = {res['void_polarity']:+d}/{res['bone_polarity']:+d}/"
            f"{res['anti_bone_polarity']:+d}, anti/bone amp {res['anti_over_bone_amp']:.2f}, "
            f"v fit bone {res['bone_v_m_per_ns']:.4f} vs {res['v_true_m_per_ns']:.4f}, "
            f"zc bone {res['bone_zc_m']:.3f} vs {res['depth_m']:.3f}"
        )

    flat = [
        {k: v for k, v in r.items() if not k.startswith("_") and not k.endswith("_fit")}
        for r in results
    ]
    if sweep_results:
        sweep_rows = [
            {
                "scene_id": sw["scene_id"],
                "host": sw["host"],
                "host_eps": sw["host_eps"],
                "freq_mhz": sw["freq_mhz"],
                "depth_m": sw["depth_m"],
                "target_type": tt,
                "r": round(p["r"], 4),
                "eps": p["eps"],
                "corr_vs_void": round(p["corr"], 4),
                "top_amp": p["amp"],
                "phase_sign": p.get("phase_sign"),
                "arc_sign": p.get("arc_sign"),
                "theta_air_deg": None
                if p.get("theta_air_deg") is None
                else round(p["theta_air_deg"], 1),
            }
            for sw in sweep_results
            for tt, p in sorted(sw["points"].items(), key=lambda kv: -kv[1]["r"])
        ]
        with (TABLE_DIR / "gprmax_fidelity_sweep.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(sweep_rows[0].keys()))
            w.writeheader()
            w.writerows(sweep_rows)
    if flat:
        with (TABLE_DIR / "gprmax_fidelity.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(flat[0].keys()))
            w.writeheader()
            w.writerows(flat)

    fsc = fullspace_control(cfg, a.work_dir)
    print(
        f"fullspace control: v err {100 * fsc['v_err_frac']:+.2f}%, zc err "
        f"{100 * fsc['zc_err_m']:+.2f} cm, pass {fsc['pass']}"
    )
    if a.convergence:
        conv = schettino_convergence(a.work_dir)
        (TABLE_DIR / "gprmax_fidelity_convergence.json").write_text(json.dumps(conv, indent=2))
        print(
            f"convergence: sequences stable {conv['sequences_stable']}, max peak change "
            f"{100 * conv['max_peak_change_vs_finest']:.2f}%"
        )

    per = schettino_scenes(a.work_dir, backend=a.backend)
    plot_schettino(per, FIG_DIR / "gprmax_fidelity_schettino_triplet.png")
    schettino_block = schettino_summary(per)
    for k, v in schettino_block.items():
        print(f"schettino {k}: {v}")

    gated = [s for s in sweep_results if float(s["freq_mhz"]) in GATE_FREQS_MHZ]
    tuning = [s for s in sweep_results if float(s["freq_mhz"]) not in GATE_FREQS_MHZ]
    gate = {
        "gate_freqs_mhz": list(GATE_FREQS_MHZ),
        "sweep_signs": all(s["sign_pass"] for s in gated) if gated else None,
        "sweep_pairs": all(s["pair_pass"] for s in gated) if gated else None,
        "kinematics_fullspace_3b": fsc["pass"],
        "schettino_vs_1d": per["schettino_pass"],
        "tuning_regime_report": {
            s["scene_id"]: {"sign_pass": s["sign_pass"], "pair_pass": s["pair_pass"]}
            for s in tuning
        },
    }
    gate["pass"] = (
        None
        if gate["sweep_signs"] is None
        else bool(
            gate["sweep_signs"]
            and gate["sweep_pairs"]
            and gate["kinematics_fullspace_3b"]
            and gate["schettino_vs_1d"]
        )
    )
    brief = {k: v for k, v in gate.items() if k != "tuning_regime_report"}
    print(f"GATE (D1-D4): {json.dumps(brief)}")

    summary = {
        "gate": gate,
        "n_cells": len(flat),
        "fullspace_kinematics": fsc,
        "n_sweep_cells": len(sweep_results),
        "sweep_sign_pass_all": all(s["sign_pass"] for s in sweep_results)
        if sweep_results
        else None,
        "sweep_pair_pass_all": all(s["pair_pass"] for s in sweep_results)
        if sweep_results
        else None,
        "sweep_cells": {
            s["scene_id"]: {
                "sign_pass": s["sign_pass"],
                "pair_pass": s["pair_pass"],
                "pairs": s["pairs"],
            }
            for s in sweep_results
        },
        "schettino_pass": per["schettino_pass"],
        "polarity_pass_all": all(r["polarity_pass"] for r in flat) if flat else None,
        "amp_match_pass_all": all(r["amp_match_pass"] for r in flat) if flat else None,
        "hyperbola_pass_all": all(r["hyperbola_pass"] for r in flat) if flat else None,
        "thresholds": {
            "amp_ratio": AMP_RATIO_RANGE,
            "v_tol_frac": V_TOL_FRAC,
            "zc_tol_m": ZC_TOL_M,
            "x0_tol_m": X0_TOL_M,
        },
        "schettino": schettino_block,
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "schettino"}, indent=2))


if __name__ == "__main__":
    main()
