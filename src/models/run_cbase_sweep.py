"""Cbase on the A1 sweep: the non-ML physics baseline, scored exactly like the detectors.

experiment_03 section 2 asks "why ML over interpretation?". To answer it on equal terms the
baseline has to output boxes and scores, so it goes through the same AP and cell bootstrap
(``analyze_transfer.ap_curve``) as YOLO. Per B-scan, with no access to labels or the null scene:

1. Mean-trace background removal (the standard field step: removes the direct wave and flat
   layering, keeps diffractions).
2. Matched filter: each trace correlated with a Ricker at the survey frequency, envelope by
   Hilbert transform.
3. Diffraction stack: the envelope summed along every hyperbola t(x) = sqrt(t0^2 + (2 dx / v)^2)
   at the host velocity (an interpreter knows it from a calibration), plus the source delay.
   The stack focuses a diffractor at its apex. A plain envelope peak doesn't: on these B-scans the
   strongest envelope sits out on the limbs (about 0.12 m from the apex for a 13 cm deep target),
   and reading polarity there gave garbage (note 15, 2026-12-04).
4. Box, from the data: across traces, where the envelope along the focused hyperbola stays
   >= 30% of its apex value; in time, from one period before the apex arrival to 1.5 periods
   after the hyperbola time at the box edge.
5. Score: the absolute stack peak (same source amplitude in every run, so it compares across
   images; a peak-over-median ratio scored empty null images highest).
6. Polarity at the apex trace: the frozen known-sign reference readout (``phase_polarity`` with
   ``signed_references``, its ``arc_sign``). That's the best physics readout I have.

Two variants, written as two "conditions":
    cbase_blind  ignores polarity: finds anything with contrast, either sign.
    cbase_void   reports only r > 0 readings (an interpreter looking for voids); r < 0 and
                 abstain readings give no detection.

    python -m src.models.run_cbase_sweep --raw-dir data/processed/synthetic/a1_full \
        --images data/processed/synthetic/a1_full_images
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml
from scipy.signal import hilbert

from src.config import PROCESSED_DATA_DIR, RESULTS_DIR
from src.data.forward_model_1d import C_M_PER_NS, ricker_wavelet
from src.data.process_gprmax_output import apex_point, merged_bscan_path, read_merged_bscan

REL_EXTENT = 0.30
DECIMATE = 8  # time decimation for the stack (still > 25 samples per period at 800 MHz)


def matched_envelope(bscan: np.ndarray, dt_s: float, freq_mhz: float) -> np.ndarray:
    """Background-removed, Ricker-matched, Hilbert envelope, same shape as the B-scan."""
    x = bscan - bscan.mean(axis=1, keepdims=True)
    tpl = ricker_wavelet(freq_mhz, dt_s * 1e9, 4e3 / freq_mhz)  # 4 periods long
    tpl = tpl / np.linalg.norm(tpl)
    mf = np.apply_along_axis(lambda tr: np.convolve(tr, tpl[::-1], mode="same"), 0, x)
    return np.abs(hilbert(mf, axis=0))


def hyperbola_rows(t0_rows: np.ndarray, dx_m: np.ndarray, v_m_per_row: float, delay_rows: float):
    """Row index of a diffraction at offset dx for apex two-way rows t0 (geometry after delay)."""
    tg = np.maximum(t0_rows - delay_rows, 0.0)
    return np.sqrt(tg[:, None] ** 2 + (2.0 * dx_m[None, :] / v_m_per_row) ** 2) + delay_rows


def diffraction_stack(
    env: np.ndarray, dt_s: float, v_m_per_ns: float, step_m: float, delay_s: float
):
    """Sum of env along every apex hyperbola. Returns the stack (rows of env/DECIMATE, traces)."""
    e = env[::DECIMATE]
    n_t, n_x = e.shape
    dtr = dt_s * DECIMATE * 1e9  # ns per decimated row
    v_row = v_m_per_ns * dtr  # metres per row of two-way time
    delay = delay_s * 1e9 / dtr
    t0 = np.arange(n_t, dtype=float)
    stack = np.zeros((n_t, n_x))
    xs = np.arange(n_x)
    for x0 in range(n_x):
        rows = hyperbola_rows(t0, (xs - x0) * step_m, v_row, delay)
        ri = np.rint(rows).astype(int)
        ok = ri < n_t
        stack[:, x0] = np.where(ok, e[np.minimum(ri, n_t - 1), xs[None, :]], 0.0).sum(axis=1)
    return stack


def detect(env, dt_s, freq_mhz, v_m_per_ns, step_m, t_min_s):
    """Apex (row, col) in env rows, box (r0, r1, c0, c1) end-exclusive, and score."""
    delay_s = np.sqrt(2.0) / (freq_mhz * 1e6)
    stack = diffraction_stack(env, dt_s, v_m_per_ns, step_m, delay_s)
    k_min = int(t_min_s / (dt_s * DECIMATE))
    s = stack.copy()
    s[:k_min] = 0
    ti, xi = np.unravel_index(int(np.argmax(s)), s.shape)
    # Absolute stack peak: every simulation has the same source amplitude, so it's comparable
    # across images. (Peak over the median scored empty nulls highest, since their median is ~0.)
    score = float(s[ti, xi])
    # Envelope along the focused hyperbola, to size the box.
    e = env[::DECIMATE]
    n_t, n_x = e.shape
    dtr = dt_s * DECIMATE * 1e9
    xs = np.arange(n_x)
    rows = hyperbola_rows(
        np.array([float(ti)]), (xs - xi) * step_m, v_m_per_ns * dtr, delay_s * 1e9 / dtr
    )[0]
    ri = np.minimum(np.rint(rows).astype(int), n_t - 1)
    along = e[ri, xs]
    keep = along >= REL_EXTENT * along[xi]
    c0 = xi
    while c0 > 0 and keep[c0 - 1]:
        c0 -= 1
    c1 = xi
    while c1 < n_x - 1 and keep[c1 + 1]:
        c1 += 1
    period_rows = 1e3 / freq_mhz / dtr
    r0 = max(ti - period_rows, 0)
    r1 = min(max(rows[c0], rows[c1]) + 1.5 * period_rows, n_t)
    box = (int(r0 * DECIMATE), int(np.ceil(r1 * DECIMATE)), int(c0), int(c1) + 1)
    return (int(ti * DECIMATE), int(xi)), box, score


def main() -> None:
    from src.data.check_gprmax_fidelity import phase_polarity, signed_references

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--raw-dir", type=Path, required=True)
    p.add_argument("--images", type=Path, required=True, help="processed images (for labels)")
    p.add_argument("--config", type=Path, default=Path("configs/synthetic_a1_full.yaml"))
    p.add_argument("--work-dir", type=Path, default=PROCESSED_DATA_DIR / "synthetic" / "fidelity")
    p.add_argument("--out", type=Path, default=RESULTS_DIR / "transfer_cv")
    p.add_argument("--image-size", type=int, default=416)
    a = p.parse_args()
    cfg = yaml.safe_load(a.config.open())
    rows = list(csv.DictReader((a.raw_dir / "manifest.csv").open()))
    outs = {}
    for cond in ("cbase_blind", "cbase_void"):
        d = a.out / cond / "fold0" / "seed0"
        d.mkdir(parents=True, exist_ok=True)
        outs[cond] = (d / "predictions.jsonl").open("w")
    n, s = 0, a.image_size
    for r in rows:
        stem = Path(r["in_file"]).stem
        mp = merged_bscan_path(a.raw_dir, stem)
        lbl = a.images / r["target_type"] / "labels" / f"{stem}.txt"
        if not mp.exists() or not lbl.exists():
            continue
        b, dt = read_merged_bscan(mp)
        freq = float(r["freq_mhz"])
        v = C_M_PER_NS / np.sqrt(float(r["host_eps"]))
        env = matched_envelope(b, dt, freq)
        (ai, aj), (r0, r1, c0, c1), score = detect(
            env, dt, freq, v, float(r["trace_step_m"]), t_min_s=np.sqrt(2) / (freq * 1e6)
        )
        bg = b - b.mean(axis=1, keepdims=True)
        pp = phase_polarity(bg[:, aj], signed_references(r, cfg, a.work_dir), dt, freq)
        sign = int(pp["arc_sign"] or 0)  # the frozen readout (note 15); 400 MHz reported only (D1)
        ns, nt = b.shape
        box = [c0 / nt * s, r0 / ns * s, c1 / nt * s, r1 / ns * s]
        gt = []
        for line in lbl.read_text().strip().splitlines():
            _, cx, cy, w, h = map(float, line.split())
            gt.append([(cx - w / 2) * s, (cy - h / 2) * s, (cx + w / 2) * s, (cy + h / 2) * s])
        base = {
            "stem": stem,
            "cell": r["scene_id"],
            "target_type": r["target_type"],
            "r": float(r["r_target"]),
            "host": r["host_name"],
            "freq_mhz": freq,
            "gt": gt,
            "gt_pts": [] if (ap := apex_point(r, ns, dt)) is None else [[ap[0] * s, ap[1] * s]],
            "boxes": [[round(q, 2) for q in box]],
            "polarity": sign,
            "apex_col": aj,
        }
        outs["cbase_blind"].write(json.dumps({**base, "scores": [score]}) + "\n")
        if sign > 0:
            outs["cbase_void"].write(json.dumps({**base, "scores": [score]}) + "\n")
        else:  # not void-like: an interpreter looking for voids reports nothing here
            outs["cbase_void"].write(json.dumps({**base, "boxes": [], "scores": []}) + "\n")
        n += 1
    for fh in outs.values():
        fh.close()
    print(f"Cbase: {n} B-scans scored -> {a.out}/cbase_*")


if __name__ == "__main__":
    main()
