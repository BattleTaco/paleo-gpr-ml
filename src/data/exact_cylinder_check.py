"""A12: gprMax against the exact series solution for a dielectric cylinder (experiment_03, A12).

A line source and a receiver above a circular cylinder in a full space (no ground surface). The
exact scattered field is a Bessel and Hankel series; gprMax runs the same geometry. Both traces use
gprMax's own Ricker samples, and both are read with the A7 part 1 rules.

    python -m src.data.exact_cylinder_check simulate   # gprMax, 1 mm and 2 mm
    python -m src.data.exact_cylinder_check report     # results/tables/a12_exact_cylinder.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.special import h2vp, hankel2, jv, jvp

from src.config import PROCESSED_DATA_DIR, RESULTS_DIR
from src.data.check_gprmax_fidelity import read_ascan
from src.data.forward_model_1d import C_M_PER_NS
from src.data.generate_gprmax_models import eps_for_reflection
from src.models.antenna_readout import envelope, first_peak, peak_freq_hz, window_max

WORK = PROCESSED_DATA_DIR / "synthetic" / "a12_exact_cylinder"
TABLE = RESULTS_DIR / "tables" / "a12_exact_cylinder.csv"
VERDICT = RESULTS_DIR / "tables" / "a12_exact_cylinder.json"

EPS0 = 8.8541878128e-12
MU0 = 4e-7 * np.pi
HOSTS = {"dry_sand": 4.0, "limestone": 8.4}
TARGETS = {"void": None, "rm020": -0.20, "rm030": -0.30}
FREQ_HZ = 800e6
R = 0.05
SEP = 0.04
GAP = 0.08  # antennas above the top of the cylinder
HOST_SIGMA = 0.005
WINDOW_NS = 12.0
SIZE = 0.60
CX, CY = 0.30, 0.25
GRIDS = (0.001, 0.002)
TESTED_DX = 0.001


def eps_target(host_eps: float, target: str) -> float:
    r = TARGETS[target]
    return 1.0 if r is None else round(eps_for_reflection(host_eps, r), 4)


def antennas() -> tuple[tuple[float, float], tuple[float, float]]:
    y = CY + R + GAP
    return (CX - SEP / 2, y), (CX + SEP / 2, y)


# ---------------------------------------------------------------------------------------------
# gprMax
# ---------------------------------------------------------------------------------------------


def model_in(host_eps: float, target: str | None, dx: float) -> str:
    (sx, sy), (rx, ry) = antennas()
    lines = [
        f"#title: a12_{target or 'null'}",
        f"#domain: {SIZE:.4f} {SIZE:.4f} {dx:.4f}",
        f"#dx_dy_dz: {dx:.4f} {dx:.4f} {dx:.4f}",
        f"#time_window: {WINDOW_NS * 1e-9:.3e}",
        f"#material: {host_eps:.4g} {HOST_SIGMA:.4g} 1 0 host",
        f"#waveform: ricker 1 {FREQ_HZ:.4g} my_ricker",
        f"#hertzian_dipole: z {sx:.4f} {sy:.4f} 0 my_ricker",
        f"#rx: {rx:.4f} {ry:.4f} 0",
        f"#box: 0 0 0 {SIZE:.4f} {SIZE:.4f} {dx:.4f} host",
    ]
    if target is not None:
        lines.insert(5, f"#material: {eps_target(host_eps, target):.4g} 0 1 0 target")
        lines.append(f"#cylinder: {CX:.4f} {CY:.4f} 0 {CX:.4f} {CY:.4f} {dx:.4f} {R:.4f} target")
    return "\n".join(lines) + "\n"


def model_path(host: str, target: str, dx: float) -> Path:
    return WORK / f"dx{dx * 1e3:.0f}mm" / host / f"{target}.in"


def simulate() -> None:
    env = dict(os.environ, OMP_NUM_THREADS="1")
    for dx in GRIDS:
        for host, eh in HOSTS.items():
            for t in ("null", *TARGETS):
                p = model_path(host, t, dx)
                p.parent.mkdir(parents=True, exist_ok=True)
                text = model_in(eh, None if t == "null" else t, dx)
                if p.exists() and p.read_text() == text and p.with_suffix(".h5").exists():
                    continue
                p.write_text(text)
                cmd = [sys.executable, "-m", "gprMax", p.name, "-opencl", "--hide-progress-bars"]
                with p.with_suffix(".log").open("w") as fh:
                    rc = subprocess.run(
                        cmd, cwd=p.parent, env=env, stdout=fh, stderr=subprocess.STDOUT
                    ).returncode
                print(f"  {p.relative_to(WORK)} rc={rc}", flush=True)
                if rc != 0:
                    raise SystemExit(f"gprMax failed on {p}")


def gprmax_scattered(host: str, target: str, dx: float) -> tuple[np.ndarray, float]:
    tr, dt = read_ascan(model_path(host, target, dx).with_suffix(".h5"))
    tn, _ = read_ascan(model_path(host, "null", dx).with_suffix(".h5"))
    return tr - tn, dt


# ---------------------------------------------------------------------------------------------
# Exact series
# ---------------------------------------------------------------------------------------------


def ricker_samples(n: int, dt: float) -> np.ndarray:
    """gprMax's own Ricker current, sampled the way gprMax samples it."""
    from gprMax.waveforms import Waveform

    w = Waveform()
    w.type, w.freq, w.amp = "ricker", FREQ_HZ, 1
    w.calculate_coefficients()
    return np.array([w.calculate_value(k * dt, dt) for k in range(n)])


def series_terms(k2a: complex, rho_ratio: float) -> int:
    return int(abs(k2a) + 4 * abs(k2a) ** (1 / 3) + 25 + 10 * np.log10(rho_ratio + 1))


def exact_scattered(
    host_eps: float,
    eps_t: float,
    n: int,
    dt: float,
    src: tuple[float, float] | None = None,
    rx: tuple[float, float] | None = None,
    extra_terms: int = 0,
    pad: int = 4,
    target_sigma: float = 0.0,
) -> np.ndarray:
    """Scattered Ez at the receiver, time domain, same samples as gprMax (e^{jwt})."""
    s, r = antennas()
    src, rx = src or s, rx or r
    rs, phs = np.hypot(src[0] - CX, src[1] - CY), np.arctan2(src[1] - CY, src[0] - CX)
    rr, phr = np.hypot(rx[0] - CX, rx[1] - CY), np.arctan2(rx[1] - CY, rx[0] - CX)
    nfft = pad * n
    cur = np.fft.rfft(ricker_samples(n, dt), nfft)
    f = np.fft.rfftfreq(nfft, dt)
    out = np.zeros_like(cur)
    keep = (f > 0) & (f < 8 * FREQ_HZ)
    for i in np.flatnonzero(keep):
        w = 2 * np.pi * f[i]
        k1 = w * np.sqrt(MU0 * (EPS0 * host_eps - 1j * HOST_SIGMA / w))
        k2 = w * np.sqrt(MU0 * (EPS0 * eps_t - 1j * target_sigma / w))
        nmax = series_terms(k2 * R, rs / R) + extra_terms
        m = np.arange(nmax + 1)
        x1, x2 = k1 * R, k2 * R
        num = k2 * jv(m, x1) * jvp(m, x2) - k1 * jvp(m, x1) * jv(m, x2)
        den = k1 * h2vp(m, x1) * jv(m, x2) - k2 * hankel2(m, x1) * jvp(m, x2)
        c = num / den
        terms = c * hankel2(m, k1 * rs) * hankel2(m, k1 * rr) * np.cos(m * (phr - phs))
        total = terms[0] + 2 * terms[1:].sum()
        out[i] = -(w * MU0 / 4) * cur[i] * total
    return np.fft.irfft(out, nfft)[:n]


# ---------------------------------------------------------------------------------------------
# Readout and decision
# ---------------------------------------------------------------------------------------------


def read_pair(traces: dict, dt: float, host_eps: float) -> dict:
    """A7 part 1 rules on one solver's traces {void, rm020, rm030}."""
    t_ns = np.arange(traces["void"].size) * dt * 1e9
    t_geo = 2 * np.hypot(GAP, SEP / 2) * np.sqrt(host_eps) / C_M_PER_NS
    sv = traces["void"]
    t_ant = t_ns[first_peak(envelope(sv))] - t_geo
    period = 1e9 / peak_freq_hz(sv, dt)
    out = {}
    for t in ("rm020", "rm030"):
        env = envelope(traces[t])
        t_top = t_geo + t_ant
        t_base = t_top + 4 * R * np.sqrt(eps_target(host_eps, t)) / C_M_PER_NS
        a_top, _ = window_max(env, t_ns, t_top, period / 2)
        a_base, _ = window_max(env, t_ns, t_base, period / 2)
        out[t] = a_base / a_top
    return out


def corr(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / np.sqrt(np.dot(a, a) * np.dot(b, b)))


def decide(rows: list[dict]) -> dict:
    tested = [r for r in rows if r["dx_mm"] == TESTED_DX * 1e3]
    v1 = [r["corr"] >= 0.95 for r in tested]
    dense = [r for r in tested if r["target"] != "void"]
    v2 = [r["bt_exact"] > 1 for r in dense]
    v3 = [abs(r["bt_gprmax"] / r["bt_exact"] - 1) <= 0.10 for r in dense]
    return {
        "V1": {"cases": len(v1), "pass": sum(v1), "holds": all(v1)},
        "V2": {"cases": len(v2), "pass": sum(v2), "holds": all(v2)},
        "V3": {"cases": len(v3), "pass": sum(v3), "holds": all(v3)},
    }


def report() -> None:
    rows = []
    for dx in GRIDS:
        for host, eh in HOSTS.items():
            g, ex, dt = {}, {}, None
            for t in TARGETS:
                g[t], dt = gprmax_scattered(host, t, dx)
                ex[t] = exact_scattered(eh, eps_target(eh, t), g[t].size, dt)
            bg, be = read_pair(g, dt, eh), read_pair(ex, dt, eh)
            for t in TARGETS:
                rows.append(
                    {
                        "dx_mm": dx * 1e3,
                        "host": host,
                        "target": t,
                        "eps_target": eps_target(eh, t),
                        "corr": round(corr(g[t], ex[t]), 4),
                        "amp_ratio_gprmax_over_exact": round(
                            float(np.abs(g[t]).max() / np.abs(ex[t]).max()), 4
                        ),
                        "bt_gprmax": round(bg[t], 3) if t in bg else "",
                        "bt_exact": round(be[t], 3) if t in be else "",
                    }
                )
            np.savez(
                WORK / f"traces_dx{dx * 1e3:.0f}mm_{host}.npz",
                dt=dt,
                **{f"gprmax_{t}": g[t] for t in TARGETS},
                **{f"exact_{t}": ex[t] for t in TARGETS},
            )
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    with TABLE.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    v = decide(rows)
    VERDICT.write_text(json.dumps(v, indent=2))
    print(json.dumps(v, indent=2))


def code_checks() -> dict:
    """The three registered code checks, on the limestone rm030 case."""
    eh, et = HOSTS["limestone"], eps_target(HOSTS["limestone"], "rm030")
    n, dt = 6000, 2.0e-12
    base = exact_scattered(eh, et, n, dt)
    more = exact_scattered(eh, et, n, dt, extra_terms=40)
    null = exact_scattered(eh, eh, n, dt, target_sigma=HOST_SIGMA)
    # An asymmetric pair, so swapping the two ends is a real test.
    a, b = (CX - 0.05, CY + 0.14), (CX + 0.02, CY + 0.12)
    one = exact_scattered(eh, et, n, dt, src=a, rx=b)
    swapped = exact_scattered(eh, et, n, dt, src=b, rx=a)
    peak = np.abs(base).max()
    return {
        "terms_change": float(np.abs(more - base).max() / peak),
        "null_max": float(np.abs(null).max() / peak),
        "reciprocity": float(np.abs(swapped - one).max() / np.abs(one).max()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=("check", "simulate", "report"))
    a = ap.parse_args()
    if a.cmd == "check":
        print(json.dumps(code_checks(), indent=2))
    elif a.cmd == "simulate":
        simulate()
    else:
        report()


if __name__ == "__main__":
    main()
