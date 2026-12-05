"""A7 part 1 readout: base over top, base timing and top polarity on the antenna A-scans.

Applies the rules registered in experiment_03 (A7) to the runs from ``src.data.antenna_check
ascan``. Every time reference comes from the void alone; dense targets are read, never fitted.
Times are envelope maxima (padded Hilbert transform).

    python -m src.models.antenna_readout   # writes results/tables/a7_ascan.csv, prints P1 to P3
"""

from __future__ import annotations

import csv
from collections import defaultdict

import numpy as np
from scipy.signal import hilbert

from src.config import PROCESSED_DATA_DIR, RESULTS_DIR
from src.data.antenna_check import ANTENNAS, WORK, Cell, ascan_path, cells_from_manifest, offsets
from src.data.forward_model_1d import C_M_PER_NS

HALF_MAX = 0.5  # the registered "first scattered envelope peak of at least half the maximum"


def envelope(x: np.ndarray) -> np.ndarray:
    return np.abs(hilbert(x, N=2 * x.size))[: x.size]


def first_peak(env: np.ndarray, rel: float = HALF_MAX) -> int:
    thr = rel * env.max()
    for i in range(1, env.size - 1):
        if env[i] >= thr and env[i] >= env[i - 1] and env[i] > env[i + 1]:
            return i
    return int(np.argmax(env))


def peak_freq_hz(x: np.ndarray, dt: float) -> float:
    spec = np.abs(np.fft.rfft(x, n=8 * x.size))
    f = np.fft.rfftfreq(8 * x.size, dt)
    return float(f[np.argmax(spec)])


def geometric_top_ns(cell: Cell, sep: float) -> float:
    return 2 * np.hypot(cell.depth, sep / 2) * np.sqrt(cell.host_eps) / C_M_PER_NS


def window_max(
    env: np.ndarray, t_ns: np.ndarray, centre: float, half: float
) -> tuple[float, float]:
    m = np.abs(t_ns - centre) <= half
    i = np.flatnonzero(m)[np.argmax(env[m])]
    return float(env[i]), float(t_ns[i])


def scattered(cell: Cell, null: Cell, kind: str) -> tuple[np.ndarray, float]:
    from src.data.antenna_check import read_trace

    tr, dt = read_trace(ascan_path(cell, kind))
    tn, _ = read_trace(ascan_path(null, kind))
    return tr - tn, dt


def readout(cells: list[Cell]) -> list[dict]:
    by_host = defaultdict(dict)
    for c in cells:
        by_host[c.host][c.target] = c
    rows = []
    for kind in ANTENNAS:
        sep = offsets(kind)["sep"]
        for host, cs in sorted(by_host.items()):
            null, void = cs["null"], cs["void"]
            sv, dt = scattered(void, null, kind)
            t_ns = np.arange(sv.size) * dt * 1e9
            env_v = envelope(sv)
            iv = first_peak(env_v)
            t_ant = t_ns[iv] - geometric_top_ns(void, sep)
            period = 1e9 / peak_freq_hz(sv, dt)  # ns
            n_win = int(round(period / (dt * 1e9)))
            top_v = sv[max(iv - n_win // 2, 0) : iv + n_win // 2 + 1]
            for tt in ("rp020", "rm020", "rm030"):
                if tt not in cs:
                    continue
                c = cs[tt]
                s, _ = scattered(c, null, kind)
                env = envelope(s)
                t_top = geometric_top_ns(c, sep) + t_ant
                lens = 4 * c.radius * np.sqrt(c.eps_target) / C_M_PER_NS
                t_base = t_top + lens
                a_top, t_top_obs = window_max(env, t_ns, t_top, period / 2)
                a_base, _ = window_max(env, t_ns, t_base, period / 2)
                m = (t_ns >= t_top + lens / 2) & (t_ns <= t_top + 1.5 * lens)
                t_base_obs = float(t_ns[np.flatnonzero(m)[np.argmax(env[m])]])
                it = int(np.argmin(np.abs(t_ns - t_top_obs)))
                top = s[max(it - n_win // 2, 0) : it + n_win // 2 + 1]
                k = min(top.size, top_v.size)
                corr = float(np.dot(top[:k], top_v[:k]))
                rows.append(
                    {
                        "source": kind,
                        "host": host,
                        "target": tt,
                        "eps_target": c.eps_target,
                        "t_ant_ns": round(float(t_ant), 3),
                        "period_ns": round(period, 3),
                        "t_top_pred_ns": round(t_top, 3),
                        "t_base_pred_ns": round(t_base, 3),
                        "t_base_obs_ns": round(t_base_obs, 3),
                        "base_err_periods": round((t_base_obs - t_base) / period, 3),
                        "base_over_top": round(a_base / a_top, 3),
                        "top_corr_with_void_sign": int(np.sign(corr)),
                    }
                )
    return rows


def main() -> None:
    cells = cells_from_manifest(PROCESSED_DATA_DIR / "synthetic" / "a1_full" / "manifest.csv")
    rows = readout(cells)
    out = RESULTS_DIR / "tables" / "a7_ascan.csv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(
            f"{r['source']:10s} {r['host']:9s} {r['target']:5s} base/top {r['base_over_top']:5.2f}"
            f"  base err {r['base_err_periods']:+.2f} T  top sign vs void "
            f"{r['top_corr_with_void_sign']:+d}  (T {r['period_ns']:.2f} ns)"
        )
    ant = [r for r in rows if r["source"] != "dipole1500" and r["target"] != "rp020"]
    p1 = sum(r["base_over_top"] > 1 for r in ant)
    p2 = sum(abs(r["base_err_periods"]) <= 0.25 for r in ant)
    pol = [r for r in rows if r["source"] != "dipole1500"]
    p3 = sum((r["top_corr_with_void_sign"] < 0) == r["target"].startswith("rm") for r in pol)
    read = "survives" if p1 >= 7 else "fails" if p1 <= 4 else "partial"
    print(f"P1 base/top > 1: {p1}/{len(ant)} -> {read}")
    print(f"P2 timing within 0.25 T: {p2}/{len(ant)}")
    print(f"P3 polarity as predicted: {p3}/{len(pol)}")
    print(f"wrote {out} (runs in {WORK})")


if __name__ == "__main__":
    main()
