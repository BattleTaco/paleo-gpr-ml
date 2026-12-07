"""Thickness sweep: where does the first arrival stop carrying the sign of r?

Why
---
At 400 MHz on 8 to 10 cm targets the arc rule (``arc_sign`` in check_gprmax_fidelity) failed its
held-out confirmation: sand, r = -0.20 read at theta -21 deg (note 15). My explanation was
tuning, with the target thickness near a quarter wavelength inside the target. This sweeps h /
lambda_in from 1/20 to 2 in both hosts, both signs of r and both frequencies, and reads every
point with the rule frozen as it was on 2026-12-03. The rule and the pass criterion were
committed before anything here ran (docs/experiments/thickness_sweep_prereg.md).

How
---
Every point is one apex A-scan, since the readout only uses the apex trace. Per point I simulate
the cylinder target, its null twin (target eps = host, target sigma 0, same as the generator),
and the three flat reference models that ``signed_references`` uses (empty, host over air, host
over PEC), all with the same domain, dx and time window. Everything runs on the GPU through
gprMax 4's OpenCL backend; the CPU is busy with the A1 set.

``check_gprmax_fidelity`` is imported, never edited. Its ``signed_references`` runs any missing
reference model through its own CPU ``run_gprmax``. I don't want that, so I call it twice: once
with ``run_gprmax`` swapped for a collector (writes the .in files, runs nothing), then the GPU
runs everything, then again with ``run_gprmax`` swapped for a function that raises, so a cache
miss can never quietly start a CPU run.

Run
---
    python -m src.data.run_thickness_sweep --anchor          # method check 1 (prereg)
    python -m src.data.run_thickness_sweep --simulate --workers 3
    python -m src.data.run_thickness_sweep --dx-check        # method check 2 (prereg)
    python -m src.data.run_thickness_sweep --report
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import yaml

import src.data.check_gprmax_fidelity as cgf
from src.config import PROCESSED_DATA_DIR, RESULTS_DIR
from src.data.forward_model_1d import C_M_PER_NS, reflection_coefficient
from src.data.generate_gprmax_models import eps_for_reflection, sweep_label

DATA_DIR = PROCESSED_DATA_DIR / "synthetic" / "thickness_sweep"
FIG_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"

# Pre-registered (thickness_sweep_prereg.md): the band where the sign is predicted not to be
# observable from the first arrival alone. Widess thin-bed limit to one period of base delay.
B_PRED = (1.0 / 8.0, 1.0 / 2.0)


# ---------------------------------------------------------------------------------------------
# Design
# ---------------------------------------------------------------------------------------------


def h_over_lambda_grid(lo: float, hi: float, n: int) -> np.ndarray:
    """n log-spaced values of h / lambda_in from lo to hi, both ends included."""
    return np.geomspace(lo, hi, n)


def lambda_in_m(eps: float, freq_mhz: float) -> float:
    """Wavelength (m) at the Ricker centre frequency inside a medium of relative eps."""
    return C_M_PER_NS / (freq_mhz * 1e-3) / math.sqrt(eps)


def choose_dx(h_m: float, choices: list[float], min_cells: int) -> float:
    """Largest dx from *choices* with at least *min_cells* across h, else the smallest choice.

    The floor is 0.5 mm because ``layered_in`` writes dx and positions with 4 decimals, so 0.25
    mm would come out as 0.0003 in the reference models and not match the target model.
    """
    for dx in sorted(choices, reverse=True):
        if h_m / dx >= min_cells:
            return dx
    return min(choices)


def _ceil_to(x: float, step: float) -> float:
    return math.ceil(round(x / step, 9)) * step


@dataclass(frozen=True)
class Point:
    """One sweep point: a cylinder of diameter h seen from an antenna pair right above it."""

    point_id: str
    host_name: str
    host_eps: float
    r: float
    eps_target: float
    freq_mhz: float
    h_index: int
    h_over_lambda: float
    lambda_in_m: float
    h_m: float
    radius_m: float
    top_m: float
    depth_m: float  # to the target centre
    dx_m: float
    width_m: float
    ground_m: float
    air_m: float
    x0_m: float
    src_x_m: float
    rx_x_m: float
    time_window_ns: float


def make_point(cfg: dict, host_name: str, host_eps: float, r: float, freq: float, k: int,
               hol: float) -> Point:
    """Lay out one point's geometry from the config (rules in the prereg, 'Design')."""
    g, gr = cfg["geometry"], cfg["grid"]
    eps_t = round(eps_for_reflection(host_eps, r), 4)
    lam = lambda_in_m(eps_t, freq)
    h = hol * lam
    dx = choose_dx(h, gr["dx_choices_m"], int(gr["min_cells_across_h"]))
    top = float(g["top_depth_m"])
    margin = max(float(g["min_margin_m"]), 0.5 * lambda_in_m(host_eps, freq))
    step = float(g["round_to_m"])
    width = max(float(g["min_width_m"]), _ceil_to(h + 2 * margin, step))
    ground = max(float(g["min_ground_m"]), _ceil_to(top + h + margin, step))
    x0 = round(width / 2.0, 4)
    half_sep = float(g["antenna_separation_m"]) / 2.0
    period_ns = 1e3 / freq
    t_base = 2.0 * (top * math.sqrt(host_eps) + h * math.sqrt(eps_t)) / C_M_PER_NS
    window = max(float(gr["min_time_window_ns"]), t_base + float(gr["extra_periods"]) * period_ns)
    window = math.ceil(window * 10.0) / 10.0
    pid = f"{host_name}_{sweep_label(r)}_f{int(freq):04d}_h{k:02d}"
    return Point(
        point_id=pid,
        host_name=host_name,
        host_eps=float(host_eps),
        r=float(r),
        eps_target=eps_t,
        freq_mhz=float(freq),
        h_index=k,
        h_over_lambda=float(hol),
        lambda_in_m=lam,
        h_m=h,
        radius_m=h / 2.0,
        top_m=top,
        depth_m=top + h / 2.0,
        dx_m=dx,
        width_m=width,
        ground_m=ground,
        air_m=float(g["air_gap_m"]),
        x0_m=x0,
        src_x_m=round(x0 - half_sep, 4),
        rx_x_m=round(x0 + half_sep, 4),
        time_window_ns=window,
    )


def build_points(cfg: dict) -> list[Point]:
    s = cfg["sweep"]
    grid = h_over_lambda_grid(s["h_over_lambda"]["lo"], s["h_over_lambda"]["hi"],
                              int(s["h_over_lambda"]["n"]))
    pts = []
    for host_name, host_eps in s["hosts"].items():
        for r in s["r"]:
            for freq in s["freqs_mhz"]:
                for k, hol in enumerate(grid):
                    pts.append(make_point(cfg, host_name, float(host_eps), float(r), float(freq),
                                          k, float(hol)))
    return pts


def check_inside(p: Point) -> None:
    """The target has to sit fully inside the ground with the margin and away from the PML."""
    if p.top_m <= 0 or p.depth_m + p.radius_m > p.ground_m - 0.03 + 1e-9:
        raise ValueError(f"{p.point_id}: target leaves the ground")
    if p.x0_m - p.radius_m < 0.03 or p.x0_m + p.radius_m > p.width_m - 0.03:
        raise ValueError(f"{p.point_id}: target too close to the side PML")


# ---------------------------------------------------------------------------------------------
# gprMax input
# ---------------------------------------------------------------------------------------------


def cylinder_in(title: str, p: Point, eps_target: float, host_sigma: float,
                target_sigma: float) -> str:
    """Single-trace 2D model: host half-space plus one cylinder. Same lines as the generator's
    ``build_input_file``, minus the trace steps and geometry view, with more decimals.

    The generator writes 3 decimals, which is fine for the A1 grid (2 mm, whole-mm radii) but
    rounds sub-mm dx and radii here, so I can't reuse it as is.
    """
    surface = p.ground_m
    yc = surface - p.depth_m
    dz = p.dx_m
    lines = [
        f"#title: {title}",
        f"#domain: {p.width_m:.4f} {p.ground_m + p.air_m:.4f} {dz:.4f}",
        f"#dx_dy_dz: {dz:.4f} {dz:.4f} {dz:.4f}",
        f"#time_window: {p.time_window_ns * 1e-9:.3e}",
        f"#material: {p.host_eps:.4g} {host_sigma:.4g} 1 0 host",
        f"#material: {eps_target:.4g} {target_sigma:.4g} 1 0 target",
        f"#waveform: ricker 1 {p.freq_mhz * 1e6:.4g} my_ricker",
        f"#hertzian_dipole: z {p.src_x_m:.4f} {surface:.4f} 0 my_ricker",
        f"#rx: {p.rx_x_m:.4f} {surface:.4f} 0",
        f"#box: 0 0 0 {p.width_m:.4f} {surface:.4f} {dz:.4f} host",
        f"#cylinder: {p.x0_m:.6f} {yc:.6f} 0 {p.x0_m:.6f} {yc:.6f} {dz:.4f} "
        f"{p.radius_m:.6f} target",
    ]
    return "\n".join(lines) + "\n"


def fidelity_row_cfg(p: Point, sigma: dict) -> tuple[dict, dict]:
    """The (row, cfg) pair ``signed_references`` expects, for this point's apex antennas.

    apex_index comes out 0: the antenna midpoint sits on the target centre and there is one trace.
    """
    row = {
        "src_x0_m": p.src_x_m,
        "rx_x0_m": p.rx_x_m,
        "trace_step_m": 0.004,
        "target_x_m": (p.src_x_m + p.rx_x_m) / 2.0,
        "host_eps": p.host_eps,
        "host_name": p.host_name,
        "depth_m": p.depth_m,
        "radius_m": p.radius_m,
        "freq_mhz": p.freq_mhz,
    }
    cfg = {
        "domain": {"width_m": p.width_m, "ground_depth_m": p.ground_m, "air_gap_m": p.air_m,
                   "dx_m": p.dx_m},
        "antenna": {"time_window_ns": p.time_window_ns},
        "target": {"host_sigma_s_m": sigma["host_sigma_s_m"]},
    }
    return row, cfg


# ---------------------------------------------------------------------------------------------
# Running on the GPU
# ---------------------------------------------------------------------------------------------


def run_opencl(in_path: Path) -> dict:
    """Run one single-trace model on the GPU (gprMax 4, OpenCL). One OpenMP thread for the host
    side, since the CPU is busy with another run."""
    env = dict(os.environ, OMP_NUM_THREADS="1")
    cmd = [sys.executable, "-m", "gprMax", in_path.name, "-opencl", "--hide-progress-bars"]
    t0 = time.perf_counter()
    with in_path.with_suffix(".log").open("w") as fh:
        proc = subprocess.run(cmd, cwd=in_path.parent, env=env, stdout=fh,
                              stderr=subprocess.STDOUT)
    return {"in_file": str(in_path), "wall_s": round(time.perf_counter() - t0, 2),
            "returncode": proc.returncode}


def run_all(in_paths: list[Path], workers: int, log_csv: Path) -> None:
    todo = [p for p in in_paths if not p.with_suffix(".h5").exists()]
    print(f"[thickness_sweep] {len(todo)} of {len(in_paths)} models to run on the GPU")
    new = not log_csv.exists()
    t0 = time.perf_counter()
    with log_csv.open("a", newline="") as fh, ThreadPoolExecutor(max_workers=workers) as pool:
        w = csv.DictWriter(fh, fieldnames=["in_file", "wall_s", "returncode"])
        if new:
            w.writeheader()
        futs = [pool.submit(run_opencl, p) for p in todo]
        for i, f in enumerate(as_completed(futs), 1):
            rec = f.result()
            w.writerow(rec)
            fh.flush()
            if rec["returncode"] != 0 or i % 25 == 0 or i == len(futs):
                print(f"  {i}/{len(futs)} {Path(rec['in_file']).name} {rec['wall_s']} s "
                      f"rc={rec['returncode']} ({time.perf_counter() - t0:.0f} s total)",
                      flush=True)


@contextmanager
def _patched_runner(fn):
    """Swap check_gprmax_fidelity's CPU ``run_gprmax`` for *fn* (and put it back)."""
    old = cgf.run_gprmax
    cgf.run_gprmax = fn
    try:
        yield
    finally:
        cgf.run_gprmax = old


def collect_reference_inputs(row: dict, cfg: dict, work: Path) -> list[Path]:
    """Write the .in files ``signed_references`` would run, without running anything."""
    found: list[Path] = []

    def collect(in_path: Path, threads: int = 8) -> Path:
        found.append(in_path)
        raise _Collected

    work.mkdir(parents=True, exist_ok=True)
    with _patched_runner(collect):
        for _ in range(4):  # one missing model per call, at most three
            try:
                cgf.signed_references(row, cfg, work)
                break
            except _Collected:
                # Pretend it ran so the next call moves on to the next model.
                _placeholder(found[-1])
    for p in found:
        p.with_suffix(".h5").unlink()  # placeholders only, never real output
    return found


class _Collected(Exception):
    pass


def _placeholder(in_path: Path) -> None:
    import h5py

    with h5py.File(in_path.with_suffix(".h5"), "w") as f:
        f.attrs["dt"] = 1.0
        f.create_dataset("rxs/rx1/Ez", data=np.zeros(4))


def _no_cpu(in_path: Path, threads: int = 8) -> Path:
    raise RuntimeError(f"reference {in_path.name} missing: it would run on the CPU, refusing")


def gpu_signed_references(row: dict, cfg: dict, work: Path) -> dict:
    """``signed_references`` with every model already on disk; never runs the CPU solver."""
    with _patched_runner(_no_cpu):
        return cgf.signed_references(row, cfg, work)


def point_inputs(p: Point, sigma: dict, root: Path) -> list[Path]:
    """Write target, null and reference .in files for one point. Returns all of them."""
    work = root / p.point_id
    work.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, eps, sig in (
        ("target", p.eps_target, sigma["target_sigma_s_m"]),
        ("null", p.host_eps, sigma["target_sigma_s_m"]),
    ):
        path = work / f"{name}.in"
        text = cylinder_in(f"{p.point_id}__{name}", p, eps, sigma["host_sigma_s_m"], sig)
        if not path.exists() or path.read_text() != text:
            path.write_text(text)
            path.with_suffix(".h5").unlink(missing_ok=True)
        paths.append(path)
    row, fcfg = fidelity_row_cfg(p, sigma)
    paths += [work / f.name for f in collect_reference_inputs(row, fcfg, work)]
    # Reference .in files that already have output are not collected again; add them back.
    paths += sorted(q for q in work.glob("sref_*.in") if q not in paths)
    return paths


# ---------------------------------------------------------------------------------------------
# Readout
# ---------------------------------------------------------------------------------------------


def read_point(p: Point, sigma: dict, root: Path) -> dict:
    """Apex readout of one point with the frozen rule."""
    work = root / p.point_id
    tgt, dt = cgf.read_ascan(work / "target.h5")
    nul, _ = cgf.read_ascan(work / "null.h5")
    scat = tgt - nul
    row, fcfg = fidelity_row_cfg(p, sigma)
    refs = gpu_signed_references(row, fcfg, work)
    pp = cgf.phase_polarity(scat, refs, dt, p.freq_mhz)
    a0, _ = cgf._first_window(scat, dt, p.freq_mhz)
    b0, _ = cgf._first_window(refs["air"], dt, p.freq_mhz)
    return {
        **asdict(p),
        "r_check": round(reflection_coefficient(p.host_eps, p.eps_target), 4),
        "theta_air_deg": pp["theta_air_deg"],
        "theta_pec_deg": pp["theta_pec_deg"],
        "corr_air": pp["corr_air"],
        "corr_pec": pp["corr_pec"],
        "arc_sign": pp["arc_sign"],
        "band_sign": pp["sign"],
        # Where the target's readout window starts relative to the air reference's, in ns. The
        # reference sits at the target's top, so a big offset means the window caught a later
        # arrival (the base echo) instead of the top.
        "window_offset_ns": (a0 - b0) * dt * 1e9,
        **score(p.r, pp["arc_sign"]),
    }


def score(r: float, call: int) -> dict:
    """Right / wrong / abstain for one arc_sign call against the true sign of r."""
    truth = 1 if r > 0 else -1
    return {
        "decided": call != 0,
        "correct": call == truth,
        "wrong": call != 0 and call != truth,
        "abstain": call == 0,
    }


def fractions(rows: list[dict], key_fields: tuple[str, ...]) -> list[dict]:
    """Decided and correct fractions per h / lambda_in value, grouped by *key_fields*."""
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        k = tuple(r[f] for f in key_fields) + (r["h_index"],)
        groups.setdefault(k, []).append(r)
    out = []
    for k, rs in sorted(groups.items()):
        n = len(rs)
        dec = sum(bool(r["decided"]) for r in rs)
        cor = sum(bool(r["correct"]) for r in rs)
        out.append({
            "group": "all" if not key_fields else "_".join(str(x) for x in k[:-1]),
            "h_index": k[-1],
            "h_over_lambda": rs[0]["h_over_lambda"],
            "n": n,
            "decided": dec,
            "correct": cor,
            "wrong": dec - cor,
            "abstain": n - dec,
            "decided_frac": dec / n,
            "correct_frac": cor / n,
            "correct_of_decided": cor / dec if dec else float("nan"),
        })
    return out


def span(values: list[float]) -> list[float] | None:
    """Smallest [min, max] interval holding *values*, or None if empty."""
    return [min(values), max(values)] if values else None


def verdict(rows: list[dict], band: tuple[float, float] = B_PRED) -> dict:
    """Pre-registered primary test plus the descriptive empirical bands."""
    lo, hi = band
    outside = [r for r in rows if not (lo - 1e-12 <= r["h_over_lambda"] <= hi + 1e-12)]
    wrong_out = [r for r in outside if r["wrong"]]
    groups = sorted({(r["host_name"], r["freq_mhz"]) for r in rows})
    return {
        "band_pred": [lo, hi],
        "n_points": len(rows),
        "n_outside": len(outside),
        "wrong_outside": len(wrong_out),
        "abstain_outside": sum(bool(r["abstain"]) for r in outside),
        "wrong_outside_ids": [r["point_id"] for r in wrong_out],
        "pass": not wrong_out,
        "n_wrong_total": sum(bool(r["wrong"]) for r in rows),
        "n_abstain_total": sum(bool(r["abstain"]) for r in rows),
        "empirical_wrong_band": span([r["h_over_lambda"] for r in rows if r["wrong"]]),
        "empirical_abstain_band": span([r["h_over_lambda"] for r in rows if r["abstain"]]),
        "per_group": {
            f"{h}_{int(f)}": {
                "wrong_band": span([r["h_over_lambda"] for r in rows
                                    if r["wrong"] and (r["host_name"], r["freq_mhz"]) == (h, f)]),
                "abstain_band": span(
                    [
                        r["h_over_lambda"]
                        for r in rows
                        if r["abstain"] and (r["host_name"], r["freq_mhz"]) == (h, f)
                    ]
                ),
            }
            for h, f in groups
        },
    }


# ---------------------------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------------------------


def wrap_deg(th: float) -> float:
    return (th + 180.0) % 360.0 - 180.0


def plot_theta(rows: list[dict], out_png: Path) -> None:
    """theta (air reference) vs h / lambda_in, one panel per host and sign of r."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hosts = sorted({r["host_name"] for r in rows})
    fig, axes = plt.subplots(len(hosts), 2, figsize=(11, 4.2 * len(hosts)), sharex=True,
                             sharey=True, squeeze=False)
    colors = {0.1: "#4C72B0", 0.2: "#C44E52"}
    lo_b, hi_b = cgf.ARC_BOUNDARIES_DEG
    m = cgf.ARC_ABSTAIN_DEG
    for i, host in enumerate(hosts):
        for j, sgn in enumerate((1, -1)):
            ax = axes[i][j]
            # r > 0 arc is (-45, 135): shade it, and the abstain margins.
            ax.axhspan(lo_b, hi_b, color="#e8f0e8", zorder=0)
            for b in (lo_b, hi_b, hi_b - 360):
                ax.axhspan(b - m, b + m, color="#dddddd", zorder=0)
            ax.axvspan(*B_PRED, color="#fff1d6", alpha=0.7, zorder=0)
            for absr in (0.1, 0.2):
                for freq, ls, mk in ((400.0, "-", "o"), (800.0, "--", "s")):
                    pts = sorted(
                        (r for r in rows if r["host_name"] == host and r["freq_mhz"] == freq
                         and abs(r["r"] - sgn * absr) < 1e-9),
                        key=lambda r: r["h_over_lambda"],
                    )
                    if not pts:
                        continue
                    x = [r["h_over_lambda"] for r in pts]
                    y = [wrap_deg(r["theta_air_deg"]) for r in pts]
                    ax.plot(x, y, ls=ls, color=colors[absr], lw=1.2, alpha=0.8)
                    for r, xx, yy in zip(pts, x, y):
                        face = colors[absr] if r["correct"] else "white"
                        edge = "black" if r["wrong"] else colors[absr]
                        ax.scatter([xx], [yy], marker=mk, s=36, facecolor=face, edgecolor=edge,
                                   linewidth=1.6 if r["wrong"] else 1.0, zorder=3)
                    ax.plot([], [], ls=ls, marker=mk, color=colors[absr],
                            label=f"r = {sgn * absr:+.2f}, {int(freq)} MHz")
            ax.set_xscale("log")
            ax.set_ylim(-180, 180)
            ax.set_yticks(range(-180, 181, 45))
            ax.set_title(f"{host}, r {'> 0' if sgn > 0 else '< 0'}")
            ax.grid(alpha=0.3)
            if i == len(hosts) - 1:
                ax.set_xlabel("h / lambda_in (target diameter over wavelength inside it)")
            if j == 0:
                ax.set_ylabel("theta vs air reference (deg)")
            ax.legend(fontsize=7, loc="lower left")
    fig.suptitle(
        "Thickness sweep, frozen arc rule. Green: r > 0 arc. Grey: abstain. Tan: predicted band "
        "[1/8, 1/2].\nFilled = right, hollow = abstain or wrong, black edge = wrong.",
        fontsize=9,
    )
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_fractions(frac_rows: list[dict], out_png: Path, dpi: int = 150) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    allr = [r for r in frac_rows if r["group"] == "all"]
    x = [r["h_over_lambda"] for r in allr]
    ax.axvspan(*B_PRED, color="#fff1d6", alpha=0.7, zorder=0, label="predicted band")
    ax.plot(x, [r["decided_frac"] for r in allr], "o-", label="decided")
    ax.plot(x, [r["correct_frac"] for r in allr], "s-", label="correct")
    ax.plot(x, [r["wrong"] / r["n"] for r in allr], "x-", color="black", label="wrong")
    ax.set_xscale("log")
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("h / lambda_in")
    ax.set_ylabel(f"fraction of {allr[0]['n']} points")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=dpi)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# Method checks
# ---------------------------------------------------------------------------------------------


def anchor_point(cfg: dict) -> Point:
    """The failed confirmation point, rebuilt as one single-trace model (prereg check 1)."""
    a = cfg["anchor"]
    eps_t = round(eps_for_reflection(float(a["host_eps"]), float(a["r"])), 4)
    return Point(
        point_id="anchor_confirm_sand_rm020",
        host_name=a["host_name"],
        host_eps=float(a["host_eps"]),
        r=float(a["r"]),
        eps_target=eps_t,
        freq_mhz=float(a["freq_mhz"]),
        h_index=-1,
        h_over_lambda=2 * float(a["radius_m"]) / lambda_in_m(eps_t, float(a["freq_mhz"])),
        lambda_in_m=lambda_in_m(eps_t, float(a["freq_mhz"])),
        h_m=2 * float(a["radius_m"]),
        radius_m=float(a["radius_m"]),
        top_m=float(a["depth_m"]) - float(a["radius_m"]),
        depth_m=float(a["depth_m"]),
        dx_m=float(a["dx_m"]),
        width_m=float(a["width_m"]),
        ground_m=float(a["ground_m"]),
        air_m=float(cfg["geometry"]["air_gap_m"]),
        x0_m=float(a["target_x_m"]),
        src_x_m=float(a["src_x_m"]),
        rx_x_m=float(a["rx_x_m"]),
        time_window_ns=float(a["time_window_ns"]),
    )


def with_dx(p: Point, dx: float) -> Point:
    d = asdict(p)
    d.update(point_id=f"{p.point_id}_dx{int(round(dx * 1e5)):03d}", dx_m=dx)
    return Point(**d)


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------


def _load(path: Path) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh)


def main() -> None:
    ap = argparse.ArgumentParser(description="Thickness sweep of the frozen arc rule (note 16).")
    ap.add_argument("--config", type=Path, default=Path("configs/thickness_sweep.yaml"))
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--workers", type=int, default=3, help="GPU models run at the same time")
    ap.add_argument("--anchor", action="store_true", help="method check 1")
    ap.add_argument("--anchor-bscan", type=Path, default=None,
                    help="confirm_arc dir with the B-scans, to compare the apex trace directly")
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--dx-check", action="store_true", help="method check 2")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--only", type=str, default=None, help="substring filter on point ids")
    a = ap.parse_args()

    cfg = _load(a.config)
    sigma = cfg["material"]
    root = a.data_dir
    root.mkdir(parents=True, exist_ok=True)
    log_csv = root / "run_log.csv"

    if a.anchor:
        p = anchor_point(cfg)
        run_all(point_inputs(p, sigma, root), a.workers, log_csv)
        res = read_point(p, sigma, root)
        res["bscan_theta_deg"] = float(cfg["anchor"]["bscan_theta_deg"])
        res["theta_diff_deg"] = wrap_deg(res["theta_air_deg"] - res["bscan_theta_deg"])
        res["anchor_pass"] = abs(res["theta_diff_deg"]) <= float(cfg["anchor"]["tol_deg"])
        if a.anchor_bscan is not None:
            from src.data.process_gprmax_output import read_merged_bscan

            stem = "dry_sand_d015_f0400"
            b, dtb = read_merged_bscan(a.anchor_bscan / f"{stem}__rm020_merged.h5")
            n, _ = read_merged_bscan(a.anchor_bscan / f"{stem}__null_merged.h5")
            col = (b - n)[:, 48]
            t, _ = cgf.read_ascan(root / p.point_id / "target.h5")
            nn, _ = cgf.read_ascan(root / p.point_id / "null.h5")
            mine = t - nn
            k = min(col.size, mine.size)
            res["bscan_apex_corr"] = float(np.corrcoef(col[:k], mine[:k])[0, 1])
            res["bscan_apex_max_rel_diff"] = float(
                np.max(np.abs(col[:k] - mine[:k])) / np.max(np.abs(col[:k])))
            refs = gpu_signed_references(*fidelity_row_cfg(p, sigma), root / p.point_id)
            res["bscan_apex_theta_recomputed"] = cgf.phase_polarity(
                col, refs, dtb, p.freq_mhz)["theta_air_deg"]
        out = TABLE_DIR / "thickness_sweep_anchor.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2, default=float))
        print(json.dumps({k: res[k] for k in res if "theta" in k or "anchor" in k
                          or "bscan" in k}, indent=2))

    points = build_points(cfg)
    for p in points:
        check_inside(p)
    if a.only:
        points = [p for p in points if a.only in p.point_id]

    if a.simulate:
        paths: list[Path] = []
        for p in points:
            paths += point_inputs(p, sigma, root)
        run_all(paths, a.workers, log_csv)

    if a.dx_check:
        # Thinnest point (h index 0) of the case with the smallest lambda_in, and the failed
        # confirmation's neighbourhood inside B_pred: sand, r = -0.20, 400 MHz, the grid value
        # nearest 0.32. The thinnest is at the 0.5 mm floor, so it is checked at 2x dx instead.
        thin = min((p for p in points if p.h_index == 0), key=lambda p: p.lambda_in_m)
        mid_cands = [p for p in points if p.host_name == "dry_sand" and abs(p.r + 0.2) < 1e-9
                     and p.freq_mhz == 400.0]
        mid = min(mid_cands, key=lambda p: abs(p.h_over_lambda - 0.32))
        pairs = [(thin, with_dx(thin, thin.dx_m * 2)), (mid, with_dx(mid, mid.dx_m / 2))]
        paths = []
        for base, alt in pairs:
            paths += point_inputs(base, sigma, root) + point_inputs(alt, sigma, root)
        run_all(paths, a.workers, log_csv)
        out = []
        for base, alt in pairs:
            rb, ra = read_point(base, sigma, root), read_point(alt, sigma, root)
            out.append({"point_id": base.point_id, "dx_base_m": base.dx_m, "dx_alt_m": alt.dx_m,
                        "theta_base": rb["theta_air_deg"], "theta_alt": ra["theta_air_deg"],
                        "arc_base": rb["arc_sign"], "arc_alt": ra["arc_sign"],
                        "flip": rb["arc_sign"] != ra["arc_sign"]})
        (TABLE_DIR / "thickness_sweep_dx_check.json").write_text(json.dumps(out, indent=2))
        print(json.dumps(out, indent=2))

    if a.report:
        rows = [read_point(p, sigma, root) for p in points]
        TABLE_DIR.mkdir(parents=True, exist_ok=True)
        with (TABLE_DIR / "thickness_sweep_points.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        frac = (fractions(rows, ()) + fractions(rows, ("host_name", "freq_mhz"))
                + fractions(rows, ("host_name", "freq_mhz", "r")))
        with (TABLE_DIR / "thickness_sweep.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(frac[0].keys()))
            w.writeheader()
            w.writerows(frac)
        v = verdict(rows)
        (TABLE_DIR / "thickness_sweep_summary.json").write_text(json.dumps(v, indent=2))
        plot_theta(rows, FIG_DIR / "thickness_sweep_theta.png")
        plot_fractions(frac, FIG_DIR / "thickness_sweep_fractions.png")
        print(json.dumps(v, indent=2))


if __name__ == "__main__":
    main()
