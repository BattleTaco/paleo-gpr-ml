"""A11: does the base echo need a round target? (experiment_03, amendment A11)

Dense targets of several shapes in the A1 2D setup, one apex A-scan each, read with the A7 part 1
rules. Every shape has its top 0.08 m down and is 0.10 m thick through the top, so the predicted
top and base times are the same for all of them; only the shape around the apex changes.

    python -m src.data.lens_shape_check simulate   # writes and runs the models on the GPU
    python -m src.data.lens_shape_check report     # results/tables/a11_lens_shape.csv, S0 to C1
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.path import Path as MplPath

from src.config import PROCESSED_DATA_DIR, RESULTS_DIR
from src.data.check_gprmax_fidelity import read_ascan
from src.data.forward_model_1d import C_M_PER_NS
from src.data.generate_gprmax_models import eps_for_reflection
from src.models.antenna_readout import envelope, first_peak, peak_freq_hz, window_max

WORK = PROCESSED_DATA_DIR / "synthetic" / "a11_lens_shape"
TABLE = RESULTS_DIR / "tables" / "a11_lens_shape.csv"
VERDICT = RESULTS_DIR / "tables" / "a11_lens_shape.json"

HOSTS = {"dry_sand": 4.0, "limestone": 8.4}
TARGETS = {"void": None, "rm020": -0.20, "rm030": -0.30}
FREQ_MHZ = 800.0
DX = 0.001
WIDTH = 1.20
GROUND = 0.30
AIR = 0.04
SEP = 0.04
TOP_DEPTH = 0.08
H = 0.10
WINDOW_NS = 12.0
HOST_SIGMA = 0.005
TARGET_SIGMA = 0.0
X_MID = WIDTH / 2

ROUNDED = ("circle_cyl", "ell2", "tall", "blob1", "blob2", "blob3")
SHAPES = ("circle_cyl", "circle_box", "ell2", "ell4", "tall", "blob1", "blob2", "blob3", "slab")
SLAB_HALF_WIDTH = 0.40
N_BOUNDARY = 4000


# ---------------------------------------------------------------------------------------------
# Shapes
# ---------------------------------------------------------------------------------------------


def blob_radius(seed: int, theta: np.ndarray) -> np.ndarray:
    """r(theta) = 0.05 (1 + sum_k a_k cos(k theta + phi_k)), k = 2, 3, 4 (registered in A11)."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(-0.12, 0.12, size=3)
    phi = rng.uniform(0.0, 2 * np.pi, size=3)
    out = np.ones_like(theta)
    for k, ak, pk in zip((2, 3, 4), a, phi, strict=True):
        out += ak * np.cos(k * theta + pk)
    return 0.05 * out


def outline(shape: str) -> np.ndarray:
    """Closed boundary (N x 2), centred near the origin, y up, before placing."""
    t = np.linspace(0.0, 2 * np.pi, N_BOUNDARY, endpoint=False)
    axes = {
        "circle_cyl": (0.05, 0.05),
        "circle_box": (0.05, 0.05),
        "ell2": (0.10, 0.05),
        "ell4": (0.20, 0.05),
        "tall": (0.025, 0.05),
    }
    if shape in axes:
        a, b = axes[shape]
        return np.column_stack([a * np.cos(t), b * np.sin(t)])
    if shape.startswith("blob"):
        r = blob_radius(int(shape[4:]), t)
        return np.column_stack([r * np.cos(t), r * np.sin(t)])
    if shape == "slab":
        w = SLAB_HALF_WIDTH
        return np.array([[-w, -H / 2], [w, -H / 2], [w, H / 2], [-w, H / 2]])
    raise ValueError(shape)


def chord_at(poly: np.ndarray, x: float) -> float:
    """Vertical thickness of the shape along the line through x (fine sampling)."""
    ys = np.linspace(poly[:, 1].min() - 1e-3, poly[:, 1].max() + 1e-3, 200_001)
    inside = MplPath(poly).contains_points(np.column_stack([np.full_like(ys, x), ys]))
    return float(inside.sum() * (ys[1] - ys[0]))


@dataclass(frozen=True)
class Placed:
    shape: str
    poly: np.ndarray  # domain coordinates
    x_top: float
    thickness: float  # through the top, after placing


def place(shape: str) -> Placed:
    """Scale (blobs only) so the thickness through the top is H, then put the top at
    TOP_DEPTH below the surface and x_top in the middle of the domain."""
    p = outline(shape)
    i = int(np.argmax(p[:, 1]))
    x0, y0 = p[i]
    if shape.startswith("blob"):
        s = H / chord_at(p, x0)
        p = (p - [x0, y0]) * s + [x0, y0]
    if shape == "slab":
        x0 = 0.0
    p = p - [x0, y0] + [X_MID, GROUND - TOP_DEPTH]
    return Placed(shape, p, X_MID, chord_at(p, X_MID))


def rows(placed: Placed) -> list[tuple[float, float, float, float]]:
    """One box per run of cells whose centres are inside the shape: (x0, y0, x1, y1)."""
    p = placed.poly
    i0 = int(np.floor(p[:, 0].min() / DX)) - 1
    i1 = int(np.ceil(p[:, 0].max() / DX)) + 1
    j0 = int(np.floor(p[:, 1].min() / DX)) - 1
    j1 = int(np.ceil(p[:, 1].max() / DX)) + 1
    ii = np.arange(i0, i1 + 1)
    jj = np.arange(j0, j1 + 1)
    gx, gy = np.meshgrid((ii + 0.5) * DX, (jj + 0.5) * DX)
    inside = MplPath(p).contains_points(np.column_stack([gx.ravel(), gy.ravel()]))
    inside = inside.reshape(gx.shape)
    out = []
    for r, j in enumerate(jj):
        row = np.concatenate([[False], inside[r], [False]]).astype(int)
        d = np.diff(row)
        for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True):
            out.append((ii[a] * DX, j * DX, ii[b - 1] * DX + DX, j * DX + DX))
    return out


# ---------------------------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------------------------


def eps_target(host_eps: float, target: str) -> float:
    r = TARGETS[target]
    return 1.0 if r is None else round(eps_for_reflection(host_eps, r), 4)


def model_in(title: str, host_eps: float, target: str | None, placed: Placed | None) -> str:
    surface = GROUND
    lines = [
        f"#title: {title}",
        f"#domain: {WIDTH:.4f} {GROUND + AIR:.4f} {DX:.4f}",
        f"#dx_dy_dz: {DX:.4f} {DX:.4f} {DX:.4f}",
        f"#time_window: {WINDOW_NS * 1e-9:.3e}",
        f"#material: {host_eps:.4g} {HOST_SIGMA:.4g} 1 0 host",
    ]
    if target is not None:
        lines.append(f"#material: {eps_target(host_eps, target):.4g} {TARGET_SIGMA:.4g} 1 0 target")
    lines += [
        f"#waveform: ricker 1 {FREQ_MHZ * 1e6:.4g} my_ricker",
        f"#hertzian_dipole: z {X_MID - SEP / 2:.4f} {surface:.4f} 0 my_ricker",
        f"#rx: {X_MID + SEP / 2:.4f} {surface:.4f} 0",
        f"#box: 0 0 0 {WIDTH:.4f} {surface:.4f} {DX:.4f} host",
    ]
    if target is not None and placed is not None:
        if placed.shape == "circle_cyl":
            yc = surface - TOP_DEPTH - 0.05
            lines.append(
                f"#cylinder: {X_MID:.4f} {yc:.4f} 0 {X_MID:.4f} {yc:.4f} {DX:.4f} 0.0500 target"
            )
        else:
            for x0, y0, x1, y1 in rows(placed):
                lines.append(f"#box: {x0:.4f} {y0:.4f} 0 {x1:.4f} {y1:.4f} {DX:.4f} target")
    return "\n".join(lines) + "\n"


def model_path(host: str, shape: str | None, target: str) -> Path:
    name = "null" if target == "null" else f"{shape}__{target}"
    return WORK / host / f"{name}.in"


def corner_check() -> list[str]:
    """The slab's corner diffraction must arrive after every base window (A11, slab)."""
    bad = []
    period = 1e3 / FREQ_MHZ  # ns, nominal
    for host, eh in HOSTS.items():
        t_corner = 2 * np.hypot(SLAB_HALF_WIDTH, TOP_DEPTH) * np.sqrt(eh) / C_M_PER_NS
        for t in ("rm020", "rm030"):
            t_top = 2 * np.hypot(TOP_DEPTH, SEP / 2) * np.sqrt(eh) / C_M_PER_NS
            t_base = t_top + 2 * H * np.sqrt(eps_target(eh, t)) / C_M_PER_NS
            if t_corner <= t_base + period:
                bad.append(
                    f"{host} {t}: corner {t_corner:.2f} ns, base window to {t_base + period:.2f} ns"
                )
    return bad


def write_models() -> list[Path]:
    bad = corner_check()
    if bad:
        raise SystemExit("slab corner check failed:\n" + "\n".join(bad))
    placed = {s: place(s) for s in SHAPES}
    for s, pl in placed.items():
        if abs(pl.thickness - H) > 2e-3 or abs(pl.x_top - X_MID) > 1e-9:
            raise SystemExit(f"{s}: thickness {pl.thickness:.4f} m, x_top {pl.x_top:.4f}")
        lo_x, hi_x = pl.poly[:, 0].min(), pl.poly[:, 0].max()
        if lo_x < 0.10 or hi_x > WIDTH - 0.10 or pl.poly[:, 1].min() < 0.05:
            raise SystemExit(f"{s}: too close to the domain edge")
    paths = []
    for host, eh in HOSTS.items():
        jobs = [("null", None, None)] + [(t, s, placed[s]) for s in SHAPES for t in TARGETS]
        for t, s, pl in jobs:
            path = model_path(host, s, t)
            path.parent.mkdir(parents=True, exist_ok=True)
            text = model_in(path.stem, eh, None if t == "null" else t, pl)
            if not path.exists() or path.read_text() != text:
                path.write_text(text)
                path.with_suffix(".h5").unlink(missing_ok=True)
            paths.append(path)
    return paths


def run_one(path: Path) -> dict:
    env = dict(os.environ, OMP_NUM_THREADS="1")
    cmd = [sys.executable, "-m", "gprMax", path.name, "-opencl", "--hide-progress-bars"]
    t0 = time.perf_counter()
    with path.with_suffix(".log").open("w") as fh:
        rc = subprocess.run(
            cmd, cwd=path.parent, env=env, stdout=fh, stderr=subprocess.STDOUT
        ).returncode
    return {"in_file": str(path), "wall_s": round(time.perf_counter() - t0, 2), "returncode": rc}


def simulate() -> None:
    paths = write_models()
    todo = [p for p in paths if not p.with_suffix(".h5").exists()]
    print(f"[a11] {len(todo)} of {len(paths)} models to run")
    for i, p in enumerate(todo, 1):
        rec = run_one(p)
        print(
            f"  {i}/{len(todo)} {p.parent.name}/{p.name} {rec['wall_s']} s rc={rec['returncode']}",
            flush=True,
        )
        if rec["returncode"] != 0:
            raise SystemExit(f"gprMax failed on {p}, see {p.with_suffix('.log')}")


# ---------------------------------------------------------------------------------------------
# Readout (A7 part 1 rules, void of the same shape as the time reference)
# ---------------------------------------------------------------------------------------------


def scattered(host: str, shape: str, target: str) -> tuple[np.ndarray, float]:
    tr, dt = read_ascan(model_path(host, shape, target).with_suffix(".h5"))
    tn, _ = read_ascan(model_path(host, None, "null").with_suffix(".h5"))
    return tr - tn, dt


def read_shape(host: str, shape: str) -> list[dict]:
    eh = HOSTS[host]
    t_geo = 2 * np.hypot(TOP_DEPTH, SEP / 2) * np.sqrt(eh) / C_M_PER_NS
    sv, dt = scattered(host, shape, "void")
    t_ns = np.arange(sv.size) * dt * 1e9
    iv = first_peak(envelope(sv))
    t_ant = t_ns[iv] - t_geo
    period = 1e9 / peak_freq_hz(sv, dt)
    n_win = int(round(period / (dt * 1e9)))
    top_v = sv[max(iv - n_win // 2, 0) : iv + n_win // 2 + 1]
    out = []
    for t in ("rm020", "rm030"):
        et = eps_target(eh, t)
        s, _ = scattered(host, shape, t)
        env = envelope(s)
        t_top = t_geo + t_ant
        lens = 2 * H * np.sqrt(et) / C_M_PER_NS
        t_base = t_top + lens
        a_top, t_top_obs = window_max(env, t_ns, t_top, period / 2)
        a_base, _ = window_max(env, t_ns, t_base, period / 2)
        m = (t_ns >= t_top + lens / 2) & (t_ns <= t_top + 1.5 * lens)
        t_base_obs = float(t_ns[np.flatnonzero(m)[np.argmax(env[m])]])
        it = int(np.argmin(np.abs(t_ns - t_top_obs)))
        top = s[max(it - n_win // 2, 0) : it + n_win // 2 + 1]
        k = min(top.size, top_v.size)
        out.append(
            {
                "host": host,
                "shape": shape,
                "target": t,
                "eps_target": et,
                "t_ant_ns": round(float(t_ant), 3),
                "period_ns": round(period, 3),
                "t_top_pred_ns": round(float(t_top), 3),
                "t_base_pred_ns": round(float(t_base), 3),
                "base_err_periods": round((t_base_obs - t_base) / period, 3),
                "base_over_top": round(a_base / a_top, 3),
                "top_corr_with_void_sign": int(np.sign(np.dot(top[:k], top_v[:k]))),
            }
        )
    return out


def keeps(rows_: list[dict], shape: str) -> int:
    return sum(r["base_over_top"] > 1 for r in rows_ if r["shape"] == shape)


def decide(rows_: list[dict]) -> dict:
    """S0, S1, S2 and C1 exactly as registered in A11."""
    by = {(r["host"], r["shape"], r["target"]): r["base_over_top"] for r in rows_}
    slab_below = sum(r["base_over_top"] < 1 for r in rows_ if r["shape"] == "slab")
    s0 = slab_below >= 3
    c1_cases = [
        abs(by[(h, "circle_box", t)] / by[(h, "circle_cyl", t)] - 1) <= 0.10
        for h in HOSTS
        for t in ("rm020", "rm030")
    ]
    c1 = all(c1_cases)
    counts = {s: keeps(rows_, s) for s in SHAPES}
    lost = [s for s in ROUNDED if counts[s] < 3]
    if not (s0 and c1):
        s1 = "not decided"
        s2 = "not decided"
    else:
        s1 = "supported" if not lost else "partial" if len(lost) == 1 else "refuted"
        s2 = "keeps the lens" if counts["ell4"] >= 3 else "loses the lens"
    return {
        "S0": {"slab_below_1": slab_below, "passes": s0},
        "C1": {"within_10pct": sum(c1_cases), "passes": c1},
        "keeps_of_4": counts,
        "S1": s1,
        "S1_lost": lost,
        "S2_ell4": s2,
    }


def report() -> None:
    rows_ = [r for h in HOSTS for s in SHAPES for r in read_shape(h, s)]
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    with TABLE.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_[0]))
        w.writeheader()
        w.writerows(rows_)
    for r in rows_:
        print(
            f"{r['host']:9s} {r['shape']:10s} {r['target']} base/top {r['base_over_top']:5.2f}"
            f"  base err {r['base_err_periods']:+.2f} T  top vs void "
            f"{r['top_corr_with_void_sign']:+d}"
        )
    v = decide(rows_)
    VERDICT.write_text(json.dumps(v, indent=2))
    print(json.dumps(v, indent=2))
    print(f"wrote {TABLE} and {VERDICT}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=("write", "simulate", "report"))
    a = ap.parse_args()
    if a.cmd == "write":
        print(f"{len(write_models())} model files in {WORK}")
    elif a.cmd == "simulate":
        simulate()
    else:
        report()


if __name__ == "__main__":
    main()
