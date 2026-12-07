"""A13: a real fossil bone in 3D under the A7 antennas (experiment_03, amendment A13).

USNM V18254, a mosasaur vertebra scanned by the Smithsonian (CC0), voxelised at 1 mm, laid flat by
its principal axes, filled with the A1 target permittivities and read with the A7 part 1 rules.

    python -m src.data.real_bone_check check      # voxel volume against mesh volume
    python -m src.data.real_bone_check ascan      # the 26 registered A-scans
    python -m src.data.real_bone_check report     # results/tables/a13_real_bone.csv, B1
    python -m src.data.real_bone_check bscan      # pictures, reported only
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from src.config import PROCESSED_DATA_DIR, RAW_DATA_DIR, RESULTS_DIR
from src.data.antenna_check import AIR, GROUND, antenna_objects, offsets, read_trace
from src.data.forward_model_1d import C_M_PER_NS
from src.data.generate_gprmax_models import eps_for_reflection
from src.models.antenna_readout import envelope, first_peak, peak_freq_hz, window_max

MESH = RAW_DATA_DIR / "fossil_meshes" / "usnm_v18254"
WORK = PROCESSED_DATA_DIR / "synthetic" / "a13_real_bone"
TABLE = RESULTS_DIR / "tables" / "a13_real_bone.csv"
VERDICT = RESULTS_DIR / "tables" / "a13_real_bone.json"

DL = 0.001
TOP_DEPTH = 0.13  # A7's top depth
TOP_PATCH = 0.01  # the top is the highest bone cell within this of the line under the antenna
EDGE = 0.10  # host between the bone's extent and the domain edge, m
MIN_HALF = 0.15  # never closer than A7's margin from the antenna to the edge
T_WINDOW_S = 12e-9
HOSTS = {"dry_sand": 4.0, "limestone": 8.4}
TARGETS = {"void": None, "rm020": -0.20, "rm030": -0.30}
ORIENTATIONS = ("along", "across")
KINDS = ("gssi1500", "dipole1500")
RAY_JITTER = (1.234567e-7, 7.654321e-8)  # keeps column rays off mesh edges and vertices


def eps_target(host_eps: float, target: str) -> float:
    r = TARGETS[target]
    return 1.0 if r is None else round(eps_for_reflection(host_eps, r), 4)


# ---------------------------------------------------------------------------------------------
# Mesh and voxels
# ---------------------------------------------------------------------------------------------


@lru_cache(maxsize=1)
def load_mesh() -> tuple[np.ndarray, np.ndarray]:
    npz = MESH / "mesh.npz"
    if npz.exists():
        d = np.load(npz)
        return d["V"], d["F"]
    verts, faces = [], []
    with (MESH / "mesh.obj").open() as fh:
        for line in fh:
            if line.startswith("v "):
                verts.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                faces.append([int(t.split("/")[0]) - 1 for t in line.split()[1:4]])
    v, f = np.array(verts), np.array(faces)
    np.savez(npz, V=v, F=f)
    return v, f


def mesh_volume(v: np.ndarray, f: np.ndarray) -> float:
    return float(abs(np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum()) / 6)


def voxelise(v: np.ndarray, f: np.ndarray, dl: float = DL) -> tuple[np.ndarray, np.ndarray]:
    """Cells (on a grid with corners at multiples of dl) whose centres are inside the mesh.

    Returns (mask[nx, ny, nz], origin) with origin the corner of cell (0, 0, 0). Ray parity along z
    through each column centre.
    """
    lo = np.floor(v.min(0) / dl) * dl - dl
    hi = np.ceil(v.max(0) / dl) * dl + dl
    n = np.round((hi - lo) / dl).astype(int)
    tri = v[f]  # (m, 3, 3)
    cx = lambda x: (x - lo[0]) / dl - 0.5  # noqa: E731  column index coordinate
    cy = lambda y: (y - lo[1]) / dl - 0.5  # noqa: E731
    i0 = np.ceil(cx(tri[:, :, 0].min(1))).astype(int)
    i1 = np.floor(cx(tri[:, :, 0].max(1))).astype(int)
    j0 = np.ceil(cy(tri[:, :, 1].min(1))).astype(int)
    j1 = np.floor(cy(tri[:, :, 1].max(1))).astype(int)
    ni, nj = np.maximum(i1 - i0 + 1, 0), np.maximum(j1 - j0 + 1, 0)
    cnt = ni * nj
    t_idx = np.repeat(np.arange(len(f)), cnt)
    k = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    ii = i0[t_idx] + k % ni[t_idx]
    jj = j0[t_idx] + k // ni[t_idx]
    px = lo[0] + (ii + 0.5) * dl + RAY_JITTER[0]
    py = lo[1] + (jj + 0.5) * dl + RAY_JITTER[1]
    a, b, c = tri[t_idx, 0], tri[t_idx, 1], tri[t_idx, 2]
    d = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    ok = np.abs(d) > 1e-18
    w1 = ((b[:, 1] - c[:, 1]) * (px - c[:, 0]) + (c[:, 0] - b[:, 0]) * (py - c[:, 1])) / np.where(
        ok, d, 1
    )
    w2 = ((c[:, 1] - a[:, 1]) * (px - c[:, 0]) + (a[:, 0] - c[:, 0]) * (py - c[:, 1])) / np.where(
        ok, d, 1
    )
    w3 = 1 - w1 - w2
    hit = ok & (w1 >= 0) & (w2 >= 0) & (w3 >= 0)
    z = w1 * a[:, 2] + w2 * b[:, 2] + w3 * c[:, 2]
    ii, jj, z = ii[hit], jj[hit], z[hit]
    mask = np.zeros(n, dtype=bool)
    zc = lo[2] + (np.arange(n[2]) + 0.5) * dl
    order = np.lexsort((z, jj, ii))
    ii, jj, z = ii[order], jj[order], z[order]
    starts = np.flatnonzero(np.r_[True, (np.diff(ii) != 0) | (np.diff(jj) != 0)])
    ends = np.r_[starts[1:], len(z)]
    for s, e in zip(starts, ends, strict=True):
        zs = z[s:e]
        if zs.size % 2:  # a grazing ray; skip the column rather than guess
            continue
        col = np.zeros(n[2], dtype=bool)
        for z_in, z_out in zip(zs[0::2], zs[1::2], strict=True):
            col |= (zc > z_in) & (zc < z_out)
        mask[ii[s], jj[s]] = col
    return mask, lo


def principal_rotation(v: np.ndarray, f: np.ndarray, orientation: str) -> np.ndarray:
    """Rotation taking mesh coordinates to model coordinates (x profile, y across, z up)."""
    mask, lo = voxelise(v, f)
    pts = lo + (np.argwhere(mask) + 0.5) * DL
    w, vec = np.linalg.eigh(np.cov((pts - pts.mean(0)).T))  # ascending variance
    vec = vec * np.sign(vec[np.argmax(np.abs(vec), axis=0), np.arange(3)])
    small, mid, large = vec[:, 0], vec[:, 1], vec[:, 2]
    rows = {"along": (mid, large, small), "across": (large, mid, small)}[orientation]
    rot = np.stack(rows)
    if np.linalg.det(rot) < 0:  # keep it a rotation, not a mirror
        rot[0] = -rot[0]
    return rot


@dataclass(frozen=True)
class Placed:
    orientation: str
    mask: np.ndarray  # bone cells in the domain grid, [nx, ny, nz]
    x_mid: float
    y_mid: float
    domain: tuple[float, float, float]
    d_top: float
    h_bone: float
    h_gap: float


@lru_cache(maxsize=4)
def place(orientation: str, x_off: float = 0.0) -> Placed:
    """Voxelise the rotated bone and put it in its domain; antenna midpoint at x_mid + x_off."""
    v, f = load_mesh()
    rot = principal_rotation(v, f, orientation)
    mask, lo = voxelise(v @ rot.T, f)
    idx = np.argwhere(mask)
    cen = idx[:, :2].mean(0)  # x-y centroid in cell units
    ext = np.array(mask.shape[:2]) * DL
    half_x = max(MIN_HALF, ext[0] / 2 + EDGE)
    half_y = max(MIN_HALF, ext[1] / 2 + EDGE)
    x_len = 2 * half_x + abs(x_off)
    y_len = 2 * half_y
    z_len = GROUND + AIR
    # Bone centroid sits at x_c in the domain; the antenna is x_off from it.
    x_c = half_x + max(0.0, -x_off)
    shape = np.round(np.array([x_len, y_len, z_len]) / DL).astype(int)
    # Top rule: highest bone cell within TOP_PATCH of the centroid's vertical line.
    near = np.hypot(idx[:, 0] + 0.5 - cen[0], idx[:, 1] + 0.5 - cen[1]) * DL <= TOP_PATCH
    k_top = idx[near, 2].max()
    surface_k = int(round(GROUND / DL))
    top_k = surface_k - int(round(TOP_DEPTH / DL))  # index of the first cell above the top
    shift = np.array(
        [
            int(round(x_c / DL - cen[0])),
            int(round(half_y / DL - cen[1])),
            top_k - 1 - k_top,
        ]
    )
    dom = np.zeros(shape, dtype=bool)
    tgt = idx + shift
    if (tgt < 0).any() or (tgt >= shape).any():
        raise ValueError("bone does not fit in the domain")
    dom[tgt[:, 0], tgt[:, 1], tgt[:, 2]] = True
    x_mid = (cen[0] + shift[0]) * DL + x_off
    y_mid = (cen[1] + shift[1]) * DL
    col = dom[int(np.floor(x_mid / DL - x_off / DL)), int(np.floor(y_mid / DL))]
    ks = np.flatnonzero(col)
    h_bone = ks.size * DL
    h_gap = (ks.max() - ks.min() + 1) * DL - h_bone
    d_top = GROUND - (ks.max() + 1) * DL
    return Placed(orientation, dom, x_mid, y_mid, (x_len, y_len, z_len), d_top, h_bone, h_gap)


def boxes(mask: np.ndarray) -> list[tuple[tuple[float, ...], tuple[float, ...]]]:
    """Run-length boxes along x for every (y, z) row of the mask."""
    out = []
    padded = np.pad(mask, ((1, 1), (0, 0), (0, 0))).astype(np.int8)
    d = np.diff(padded, axis=0)
    starts = np.argwhere(d == 1)
    stops = np.argwhere(d == -1)
    order_a = np.lexsort((starts[:, 0], starts[:, 2], starts[:, 1]))
    order_b = np.lexsort((stops[:, 0], stops[:, 2], stops[:, 1]))
    for (i0, j, k), (i1, _, _) in zip(starts[order_a], stops[order_b], strict=True):
        out.append(((i0 * DL, j * DL, k * DL), (i1 * DL, (j + 1) * DL, (k + 1) * DL)))
    return out


# ---------------------------------------------------------------------------------------------
# Scenes and runs
# ---------------------------------------------------------------------------------------------


def build_scene(
    host: str,
    target: str,
    orientation: str,
    kind: str,
    title: str,
    x_off: float = 0.0,
    snapshots: bool = False,
):
    import gprMax

    eh = HOSTS[host]
    p = place(orientation, x_off)
    x_len, y_len, z_len = p.domain
    scene = gprMax.Scene()
    for obj in (
        gprMax.Title(name=title),
        gprMax.Domain(p1=(x_len, y_len, z_len)),
        gprMax.Discretisation(p1=(DL, DL, DL)),
        gprMax.TimeWindow(time=T_WINDOW_S),
        gprMax.Material(er=eh, se=0.005, mr=1, sm=0, id="host"),
        gprMax.Box(p1=(0, 0, 0), p2=(x_len, y_len, GROUND), material_id="host"),
    ):
        scene.add(obj)
    if target != "null":
        scene.add(gprMax.Material(er=eps_target(eh, target), se=0, mr=1, sm=0, id="target"))
        for p1, p2 in boxes(p.mask):
            scene.add(gprMax.Box(p1=p1, p2=p2, material_id="target"))
    for obj in antenna_objects(kind, p.x_mid, p.y_mid, GROUND):
        scene.add(obj)
    if snapshots:
        y0 = round(p.y_mid / DL) * DL
        for k, t in enumerate(np.arange(0.05e-9, 9e-9 + 1e-15, 0.05e-9)):
            scene.add(
                gprMax.Snapshot(
                    p1=(0, y0, 0),
                    p2=(x_len, y0 + DL, z_len),
                    dl=(DL, DL, DL),
                    time=float(t),
                    filename=f"s{k:03d}",
                )
            )
    return scene


def run_scene(scene, out: Path) -> float:
    import gprMax

    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    gprMax.run(scenes=[scene], outputfile=out, opencl=[0])
    return time.perf_counter() - t0


def ascan_path(kind: str, host: str, orientation: str, target: str) -> Path:
    o = "none" if target == "null" else orientation
    return WORK / "ascan" / f"{kind}__{host}__{o}__{target}.h5"


def ascan_jobs() -> list[tuple[str, str, str, str]]:
    """Nulls need an orientation only for the domain size, so one per orientation."""
    jobs = []
    for kind in KINDS:
        for host in HOSTS:
            for o in ORIENTATIONS:
                jobs.append((kind, host, o, "null"))
                jobs += [(kind, host, o, t) for t in TARGETS]
    return jobs


def null_path(kind: str, host: str, orientation: str) -> Path:
    return WORK / "ascan" / f"{kind}__{host}__{orientation}__null.h5"


def run_ascans() -> None:
    for kind, host, o, t in ascan_jobs():
        out = null_path(kind, host, o) if t == "null" else ascan_path(kind, host, o, t)
        if out.exists():
            continue
        wall = run_scene(build_scene(host, t, o, kind, out.stem), out)
        print(f"{out.name}: {wall:.1f} s", flush=True)


# ---------------------------------------------------------------------------------------------
# Readout (A7 part 1 rules)
# ---------------------------------------------------------------------------------------------


def read_case(kind: str, host: str, orientation: str) -> list[dict]:
    eh = HOSTS[host]
    p = place(orientation)
    sep = offsets(kind)["sep"]
    null, dt = read_trace(null_path(kind, host, orientation))
    sv = read_trace(ascan_path(kind, host, orientation, "void"))[0] - null
    t_ns = np.arange(sv.size) * dt * 1e9
    t_geo = 2 * np.hypot(p.d_top, sep / 2) * np.sqrt(eh) / C_M_PER_NS
    iv = first_peak(envelope(sv))
    t_ant = t_ns[iv] - t_geo
    period = 1e9 / peak_freq_hz(sv, dt)
    n_win = int(round(period / (dt * 1e9)))
    top_v = sv[max(iv - n_win // 2, 0) : iv + n_win // 2 + 1]
    rows = []
    for t in ("rm020", "rm030"):
        et = eps_target(eh, t)
        s = read_trace(ascan_path(kind, host, orientation, t))[0] - null
        env = envelope(s)
        t_top = t_geo + t_ant
        lens = 2 * (p.h_bone * np.sqrt(et) + p.h_gap * np.sqrt(eh)) / C_M_PER_NS
        t_base = t_top + lens
        a_top, t_top_obs = window_max(env, t_ns, t_top, period / 2)
        a_base, _ = window_max(env, t_ns, t_base, period / 2)
        m = (t_ns >= t_top + lens / 2) & (t_ns <= t_top + 1.5 * lens)
        t_base_obs = float(t_ns[np.flatnonzero(m)[np.argmax(env[m])]])
        it = int(np.argmin(np.abs(t_ns - t_top_obs)))
        top = s[max(it - n_win // 2, 0) : it + n_win // 2 + 1]
        k = min(top.size, top_v.size)
        rows.append(
            {
                "source": kind,
                "host": host,
                "orientation": orientation,
                "target": t,
                "eps_target": et,
                "d_top_m": round(p.d_top, 4),
                "h_bone_m": round(p.h_bone, 4),
                "h_gap_m": round(p.h_gap, 4),
                "t_ant_ns": round(float(t_ant), 3),
                "period_ns": round(period, 3),
                "t_base_pred_ns": round(float(t_base), 3),
                "base_err_periods": round((t_base_obs - t_base) / period, 3),
                "base_over_top": round(a_base / a_top, 3),
                "top_corr_with_void_sign": int(np.sign(np.dot(top[:k], top_v[:k]))),
            }
        )
    return rows


def decide(rows: list[dict]) -> dict:
    g = [r for r in rows if r["source"] == "gssi1500"]
    n = sum(r["base_over_top"] > 1 for r in g)
    read = "holds" if n >= 7 else "fails" if n <= 4 else "partial"
    dip = sum(r["base_over_top"] > 1 for r in rows if r["source"] == "dipole1500")
    return {
        "B1": {"gssi_cases": len(g), "base_over_top_gt_1": n, "reading": read},
        "dipole_reported": {"base_over_top_gt_1": dip},
    }


def report() -> None:
    rows = [r for k in KINDS for h in HOSTS for o in ORIENTATIONS for r in read_case(k, h, o)]
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    with TABLE.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(
            f"{r['source']:10s} {r['host']:9s} {r['orientation']:6s} {r['target']} "
            f"base/top {r['base_over_top']:5.2f} base err {r['base_err_periods']:+.2f} T "
            f"top vs void {r['top_corr_with_void_sign']:+d}"
        )
    v = decide(rows)
    VERDICT.write_text(json.dumps(v, indent=2))
    print(json.dumps(v, indent=2))


def check() -> dict:
    v, f = load_mesh()
    mask, _ = voxelise(v, f)
    vm, vv = mesh_volume(v, f), mask.sum() * DL**3
    out = {
        "mesh_cm3": round(vm * 1e6, 2),
        "voxel_cm3": round(vv * 1e6, 2),
        "rel_diff": round(vv / vm - 1, 4),
        "passes": bool(abs(vv / vm - 1) <= 0.02),
    }
    for o in ORIENTATIONS:
        p = place(o)
        out[o] = {
            "domain_m": [round(x, 3) for x in p.domain],
            "d_top_m": round(p.d_top, 4),
            "h_bone_m": round(p.h_bone, 4),
            "h_gap_m": round(p.h_gap, 4),
            "voxels": int(p.mask.sum()),
            "boxes": len(boxes(p.mask)),
        }
    return out


# ---------------------------------------------------------------------------------------------
# Pictures (reported only)
# ---------------------------------------------------------------------------------------------

BSCAN_TRACES, BSCAN_STEP = 32, 0.012


def run_pictures() -> None:
    for t in ("null", "void", "rm030"):
        d = WORK / "movie" / t
        out = d / f"{t}.h5"
        if not out.exists():
            run_scene(build_scene("limestone", t, "along", "dipole1500", t, snapshots=True), out)
            print(f"movie {t} done", flush=True)
    offs = (np.arange(BSCAN_TRACES) - (BSCAN_TRACES - 1) / 2) * BSCAN_STEP
    for t in ("null", "void", "rm030"):
        d = WORK / "bscan" / t
        d.mkdir(parents=True, exist_ok=True)
        (d / "positions.json").write_text(json.dumps({"x_off": offs.tolist()}))
        for i, x in enumerate(offs):
            out = d / f"t{i:03d}.h5"
            if not out.exists():
                place.cache_clear()
                run_scene(
                    build_scene("limestone", t, "along", "gssi1500", out.stem, x_off=float(x)), out
                )
        print(f"bscan {t} done", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=("check", "ascan", "report", "bscan"))
    a = ap.parse_args()
    if a.cmd == "check":
        print(json.dumps(check(), indent=2))
    elif a.cmd == "ascan":
        run_ascans()
    elif a.cmd == "report":
        report()
    else:
        run_pictures()


if __name__ == "__main__":
    main()
