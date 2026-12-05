"""Antenna-model robustness check (amendment A7): does the lens effect survive a real antenna?

The A1 study uses 2D TMz models with an ideal line source. Here the same cylinder sits under a 3D
model of a commercial antenna from gprMax's toolbox (GSSI 1.5 GHz-like, MALA 1.2 GHz-like), with
a 3D Hertzian dipole at 1.5 GHz as the idealized control. The cylinder runs along y through the
whole domain (infinite, like the 2D one), and the antenna bowties are y-polarized, so the field
along the cylinder axis is the one measured, as with Ez in the 2D runs. Profiles run along x.

Each run writes one trace (``A-scan``) or one trace per antenna position (``B-scan``). The
scattered trace is target minus null at the same position, which removes the antenna's direct
coupling and ringing. Runs use gprMax 4's OpenCL backend on the GPU.

    python -m src.data.antenna_check time                 # one trace, prints wall time
    python -m src.data.antenna_check ascan                # all A-scans (A7 part 1)
    python -m src.data.antenna_check bscan                # B-scans (A7 part 2)
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.config import PROCESSED_DATA_DIR

WORK = PROCESSED_DATA_DIR / "synthetic" / "a7_antenna"
DL = 0.001
AIR = 0.08  # air above the ground, holds the antenna case (<= 0.046 m) plus margin
GROUND = 0.30  # ground thickness under the surface
Y_SPAN = 0.20  # across-profile extent (antenna case is 0.109 m wide)
T_WINDOW_S = 12e-9  # the A1 window, so images share its time scale
MARGIN = 0.15  # domain edge to antenna centre or target axis, m
ANTENNAS = ("gssi1500", "mala1200", "dipole1500")
# Tx/Rx offsets along x from the antenna centre, read off the toolbox objects (see ``offsets``).
DIPOLE_SEP = 0.059  # same Tx/Rx separation as the GSSI-like model


@dataclass(frozen=True)
class Cell:
    """One A1 geometry and target, enough to build the 3D model."""

    host: str
    host_eps: float
    depth: float  # surface to target top, m
    radius: float
    target: str
    eps_target: float | None  # None for the null (no target)

    @property
    def tag(self) -> str:
        return f"{self.host}_d{round(self.depth * 100):03d}_r{round(self.radius * 1000):03d}"


def cells_from_manifest(
    manifest: Path, hosts=("limestone", "dry_sand"), depth=0.13, radius=0.05, targets=None
) -> list[Cell]:
    targets = targets or ("null", "void", "rp020", "rm020", "rm030")
    seen, out = set(), []
    for r in csv.DictReader(manifest.open()):
        key = (r["host_name"], r["target_type"])
        if (
            r["host_name"] in hosts
            and r["target_type"] in targets
            and abs(float(r["depth_m"]) - depth) < 1e-6
            and abs(float(r["radius_m"]) - radius) < 1e-6
            and key not in seen
        ):
            seen.add(key)
            eps = None if r["target_type"] == "null" else float(r["eps_target"])
            out.append(
                Cell(
                    r["host_name"],
                    float(r["host_eps"]),
                    depth,
                    radius,
                    r["target_type"],
                    eps,
                )
            )
    return sorted(out, key=lambda c: (c.host, targets.index(c.target)))


def antenna_objects(kind: str, x_mid: float, y_mid: float, z_surface: float) -> list:
    """Scene objects for the antenna, placed so the Tx/Rx midpoint sits at x_mid."""
    import gprMax

    if kind == "dipole1500":
        return [
            gprMax.Waveform(wave_type="ricker", amp=1, freq=1.5e9, id="ricker"),
            gprMax.HertzianDipole(
                polarisation="y",
                p1=(x_mid - DIPOLE_SEP / 2, y_mid, z_surface + 0.002),
                waveform_id="ricker",
            ),
            gprMax.Rx(p1=(x_mid + DIPOLE_SEP / 2, y_mid, z_surface + 0.002), outputs=["Ey"]),
        ]
    from gprMax.toolboxes.GPRAntennaModels.GSSI import antenna_like_GSSI_1500
    from gprMax.toolboxes.GPRAntennaModels.MALA import antenna_like_MALA_1200

    fn = {"gssi1500": antenna_like_GSSI_1500, "mala1200": antenna_like_MALA_1200}[kind]
    mid0 = offsets(kind)["mid"]
    return fn(x_mid - mid0, y_mid, z_surface, resolution=DL)


def offsets(kind: str) -> dict:
    """Tx and Rx x offsets from the case centre, and their midpoint and separation."""
    if kind == "dipole1500":
        return {"tx": -DIPOLE_SEP / 2, "rx": DIPOLE_SEP / 2, "mid": 0.0, "sep": DIPOLE_SEP}
    from gprMax.toolboxes.GPRAntennaModels.GSSI import antenna_like_GSSI_1500
    from gprMax.toolboxes.GPRAntennaModels.MALA import antenna_like_MALA_1200

    fn = {"gssi1500": antenna_like_GSSI_1500, "mala1200": antenna_like_MALA_1200}[kind]
    tx = rx = None
    for o in fn(0.0, 0.0, 0.0, resolution=DL):
        name = type(o).__name__
        if name == "VoltageSource":
            tx = o.kwargs["p1"][0]
        elif name == "Rx":
            rx = o.kwargs["p1"][0]
    return {"tx": tx, "rx": rx, "mid": (tx + rx) / 2, "sep": abs(rx - tx)}


def build_scene(cell: Cell, kind: str, x_off: float, title: str):
    """3D model with the antenna midpoint ``x_off`` metres from the target axis along x.

    The domain is a moving window: MARGIN either side of the antenna and the target, so a B-scan
    trace far from the apex costs only a little more than one over it.
    """
    import gprMax

    z_surface = GROUND
    x_target = MARGIN + max(0.0, -x_off)
    x_len = 2 * MARGIN + abs(x_off)
    scene = gprMax.Scene()
    for obj in (
        gprMax.Title(name=title),
        gprMax.Domain(p1=(x_len, Y_SPAN, GROUND + AIR)),
        gprMax.Discretisation(p1=(DL, DL, DL)),
        gprMax.TimeWindow(time=T_WINDOW_S),
        gprMax.Material(er=cell.host_eps, se=0.005, mr=1, sm=0, id="host"),
        gprMax.Box(p1=(0, 0, 0), p2=(x_len, Y_SPAN, z_surface), material_id="host"),
    ):
        scene.add(obj)
    if cell.eps_target is not None:
        z_c = z_surface - cell.depth - cell.radius
        scene.add(gprMax.Material(er=cell.eps_target, se=0, mr=1, sm=0, id="target"))
        scene.add(
            gprMax.Cylinder(
                p1=(x_target, 0, z_c),
                p2=(x_target, Y_SPAN, z_c),
                r=cell.radius,
                material_id="target",
            )
        )
    for obj in antenna_objects(kind, x_target + x_off, Y_SPAN / 2, z_surface):
        scene.add(obj)
    return scene


def run_scenes(scenes: list, out: Path) -> float:
    import gprMax

    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    gprMax.run(scenes=scenes, outputfile=out, opencl=[0])
    return time.perf_counter() - t0


def read_trace(path: Path) -> tuple[np.ndarray, float]:
    import h5py

    with h5py.File(path, "r") as f:
        rx = next(iter(f["rxs"].values()))
        return rx["Ey"][:], float(f.attrs["dt"])


def ascan_path(cell: Cell, kind: str) -> Path:
    return WORK / "ascan" / f"{kind}__{cell.tag}__{cell.target}.h5"


def run_ascans(cells: list[Cell], kinds=ANTENNAS) -> None:
    for kind in kinds:
        for cell in cells:
            out = ascan_path(cell, kind)
            if out.exists():
                continue
            wall = run_scenes([build_scene(cell, kind, 0.0, out.stem)], out)
            print(f"{out.name}: {wall:.1f} s", flush=True)


def bscan_dir(cell: Cell, kind: str) -> Path:
    return WORK / "bscan" / f"{kind}__{cell.tag}__{cell.target}"


def bscan_offsets(n_traces: int, step: float) -> np.ndarray:
    """Antenna-midpoint offsets from the target axis, symmetric about the apex."""
    return (np.arange(n_traces) - (n_traces - 1) / 2) * step


def run_bscan(cell: Cell, kind: str, n_traces: int, step: float) -> None:
    """One trace per antenna position; offsets saved in ``positions.json``."""
    d = bscan_dir(cell, kind)
    d.mkdir(parents=True, exist_ok=True)
    offs = bscan_offsets(n_traces, step)
    (d / "positions.json").write_text(json.dumps({"x_off": offs.tolist()}))
    for i, x in enumerate(offs):
        out = d / f"t{i:03d}.h5"
        if not out.exists():
            run_scenes([build_scene(cell, kind, float(x), out.stem)], out)
    print(f"{d.name}: {n_traces} traces done", flush=True)


def read_bscan(cell: Cell, kind: str) -> tuple[np.ndarray, float]:
    d = bscan_dir(cell, kind)
    paths = sorted(d.glob("t*.h5"))
    traces = [read_trace(p) for p in paths]
    return np.stack([t for t, _ in traces], axis=1), traces[0][1]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("mode", choices=("time", "ascan", "bscan", "offsets"))
    p.add_argument(
        "--manifest",
        type=Path,
        default=PROCESSED_DATA_DIR / "synthetic" / "a1_full" / "manifest.csv",
    )
    p.add_argument("--kinds", nargs="+", default=list(ANTENNAS))
    p.add_argument("--hosts", nargs="+", default=["limestone", "dry_sand"])
    p.add_argument("--targets", nargs="+", default=None)
    p.add_argument("--n-traces", type=int, default=32)
    p.add_argument("--step", type=float, default=0.012)
    a = p.parse_args()
    cells = cells_from_manifest(a.manifest, hosts=tuple(a.hosts), targets=a.targets)
    if a.mode == "offsets":
        for k in ANTENNAS:
            print(k, offsets(k))
    elif a.mode == "time":
        cell = next(c for c in cells if c.target == "null")
        out = WORK / "timing" / f"{a.kinds[0]}_null.h5"
        wall = run_scenes([build_scene(cell, a.kinds[0], 0.0, "timing")], out)
        print(f"{a.kinds[0]}: {wall:.1f} s")
    elif a.mode == "ascan":
        run_ascans(cells, a.kinds)
    else:
        for kind in a.kinds:
            for cell in cells:
                run_bscan(cell, kind, a.n_traces, a.step)


if __name__ == "__main__":
    main()
