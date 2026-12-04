"""Run the controlled gprMax models and merge each one into a single B-scan file.

Pipeline position
-----------------
generate_gprmax_models.py writes the .in files and a manifest. This script runs them through
gprMax (one B-scan per model, ``-n n_traces``), merges the per-trace A-scans into one
``<stem>_merged.h5``, deletes the per-trace files, and logs how long every B-scan took. The
merged files are what process_gprmax_output.py reads.

Backends
--------
- ``cpu``     OpenMP solver. Several models run at once, each with a few threads.
- ``opencl``  GPU solver through pyopencl. This is how I get the 5090 working on Windows without
              the CUDA toolkit and MSVC that pycuda needs (see docs/notes/15_gprmax_on_5090.md).
- ``cuda``    GPU solver through pycuda, for a machine where pycuda builds.

On my 2D pilot grid (250 x 170 cells) the CPU is faster than the GPU, because each FDTD step is
so small that kernel launch overhead dominates. The GPU pays off once the grid is big (3D, finer
dx, larger domains). Note 15 has the numbers.

Run
---
    python -m src.data.run_gprmax_models --backend cpu --workers 6 --threads 4
    python -m src.data.run_gprmax_models --backend opencl --only dry_sand_d010_f0800 \
        --out-dir data/processed/synthetic/controlled_gpu
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from src.config import PROCESSED_DATA_DIR

BACKEND_FLAGS = {"cpu": [], "opencl": ["-opencl"], "cuda": ["-gpu"]}
LOG_FIELDS = ["stem", "backend", "threads", "n_traces", "wall_s", "s_per_trace", "returncode"]


def run_one(
    row: dict, in_dir: Path, out_dir: Path, backend: str, threads: int, keep_geometry: bool
) -> dict:
    """Run one model as a B-scan, merge its traces, and return a timing record."""
    from gprMax.toolboxes.Utilities.outputfiles_merge import merge_files

    stem = Path(row["in_file"]).stem
    n_traces = int(row["n_traces"])
    src = in_dir / row["in_file"]
    dst = out_dir / row["in_file"]
    text = src.read_text()
    if not keep_geometry:
        # The geometry view gets written once per trace (96 copies of the same file). I keep it
        # only when I want to look at a model in Paraview.
        text = "".join(ln for ln in text.splitlines(True) if not ln.startswith("#geometry_view"))
    dst.write_text(text)

    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    cmd = [sys.executable, "-m", "gprMax", dst.name, "-n", str(n_traces), "--hide-progress-bars"]
    cmd += BACKEND_FLAGS[backend]
    log_path = out_dir / f"{stem}.log"
    t0 = time.perf_counter()
    with log_path.open("w") as log:
        proc = subprocess.run(cmd, cwd=out_dir, env=env, stdout=log, stderr=subprocess.STDOUT)
    wall = time.perf_counter() - t0

    if proc.returncode == 0:
        traces = [out_dir / f"{stem}{i}.h5" for i in range(1, n_traces + 1)]
        merge_files(traces, merged_outputfile=out_dir / f"{stem}_merged.h5", removefiles=True)

    return {
        "stem": stem,
        "backend": backend,
        "threads": threads if backend == "cpu" else 0,
        "n_traces": n_traces,
        "wall_s": round(wall, 2),
        "s_per_trace": round(wall / n_traces, 3),
        "returncode": proc.returncode,
    }


def run_manifest(
    manifest: Path,
    in_dir: Path,
    out_dir: Path,
    backend: str,
    workers: int,
    threads: int,
    only: str | None = None,
    skip_existing: bool = True,
    keep_geometry: bool = False,
) -> Path:
    """Run every model in the manifest (optionally filtered) and append timings to run_log.csv."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(manifest.open()))
    if only:
        rows = [r for r in rows if only in r["in_file"]]
    if skip_existing:
        rows = [r for r in rows if not (out_dir / f"{Path(r['in_file']).stem}_merged.h5").exists()]
    if out_dir.resolve() != in_dir.resolve():
        shutil.copy(manifest, out_dir / "manifest.csv")

    log_csv = out_dir / "run_log.csv"
    new_log = not log_csv.exists()
    t0 = time.perf_counter()
    print(f"[run_gprmax_models] {len(rows)} models, backend={backend}, workers={workers}")
    with log_csv.open("a", newline="") as fh, ThreadPoolExecutor(max_workers=workers) as pool:
        writer = csv.DictWriter(fh, fieldnames=LOG_FIELDS)
        if new_log:
            writer.writeheader()
        futures = [
            pool.submit(run_one, r, in_dir, out_dir, backend, threads, keep_geometry) for r in rows
        ]
        for fut in as_completed(futures):
            rec = fut.result()
            writer.writerow(rec)
            fh.flush()
            status = "ok" if rec["returncode"] == 0 else f"FAILED ({rec['returncode']})"
            print(f"  {rec['stem']}: {rec['wall_s']} s ({rec['s_per_trace']} s/trace) {status}")
    total = time.perf_counter() - t0
    if rows:
        print(f"[run_gprmax_models] done in {total:.1f} s, {total / len(rows):.1f} s per B-scan")
    return log_csv


def parse_args() -> argparse.Namespace:
    base = PROCESSED_DATA_DIR / "synthetic" / "controlled"
    p = argparse.ArgumentParser(description="Run controlled gprMax models and merge B-scans.")
    p.add_argument("--manifest", type=Path, default=base / "manifest.csv")
    p.add_argument("--in-dir", type=Path, default=base, help="where the .in files are")
    p.add_argument("--out-dir", type=Path, default=base, help="where outputs go")
    p.add_argument("--backend", choices=sorted(BACKEND_FLAGS), default="cpu")
    p.add_argument("--workers", type=int, default=1, help="models run at the same time")
    p.add_argument("--threads", type=int, default=4, help="OpenMP threads per CPU model")
    p.add_argument("--only", type=str, default=None, help="substring filter on the .in name")
    p.add_argument("--rerun", action="store_true", help="rerun models that already have output")
    p.add_argument("--keep-geometry", action="store_true", help="keep #geometry_view lines")
    return p.parse_args()


def main() -> None:
    a = parse_args()
    run_manifest(
        a.manifest,
        a.in_dir,
        a.out_dir,
        a.backend,
        a.workers,
        a.threads,
        only=a.only,
        skip_existing=not a.rerun,
        keep_geometry=a.keep_geometry,
    )


if __name__ == "__main__":
    main()
