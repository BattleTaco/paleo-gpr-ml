"""Turn gprMax B-scan output into images plus YOLO labels.

Pipeline position
-----------------
After I run the controlled models from generate_gprmax_models.py through gprMax on the CUDA
box and merge the per-trace outputs, each scene gives one merged HDF5 B-scan. This script
reads those, makes a grayscale image in the same spirit as my real data, and writes a YOLO
label box around the target. The box comes from the known geometry in the manifest, not from
guessing, since this is synthetic data and I placed the target myself.

Null scenes get an empty label (YOLO convention for a background image with no object).

What this does and does not assume
----------------------------------
- It reads the field component Ez, because my source is a z-directed hertzian dipole (2D TMz).
- The B-scan is (n_samples, n_traces): rows are time/depth, columns are antenna positions.
- The bounding box is an approximation of the hyperbola: centered on the apex (antenna over the
  target) and opened out to roughly one target-depth of offset on each side. That is enough to
  localize the anomaly for a detector. It can be tightened later if needed.

The HDF5 read path runs on the CUDA box against real gprMax output. The image and box math are
pure functions and are unit-tested here on synthetic arrays.

Run (on the machine that has the merged .out files):
    python -m src.data.process_gprmax_output \
        --manifest data/processed/synthetic/controlled/manifest.csv \
        --raw-dir  data/processed/synthetic/controlled \
        --out-dir  data/processed/synthetic/images
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from src.config import PROCESSED_DATA_DIR
from src.data.forward_model_1d import C_M_PER_NS

# Single detection class. The target type (void / bone / anti_bone) is the experimental
# domain, not a class the detector predicts. A detector is trained to find "anomaly".
ANOMALY_CLASS_ID = 0


def time_gain(bscan: np.ndarray, power: float = 2.0) -> np.ndarray:
    """Apply a simple time gain so deeper (later) reflections are visible.

    GPR amplitude falls off fast with depth, so without a gain the shallow direct wave
    dominates and the target is invisible. I scale each sample by (t_index ** power),
    normalized, which is a cheap stand-in for the usual AGC/SEC gain.
    """
    n = bscan.shape[0]
    gain = (np.arange(n, dtype=float) / max(n - 1, 1)) ** power
    return bscan * gain[:, None]


def to_uint8_image(bscan: np.ndarray, clip_percentile: float = 99.0) -> np.ndarray:
    """Normalize a B-scan to a uint8 grayscale image.

    Clips at a high percentile so a few hot samples do not crush the contrast, then maps to
    0-255. Returns an array shaped like the input (n_samples, n_traces).
    """
    x = bscan.astype(float)
    hi = np.percentile(np.abs(x), clip_percentile)
    if hi <= 0:
        return np.zeros(x.shape, dtype=np.uint8)
    x = np.clip(x / hi, -1.0, 1.0)
    x = (x + 1.0) / 2.0  # [-1,1] -> [0,1]
    return (x * 255.0).astype(np.uint8)


def to_envelope_image(bscan: np.ndarray, clip_percentile: float = 99.0) -> np.ndarray:
    """Sign-free image: the instantaneous amplitude |hilbert| down each trace, 0-255.

    For amendment A5 (experiment_03): the same B-scan with reflection sign removed. The Hilbert
    transform is zero-padded so energy cut off at the end of the record does not wrap to t = 0
    (the D4 bug). Same clipping rule as ``to_uint8_image``; 0 = no energy.
    """
    from scipy.signal import hilbert

    n = bscan.shape[0]
    env = np.abs(hilbert(bscan.astype(float), N=2 * n, axis=0))[:n]
    hi = np.percentile(env, clip_percentile)
    if hi <= 0:
        return np.zeros(env.shape, dtype=np.uint8)
    return (np.clip(env / hi, 0.0, 1.0) * 255.0).astype(np.uint8)


def _host_velocity_m_per_ns(host_eps: float) -> float:
    return C_M_PER_NS / np.sqrt(host_eps)


LABEL_MODES = ("geometry", "physics")


def bbox_yolo(
    row: dict, n_samples: int, dt_s: float, labels: str = "geometry"
) -> tuple[int, float, float, float, float] | None:
    """Compute a YOLO box (class, cx, cy, w, h), normalized to [0,1], from a manifest row.

    Returns None for the null target (no object). The box is centered on the hyperbola apex
    and opened to about one target-depth of offset on each side.

    *labels*: "geometry" (A3, the default) puts the target base at the host velocity, so every
    r in a cell gets the same box. "physics" (A6) puts it at the base echo through the target
    itself, 2 x 2R x sqrt(eps_target) / c after the top echo, checked against every 800 MHz cell
    (``scripts/check_base_echo_model.py``).
    """
    if labels not in LABEL_MODES:
        raise ValueError(f"labels must be one of {LABEL_MODES}, got {labels!r}")
    if row["target_type"] == "null":
        return None

    depth = float(row["depth_m"])  # to the target centre
    radius = float(row.get("radius_m", 0.0))
    host_eps = float(row["host_eps"])
    freq_hz = float(row["freq_mhz"]) * 1e6
    step = float(row["trace_step_m"])
    n_traces = int(row["n_traces"])
    target_x = float(row["target_x_m"])
    src_x0 = float(row["src_x0_m"])
    rx_x0 = float(row["rx_x0_m"])

    v = _host_velocity_m_per_ns(host_eps)  # m/ns
    dt_ns = dt_s * 1e9
    # gprMax's Ricker peaks at chi = sqrt(2) / f (waveforms.py). Without this the box sat a
    # whole wavelet ahead of the data (label box audit, note 15, 2026-12-04).
    t0_ns = np.sqrt(2.0) / freq_hz * 1e9
    period_ns = 1e9 / freq_hz
    half_sep = (rx_x0 - src_x0) / 2.0
    top = max(depth - radius, 1e-3)

    def twt_ns(z: float, off: float) -> float:
        """Bistatic two-way time to a point at depth z, horizontal offset off from the midpoint."""
        return (np.hypot(z, off - half_sep) + np.hypot(z, off + half_sep)) / v

    # Apex: antenna midpoint over the target.
    mid_start = (src_x0 + rx_x0) / 2.0
    apex_trace = (target_x - mid_start) / step

    # Open the box to ~one depth of offset on each side (hyperbola limbs).
    half_off_m = depth
    half_traces = max(half_off_m / step, 3.0)
    # Geometry only, never the target's eps, so every value of a sweep cell gets the same box:
    # from one period before the top echo's peak down to one and a half periods after the later
    # of (limb at that offset, the target's base at host velocity).
    t_top = twt_ns(top, 0.0) + t0_ns - period_ns
    if labels == "physics":
        through = 4.0 * radius * np.sqrt(float(row["eps_target"])) / C_M_PER_NS
        t_base = twt_ns(top, 0.0) + through
    else:
        t_base = twt_ns(depth + radius, 0.0)
    t_bottom = max(twt_ns(top, half_off_m), t_base) + t0_ns + 1.5 * period_ns

    x_left = apex_trace - half_traces
    x_right = apex_trace + half_traces
    y_top = t_top / dt_ns
    y_bottom = t_bottom / dt_ns

    cx = (x_left + x_right) / 2.0 / n_traces
    cy = (y_top + y_bottom) / 2.0 / n_samples
    w = (x_right - x_left) / n_traces
    h = (y_bottom - y_top) / n_samples

    # Clamp to the image.
    cx = float(np.clip(cx, 0.0, 1.0))
    cy = float(np.clip(cy, 0.0, 1.0))
    w = float(np.clip(w, 0.0, 1.0))
    h = float(np.clip(h, 0.0, 1.0))
    return (ANOMALY_CLASS_ID, cx, cy, w, h)


def apex_point(row: dict, n_samples: int, dt_s: float) -> tuple[float, float] | None:
    """Normalized (x, y) of the target's apex: the top echo's peak at the apex trace.

    Geometry only, like ``bbox_yolo``: bistatic path to the target top plus gprMax's Ricker delay
    sqrt(2)/f. None for null. Used by the column-hit metric (amendment A4), which doesn't care how
    tall a predicted box is, only whether it sits on the target.
    """
    if row["target_type"] == "null":
        return None
    depth = float(row["depth_m"])
    radius = float(row.get("radius_m", 0.0))
    v = _host_velocity_m_per_ns(float(row["host_eps"]))
    half_sep = (float(row["rx_x0_m"]) - float(row["src_x0_m"])) / 2.0
    top = max(depth - radius, 1e-3)
    t_ns = 2.0 * np.hypot(top, half_sep) / v + np.sqrt(2.0) / (float(row["freq_mhz"]) * 1e6) * 1e9
    mid_start = (float(row["src_x0_m"]) + float(row["rx_x0_m"])) / 2.0
    apex_trace = (float(row["target_x_m"]) - mid_start) / float(row["trace_step_m"])
    return (
        float(np.clip(apex_trace / int(row["n_traces"]), 0, 1)),
        float(np.clip(t_ns / (dt_s * 1e9) / n_samples, 0, 1)),
    )


def read_merged_bscan(path: Path, component: str = "Ez") -> tuple[np.ndarray, float]:
    """Read a merged gprMax HDF5 B-scan. Returns (bscan (n_samples, n_traces), dt seconds).

    Only imported h5py here so the rest of the module imports without it.
    """
    import h5py

    with h5py.File(path, "r") as f:
        dt = float(f.attrs["dt"])
        data = f["rxs"]["rx1"][component][()]
    return np.asarray(data, dtype=float), dt


def merged_bscan_path(raw_dir: Path, stem: str) -> Path:
    """Where the merged B-scan for *stem* lives.

    gprMax 4 writes HDF5 with a ``.h5`` extension (run_gprmax_models.py merges to
    ``<stem>_merged.h5``). gprMax 3 used ``.out``. Same layout inside, so I accept either and
    prefer the v4 name.
    """
    h5 = raw_dir / f"{stem}_merged.h5"
    return (
        h5
        if h5.exists() or not (raw_dir / f"{stem}_merged.out").exists()
        else (raw_dir / f"{stem}_merged.out")
    )


def process_manifest(
    manifest_path: Path,
    raw_dir: Path,
    out_dir: Path,
    image_size: int = 416,
    representation: str = "signed",
    labels: str = "geometry",
) -> Path:
    """Convert every merged .out referenced by the manifest into an image + YOLO label.

    Output layout (organized by target type so the experiment can pick domains per condition):
        out_dir/<target_type>/images/<stem>.png
        out_dir/<target_type>/labels/<stem>.txt
        out_dir/processed_manifest.csv
    """
    from PIL import Image

    rows = list(csv.DictReader(manifest_path.open()))
    processed = []
    for row in rows:
        stem = Path(row["in_file"]).stem
        merged = merged_bscan_path(raw_dir, stem)
        if not merged.exists():
            print(f"[skip] missing {merged.name} (run gprMax + merge first)")
            continue

        bscan, dt = read_merged_bscan(merged)
        to_img = to_envelope_image if representation == "envelope" else to_uint8_image
        img = to_img(time_gain(bscan))
        pil = Image.fromarray(img).resize((image_size, image_size), Image.Resampling.BILINEAR)

        ttype = row["target_type"]
        img_dir = out_dir / ttype / "images"
        lbl_dir = out_dir / ttype / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        pil.save(img_dir / f"{stem}.png")
        box = bbox_yolo(row, n_samples=bscan.shape[0], dt_s=dt, labels=labels)
        apex = apex_point(row, n_samples=bscan.shape[0], dt_s=dt)
        label_path = lbl_dir / f"{stem}.txt"
        if box is None:
            label_path.write_text("")  # background image
        else:
            cls, cx, cy, w, h = box
            label_path.write_text(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")

        processed.append(
            {
                "scene_id": row["scene_id"],
                "target_type": ttype,
                "image": str((img_dir / f"{stem}.png").relative_to(out_dir)),
                "label": str(label_path.relative_to(out_dir)),
                "has_target": box is not None,
                # Apex point for the column-hit metric (A4), normalized; empty for null.
                "apex_x": "" if apex is None else round(apex[0], 6),
                "apex_y": "" if apex is None else round(apex[1], 6),
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    pm = out_dir / "processed_manifest.csv"
    if processed:
        with pm.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(processed[0].keys()))
            writer.writeheader()
            writer.writerows(processed)
    print(f"[process_gprmax_output] processed {len(processed)} scenes -> {out_dir}")
    return pm


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Convert gprMax B-scans to images + YOLO labels.")
    base = PROCESSED_DATA_DIR / "synthetic" / "controlled"
    p.add_argument("--manifest", type=Path, default=base / "manifest.csv")
    p.add_argument("--raw-dir", type=Path, default=base)
    p.add_argument("--out-dir", type=Path, default=PROCESSED_DATA_DIR / "synthetic" / "images")
    p.add_argument("--image-size", type=int, default=416)
    p.add_argument(
        "--representation",
        choices=("signed", "envelope"),
        default="signed",
        help="signed amplitude map (default) or sign-free envelope (amendment A5)",
    )
    p.add_argument(
        "--labels",
        choices=LABEL_MODES,
        default="geometry",
        help="label box rule: geometry (A3, default) or physics (A6, target-velocity base echo)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    process_manifest(
        args.manifest,
        args.raw_dir,
        args.out_dir,
        args.image_size,
        args.representation,
        args.labels,
    )


if __name__ == "__main__":
    main()
