"""Audit the YOLO label boxes against where the target's energy actually is.

Why: ``bbox_yolo`` places the box from geometry (centre depth, host velocity), not from the
data. It ignores the source wavelet's delay, the top-of-target being a radius shallower than
the centre, and the late base echo of a high-eps target (slow inside, and lens-focused). If the
box catches less of an r < 0 target's energy than of its r > 0 mirror, IoU-based metrics would
punish bone for its geometry, not its polarity, which would confound H1.

For each cell that has its null (r = 0) model merged, the scattered field is target minus
null. Reported per model: the fraction of scattered energy inside the label box, and the
smallest box (in the same units) that holds 90% of it. Output: a CSV and a figure by r.

    python -m src.data.audit_label_boxes --raw-dir data/processed/synthetic/a1_full
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.config import RESULTS_DIR
from src.data.process_gprmax_output import bbox_yolo, merged_bscan_path, read_merged_bscan


def box_pixels(box, n_samples: int, n_traces: int) -> tuple[int, int, int, int]:
    """YOLO (cls, cx, cy, w, h) -> (row0, row1, col0, col1), clipped, end-exclusive."""
    _, cx, cy, w, h = box
    r0 = int(np.floor((cy - h / 2) * n_samples))
    r1 = int(np.ceil((cy + h / 2) * n_samples))
    c0 = int(np.floor((cx - w / 2) * n_traces))
    c1 = int(np.ceil((cx + w / 2) * n_traces))
    return max(r0, 0), min(r1, n_samples), max(c0, 0), min(c1, n_traces)


def energy_in_box(scat: np.ndarray, rows: tuple[int, int, int, int]) -> float:
    e = scat**2
    tot = e.sum()
    r0, r1, c0, c1 = rows
    return float(e[r0:r1, c0:c1].sum() / tot) if tot > 0 else float("nan")


def extent_90(scat: np.ndarray, q: float = 0.90) -> tuple[int, int]:
    """Time rows holding the central q of scattered energy (by cumulative energy over time)."""
    prof = (scat**2).sum(axis=1)
    c = np.cumsum(prof) / prof.sum()
    lo = int(np.searchsorted(c, (1 - q) / 2))
    hi = int(np.searchsorted(c, 1 - (1 - q) / 2))
    return lo, hi


def audit(raw_dir: Path, labels: str = "geometry") -> list[dict]:
    rows = list(csv.DictReader((raw_dir / "manifest.csv").open()))
    cells: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        cells[r["scene_id"]][r["target_type"]] = r
    out = []
    for cid, by_t in sorted(cells.items()):
        nrow = by_t.get("null")
        if nrow is None:
            continue
        np_ = merged_bscan_path(raw_dir, Path(nrow["in_file"]).stem)
        if not np_.exists():
            continue
        null, dt = read_merged_bscan(np_)
        for ttype, r in by_t.items():
            if ttype == "null":
                continue
            p = merged_bscan_path(raw_dir, Path(r["in_file"]).stem)
            if not p.exists():
                continue
            b, _ = read_merged_bscan(p)
            scat = b - null
            box = bbox_yolo(r, n_samples=b.shape[0], dt_s=dt, labels=labels)
            px = box_pixels(box, *b.shape)
            lo, hi = extent_90(scat)
            out.append(
                {
                    "scene_id": cid,
                    "target_type": ttype,
                    "r": float(r["r_target"]),
                    "host": r["host_name"],
                    "freq_mhz": float(r["freq_mhz"]),
                    "depth_m": float(r["depth_m"]),
                    "radius_m": float(r["radius_m"]),
                    "frac_energy_in_box": round(energy_in_box(scat, px), 4),
                    "box_t0_ns": round(px[0] * dt * 1e9, 3),
                    "box_t1_ns": round(px[1] * dt * 1e9, 3),
                    "e90_t0_ns": round(lo * dt * 1e9, 3),
                    "e90_t1_ns": round(hi * dt * 1e9, 3),
                }
            )
    return out


def plot(rows: list[dict], out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for host, color in (("dry_sand", "tab:orange"), ("limestone", "tab:blue")):
        for f, mk in ((800.0, "o"), (400.0, "s")):
            sel = [
                r
                for r in rows
                if r["host"] == host and r["freq_mhz"] == f and r["target_type"] != "void"
            ]
            if not sel:
                continue
            x = [r["r"] for r in sel]
            axes[0].scatter(
                x,
                [r["frac_energy_in_box"] for r in sel],
                c=color,
                marker=mk,
                s=18,
                alpha=0.7,
                label=f"{host} {f:.0f} MHz",
            )
            axes[1].scatter(
                x,
                [r["e90_t1_ns"] - r["box_t1_ns"] for r in sel],
                c=color,
                marker=mk,
                s=18,
                alpha=0.7,
            )
    axes[0].set_ylabel("fraction of scattered energy inside label box")
    axes[1].set_ylabel("late edge of 90% energy minus box bottom (ns)")
    axes[1].axhline(0, color="k", lw=0.6)
    for ax in axes:
        ax.axvline(0, color="k", lw=0.6, ls=":")
        ax.set_xlabel("signed r")
    axes[0].legend(fontsize=8)
    fig.suptitle("Label box audit: does the geometric box hold the target's energy?")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--raw-dir", type=Path, required=True)
    p.add_argument("--tag", default="a1_full")
    p.add_argument("--labels", choices=("geometry", "physics"), default="geometry")
    a = p.parse_args()
    rows = audit(a.raw_dir, a.labels)
    if not rows:
        print("no cell has its null merged yet")
        return
    tab = RESULTS_DIR / "tables" / f"label_box_audit_{a.tag}.csv"
    with tab.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    plot(rows, RESULTS_DIR / "figures" / f"label_box_audit_{a.tag}.png")
    by = defaultdict(list)
    for r in rows:
        by[(r["freq_mhz"], np.sign(r["r"]) if r["target_type"] != "void" else 2)].append(
            r["frac_energy_in_box"]
        )
    for k, v in sorted(by.items()):
        side = {1.0: "r>0", -1.0: "r<0", 2: "void"}[k[1]]
        stats = f"median {np.median(v):.3f}, min {min(v):.3f}, n {len(v)}"
        print(f"{k[0]:.0f} MHz {side:5s}: in-box energy {stats}")
    print(f"wrote {tab}")


if __name__ == "__main__":
    main()
