"""A13 picture: the scanned vertebra as the simulator sees it, buried under the antenna.

The 1 mm voxel model (the exact cells gprMax gets), surfaced with marching cubes, inside a cut-away
block of ground with the antenna footprint on top. Reported only.

    python -m src.visualization.bone_scene_3d   # results/figures/showcase/a13_bone_scene.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.config import RESULTS_DIR
from src.data import real_bone_check as rb

INK, INK2 = "#191919", "#666666"


def render(out: Path, orientation: str = "along", dpi: int = 110) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from skimage.measure import marching_cubes

    p = rb.place(orientation)
    idx = np.argwhere(p.mask)
    lo, hi = idx.min(0) - 2, idx.max(0) + 3
    sub = p.mask[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]].astype(float)
    verts, faces, _, _ = marching_cubes(sub, 0.5, step_size=2)
    verts = (verts + lo + 0.5) * rb.DL * 100  # cm

    fig = plt.figure(figsize=(10, 7.5), dpi=110, facecolor="white")
    ax = fig.add_subplot(111, projection="3d", computed_zorder=False)
    x_len, y_len, _ = (d * 100 for d in p.domain)
    g = rb.GROUND * 100
    # Ground block as a few translucent faces (cut-away on the viewer's side).
    z0 = g - 26
    ground = [
        [(0, y_len, z0), (x_len, y_len, z0), (x_len, y_len, g), (0, y_len, g)],
        [(x_len, 0, z0), (x_len, y_len, z0), (x_len, y_len, g), (x_len, 0, g)],
        [(0, 0, z0), (x_len, 0, z0), (x_len, y_len, z0), (0, y_len, z0)],
        [(0, 0, g), (x_len, 0, g), (x_len, y_len, g), (0, y_len, g)],
    ]
    ax.add_collection3d(
        Poly3DCollection(ground, facecolor="#d9c7a3", edgecolor="#b59b6b", alpha=0.18, lw=0.6)
    )
    mesh = Poly3DCollection(verts[faces], lw=0)
    light = np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])
    tri = verts[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    shade = 0.35 + 0.65 * np.clip(np.abs(n @ light), 0, 1)
    base = np.array([0.86, 0.80, 0.68])
    mesh.set_facecolor(np.clip(base[None, :] * shade[:, None], 0, 1))
    ax.add_collection3d(mesh)
    # Antenna footprint (the GSSI-like case is about 17 x 11 cm) and the line under it.
    cx, cy = p.x_mid * 100, p.y_mid * 100
    case = [
        [
            (cx - 8.5, cy - 5.5, g + 0.3),
            (cx + 8.5, cy - 5.5, g + 0.3),
            (cx + 8.5, cy + 5.5, g + 0.3),
            (cx - 8.5, cy + 5.5, g + 0.3),
        ]
    ]
    ax.add_collection3d(Poly3DCollection(case, facecolor="#333333", alpha=0.85))
    ax.plot([cx, cx], [cy, cy], [g, g - 13.0], color="#c0392b", lw=1.2, ls=(0, (3, 2)))
    ax.text(cx + 9.5, cy, g + 1.0, "antenna", color=INK, fontsize=9)
    ax.text(cx + 1.0, cy, g - 7.0, "13 cm", color="#c0392b", fontsize=9)
    ax.set_xlim(0, x_len)
    ax.set_ylim(0, y_len)
    ax.set_zlim(z0, g + 4)
    ax.set_box_aspect((x_len, y_len, g + 4 - z0))
    ax.view_init(elev=18, azim=-58)
    ax.set_axis_off()
    fig.text(
        0.04,
        0.93,
        "A real fossil bone inside the radar simulation",
        color=INK,
        fontsize=15,
        fontweight="bold",
    )
    fig.text(
        0.04,
        0.895,
        "Mosasaur vertebra USNM V18254 (Smithsonian 3D, CC0), voxelised at 1 mm "
        "and buried 13 cm deep in the gprMax model (A13)",
        color=INK2,
        fontsize=10,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, facecolor="white")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--out", type=Path, default=RESULTS_DIR / "figures" / "showcase" / "a13_bone_scene.png"
    )
    a = ap.parse_args()
    render(a.out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
