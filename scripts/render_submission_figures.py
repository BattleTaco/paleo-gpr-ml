"""Redraw the submission figures at print resolution, named by their journal figure numbers.

The repo copies in results/figures are 150 to 200 dpi, which is right for the drafts and the
README. MDPI asks for 600 dpi figure files in one zip, so this reruns the same plotting code with
matplotlib's savefig dpi raised and writes into results/figures/submission/ (git ignores it):

    paper_a/Figure1.png ... Figure6.png   Remote Sensing numbering (F6 is Figure 2)
    paper_a/FigureA1.png, FigureA2.png    appendix C, AP against signed r
    paper_a/FigureA3.png, FigureA4.png    appendix D, the 3D antenna check (A7)
    paper_b/Fig1.png, Fig2.png            MEE numbering

It reads the same inputs the plot scripts do (data/processed/synthetic, results/transfer_cv, the
local A8 crops, the A7 antenna runs, the paper B photo folder), so run it in a checkout that has
them:

    python scripts/render_submission_figures.py --photo-dir data/raw/specimen_photos/gbif_genus
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# draft file -> submission name, in journal order
PAPER_A = {
    "f1_examples.png": "Figure1.png",
    "f6_fidelity.png": "Figure2.png",
    "f2_h1a_by_arm.png": "Figure3.png",
    "f3_mirror_d_by_arm.png": "Figure4.png",
    "f4_h1c_recovery.png": "Figure5.png",
    "f5_real_anchor.png": "Figure6.png",
    "transfer_vs_r_iou05_a9.png": "FigureA1.png",
    "transfer_vs_r_hit_a9.png": "FigureA2.png",
    "a7_antenna_ascans_limestone.png": "FigureA3.png",
    "a7_antenna_bscans_limestone.png": "FigureA4.png",
}
PAPER_B = {"museum_photo_summary.png": "Fig1.png", "paperb_f3_same_genus.png": "Fig2.png"}


def draw_all(tmp: Path, photo_dir: Path) -> None:
    """Run every plot script with its output pointed at tmp. File names stay the drafts' own."""
    from src.data.check_gprmax_fidelity import schettino_scenes
    from src.vision import plot_example_panel, plot_setup_swap
    from src.visualization import (
        paper_figures,
        plot_a8_anchor,
        plot_antenna_ascans,
        plot_antenna_bscans,
        plot_f1_examples,
        plot_f6_fidelity,
        plot_sign_vs_r,
    )

    plot_f1_examples.OUT = tmp / "f1_examples.png"
    plot_f1_examples.main()
    work = ROOT / "data" / "processed" / "synthetic" / "fidelity"
    plot_f6_fidelity.draw(schettino_scenes(work, full_width=False), tmp / "f6_fidelity.png")
    sys.argv = ["paper_figures", "--out-dir", str(tmp)]  # also writes T1 copies, unused here
    paper_figures.main()
    plot_a8_anchor.OUT = tmp / "f5_real_anchor.png"
    plot_a8_anchor.main()
    plot_sign_vs_r.SAVE_DPI = matplotlib.rcParams["savefig.dpi"]  # it sets its own dpi
    for t in ("iou05", "hit"):  # A9 curves; same call as the committed transfer_vs_r_*_a9.png
        sys.argv = [
            "plot_sign_vs_r",
            "--metric",
            str(ROOT / "results" / "tables" / f"transfer_curve_{t}_a9_geomclust.csv"),
            "--ylabel",
            f"void-trained AP ({t}, A9 folds)",
            "--out",
            str(tmp / f"transfer_vs_r_{t}_a9.png"),
        ]
        plot_sign_vs_r.main()
    for mod in (plot_antenna_ascans, plot_antenna_bscans):  # they set their own dpi too
        mod.SAVE_DPI = matplotlib.rcParams["savefig.dpi"]
    plot_antenna_ascans.main("limestone", out=tmp / "a7_antenna_ascans_limestone.png")
    plot_antenna_bscans.main(out=tmp / "a7_antenna_bscans_limestone.png")
    plot_setup_swap.OUT = tmp
    plot_setup_swap.fig_museum_summary()
    plot_example_panel.OUT = tmp / "paperb_f3_same_genus.png"
    sys.argv = ["plot_example_panel", "--data-dir", str(photo_dir)]
    plot_example_panel.main()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--photo-dir", type=Path, required=True, help="paper B photo folder")
    ap.add_argument("--dpi", type=int, default=600)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "figures" / "submission")
    a = ap.parse_args()
    matplotlib.rcParams["savefig.dpi"] = a.dpi
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        draw_all(tmp, a.photo_dir.resolve())
        for sub, names in (("paper_a", PAPER_A), ("paper_b", PAPER_B)):
            (a.out_dir / sub).mkdir(parents=True, exist_ok=True)
            for src, dst in names.items():
                shutil.copyfile(tmp / src, a.out_dir / sub / dst)
                print(f"{src} -> {sub}/{dst}")
    zip_base = a.out_dir / "paper_a_figures"
    shutil.make_archive(str(zip_base), "zip", a.out_dir / "paper_a")
    print(f"wrote {zip_base}.zip for MDPI")


if __name__ == "__main__":
    main()
