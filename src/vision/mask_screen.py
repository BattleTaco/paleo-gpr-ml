"""Mask screen for the single-view pool (experiments 10 to 10c), post hoc.

    python -m src.vision.mask_screen flag --data-dir D
    python -m src.vision.mask_screen sensitivity --data-dir D

flag: one row per photo in `_elong/elong.csv` with a screen flag.
  rock_closeup   BiRefNet found no foreground that overlaps SAM's mask (experiment 10c's empties;
                 on inspection, close-ups of a rock surface with no distinct object)
  masks_disagree BiRefNet and SAM both found something but IoU < 0.5 (R0's bar). Mostly one
                 took the slab and the other the fossil, sometimes BiRefNet took a scale cube
  ok             otherwise
sensitivity: experiment 10's R_C, R_B and 10b's K_Sm, K_H with flagged photos dropped. Labelled
post hoc; it can't change any registered verdict.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from src.vision.annotate_consensus import read_csv
from src.vision.cutout_probe import cdir, cell_p1n, pct, pool_rows, ratio_boot
from src.vision.cutout_probe import load_xs as cut_xs
from src.vision.genus_probe import museum_cells
from src.vision.outline_probe import load_xs as out_xs
from src.vision.shortcut_probe import BACKBONES

IOU_BAR = 0.5


def flag(e_r: str, iou_r: str, area_r: str) -> str:
    empty = e_r in ("", "nan") or float(area_r or 0) == 0
    if empty:
        return "rock_closeup"
    return "masks_disagree" if float(iou_r) < IOU_BAR else "ok"


def screen_path(data: Path) -> Path:
    return data / "_elong" / "screen.csv"


def cmd_flag(data: Path) -> None:
    rows = read_csv(data / "_elong" / "elong.csv")
    man = {r["file"]: r for r in read_csv(data / "manifest.csv")}
    out = [{"id": r["id"], "file": r["file"], "institution": man[r["file"]]["institution"],
            "iou_R": r["iou_R"], "flag": flag(r["e_R"], r["iou_R"], r["area_R"])} for r in rows]
    import csv
    with open(screen_path(data), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)
    c = Counter((r["flag"], r["institution"]) for r in out)
    for fl in ("rock_closeup", "masks_disagree", "ok"):
        n = sum(v for (a, _), v in c.items() if a == fl)
        by = {m: v for (a, m), v in sorted(c.items()) if a == fl}
        print(f"{fl:15s} {n:5d}  {by}")


def ratios(xs: dict, gen, inst, groups, pairs) -> dict:
    cells = museum_cells(gen, inst, groups)
    p = {v: cell_p1n(x, inst, groups, cells) for v, x in xs.items()}
    out = {"cells": len(cells)}
    for num, den in pairs:
        r, bs = ratio_boot(p[num], p[den])
        out[f"{num}/{den}"] = [round(r, 3)] + [round(v, 3) for v in pct(bs)]
    return out


def cmd_sensitivity(data: Path, out: Path) -> None:
    gen, _, inst, groups, files = pool_rows(data)
    assert [r["file"] for r in read_csv(cdir(data) / "files.csv")] == list(files)
    assert [r["file"] for r in read_csv(data / "_outline" / "files.csv")] == list(files)
    fl = {r["file"]: r["flag"] for r in read_csv(screen_path(data))}
    flags = np.array([fl[f] for f in files])
    drops = {"all": np.ones(len(files), bool),
             "without_rock_closeup": flags != "rock_closeup",
             "without_both": flags == "ok"}
    res = {}
    for b in BACKBONES:
        xc = cut_xs(data, b, ["F", "C", "B"])
        xo = out_xs(data, b, ["S", "Sm", "H"])
        for name, keep in drops.items():
            r = ratios({**{k: v[keep] for k, v in xc.items()},
                        **{k: v[keep] for k, v in xo.items()}},
                       gen[keep], inst[keep], groups[keep],
                       [("C", "F"), ("B", "F"), ("Sm", "S"), ("H", "S")])
            r["n"] = int(keep.sum())
            res[f"{b} {name}"] = r
            print(b, name, r, flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["flag", "sensitivity"])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", default="results/experiment_10c/explore_screen_sensitivity.json")
    a = ap.parse_args()
    if a.command == "flag":
        cmd_flag(Path(a.data_dir))
    else:
        cmd_sensitivity(Path(a.data_dir), Path(a.out))


if __name__ == "__main__":
    main()
