"""Experiment 12: same species, same locality. Does the museum signal survive once the species
and where it was collected are both fixed?

    python -m src.vision.locality_probe count --data-dir D
    python -m src.vision.locality_probe analyse --data-dir D [--explore located]

Definitions are experiment 12 sections 1 to 3. Locality key: GBIF country and state, normalised
(county was the first choice; it leaves 2 cells, section 9). Locality cell: one species at one
locality with 2+ museums of MIN_GROUPS+ specimen groups each. Parent species cell: the same
species and museums at every locality. K_loc = mean P1n over locality cells / mean P1n over their
parent species cells, bootstrap over genera.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from src.vision.annotate_consensus import read_csv
from src.vision.cutout_probe import cell_p1n, pct
from src.vision.shortcut_probe import BACKBONES
from src.vision.species_probe import genus_boot, load, museums_ok

MIN_GROUPS = 5
L0_MIN = 8
L1_SUPPORT, L1_LOWER, L1_REFUTE = 0.80, 0.50, 0.50
SUFFIX = re.compile(r"\b(county|co\.?|parish)$")


def norm(s: str) -> str:
    s = re.sub(r"[^a-z0-9 ]", " ", (s or "").lower())
    s = re.sub(r"\s+", " ", s).strip()
    return SUFFIX.sub("", s).strip()


def loc_key(rec: dict, level: str = "county") -> str:
    """'' when the needed fields are missing."""
    parts = [norm(rec.get("country", "")), norm(rec.get("stateProvince", ""))]
    if level == "county":
        parts.append(norm(rec.get("county", "")))
    return "|".join(parts) if all(parts) else ""


def build_cells(sp, loc, inst, groups, min_groups=MIN_GROUPS, located_only=False):
    """Paired (locality cell, parent species cell) lists; each cell is (name, rows, k)."""
    lc, pc = [], []
    for s in np.unique(sp[sp != ""]):
        ms_all = (sp == s) & ((loc != "") if located_only else True)
        for place in np.unique(loc[ms_all & (loc != "")]):
            m = ms_all & (loc == place)
            ms = museums_ok(m, inst, groups, min_groups)
            if len(ms) < 2:
                continue
            ps = [x for x in ms if x in museums_ok(ms_all, inst, groups, min_groups)]
            lc.append((f"{s} @ {place}", np.flatnonzero(m & np.isin(inst, ps)), len(ps)))
            pc.append((s, np.flatnonzero(ms_all & np.isin(inst, ps)), len(ps)))
    return lc, pc


def l1_verdict(k: float, lo: float) -> str:
    if k >= L1_SUPPORT and lo > L1_LOWER:
        return "supported"
    if k < L1_REFUTE:
        return "refuted"
    return "inconclusive"


def analyse(x, sp, gen, loc, inst, groups, n_boot=None, min_groups=MIN_GROUPS,
            located_only=False) -> dict:
    lc, pc = build_cells(sp, loc, inst, groups, min_groups, located_only)
    res = {"n_loc_cells": len(lc), "L0": len(lc) >= L0_MIN}
    if not lc:
        return res
    pl = cell_p1n(x, inst, groups, lc)
    pp = cell_p1n(x, inst, groups, pc)
    genera = np.array([gen[c[1][0]] for c in pc])
    kw = {} if n_boot is None else {"n": n_boot}
    k, bs = genus_boot(pl, pp, genera, **kw)
    ci = pct(bs)
    res.update({"n_species": int(len({c[0] for c in pc})), "n_genera": int(len(set(genera))),
                "P1n_loc": float(pl.mean()), "P1n_sp": float(pp.mean()), "K_loc": k, "ci": ci,
                "verdict": l1_verdict(k, ci[0]) if res["L0"] else "not decided",
                "per_cell": [{"cell": a[0], "museums": sorted(set(inst[a[1]])), "n_loc": len(a[1]),
                              "n_sp": len(b[1]), "P1n_loc": float(p), "P1n_sp": float(q)}
                             for a, b, p, q in zip(lc, pc, pl, pp)]})
    return res


def load_loc(data: Path, backbone: str, level: str = "state"):
    x, sp, gen, inst, groups = load(data, backbone)
    z = np.load(data / "_emb" / f"{backbone}_full_probe.npz", allow_pickle=False)
    man = {r["file"]: r for r in read_csv(data / "manifest.csv")}
    locs = {r["gbif_id"]: r for r in read_csv(data / "_locality" / "locality.csv")}
    loc = np.array([loc_key(locs.get(man[str(f)]["gbif_id"], {}), level) for f in z["files"]])
    return x, sp, gen, loc, inst, groups


def cmd_count(data: Path) -> None:
    for level in ("county", "state"):
        _, sp, _, loc, inst, groups = load_loc(data, BACKBONES[0], level)
        for mg in (10, 8, 5, 3):
            lc, pc = build_cells(sp, loc, inst, groups, mg)
            pairs = sorted({"/".join(sorted(set(inst[c[1]]))) for c in lc})
            print(f"{level:6s} min {mg:2d}: {len(lc):2d} cells, {len({c[0] for c in pc})} species,"
                  f" pairs {pairs}")


def cmd_analyse(data: Path, out_dir: Path, explore: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    level = "state"
    res = {"level": level, "explore": explore}
    for b in BACKBONES:
        r = analyse(*load_loc(data, b, level), located_only=explore == "located")
        res[b] = r
        print(f"== {b} ({level}): {r['n_loc_cells']} locality cells, "
              f"{r.get('n_species')} species, {r.get('n_genera')} genera, "
              f"L0 {'pass' if r['L0'] else 'FAIL'}")
        if "K_loc" in r:
            print(f"  P1n locality {r['P1n_loc']:.3f}  parent species {r['P1n_sp']:.3f}  "
                  f"K_loc {r['K_loc']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}] -> {r['verdict']}")
            for c in r["per_cell"]:
                print(f"    {c['cell']:60s} {'/'.join(c['museums']):10s} n {c['n_loc']:3d}/"
                      f"{c['n_sp']:3d}  loc {c['P1n_loc']:.3f}  sp {c['P1n_sp']:.3f}")
    if not explore:
        v = [res[b].get("verdict") for b in BACKBONES]
        res["L2"] = ("supported" if v[0] == v[1] else "refuted") if res[BACKBONES[0]]["L0"] \
            else "not decided"
        print(f"L2 -> {res['L2']}")
    name = f"explore_{explore}.json" if explore else "result.json"
    (out_dir / name).write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["count", "analyse"])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", default="results/experiment_12")
    ap.add_argument("--explore", choices=["located"], default="",
                    help="section 5: parent species cells from photos with a locality only")
    a = ap.parse_args()
    if a.command == "count":
        cmd_count(Path(a.data_dir))
    else:
        cmd_analyse(Path(a.data_dir), Path(a.out_dir), a.explore)


if __name__ == "__main__":
    main()
