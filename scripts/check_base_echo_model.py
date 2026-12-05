"""Check the target-velocity base-echo model behind amendment A6 against every 800 MHz cell.

Predicted base echo: top echo time (host velocity, Ricker delay) + 2 * 2R * sqrt(eps_target) / c.
Observed: the strongest envelope peak after the top echo on the apex trace (target - null).
Run from the repo root: PYTHONPATH=. python scripts/check_base_echo_model.py
"""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.signal import hilbert

from src.data.check_gprmax_fidelity import apex_index, read_merged_bscan
from src.data.forward_model_1d import C_M_PER_NS

raw = Path("data/processed/synthetic/a1_full")
rows = defaultdict(dict)
for r in csv.DictReader(open(raw / "manifest.csv")):
    rows[r["scene_id"]][r["target_type"]] = r
res = defaultdict(list)
for sid, d in rows.items():
    if not sid.endswith("f0800"):
        continue
    null, dt = read_merged_bscan(raw / f"{sid}__null_merged.h5")
    ia = apex_index(d["void"])
    for tt in ("rm005", "rm010", "rm020", "rm030", "rp030", "void"):
        r = d[tt]
        tr = (read_merged_bscan(raw / f"{sid}__{tt}_merged.h5")[0] - null)[:, ia]
        env = np.abs(hilbert(tr, N=2 * tr.size))[: tr.size]
        f = float(r["freq_mhz"]) * 1e6
        v = C_M_PER_NS / np.sqrt(float(r["host_eps"]))
        top = float(r["depth_m"]) - float(r["radius_m"])
        hs = (float(r["rx_x0_m"]) - float(r["src_x0_m"])) / 2
        t0 = np.sqrt(2) / f * 1e9
        t_top = 2 * np.hypot(top, hs) / v + t0
        t_base = t_top + 4 * float(r["radius_m"]) * np.sqrt(float(r["eps_target"])) / C_M_PER_NS
        tns = np.arange(tr.size) * dt * 1e9
        per = 1e9 / f
        win = (tns > t_top + 0.6 * per) & (tns < t_base + 1.5 * per)  # after the top echo
        if not win.any():
            continue
        k = np.flatnonzero(win)[np.argmax(env[win])]
        top_amp = env[(tns > t_top - 0.5 * per) & (tns < t_top + 0.5 * per)].max()
        res[(r["host_name"], tt)].append((tns[k] - t_base, env[k] / top_amp))
for k, v in sorted(res.items()):
    a = np.array(v)
    print(
        k,
        "n",
        len(a),
        "base err ns median %.3f  p90|err| %.3f"
        % (np.median(a[:, 0]), np.percentile(np.abs(a[:, 0]), 90)),
        " base/top amp median %.2f" % np.median(a[:, 1]),
    )
