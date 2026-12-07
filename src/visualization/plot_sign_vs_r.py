"""The H1 figure: a readout against signed r, per host, 800 MHz and 400 MHz side by side.

Two inputs, one plot style:

- ``--physics``: the fidelity sweep table (``results/tables/gprmax_fidelity_sweep.csv``). The
  y value is ``corr_vs_void``, the zero-lag correlation of each target's apex trace with the void
  one. If the simulator gets polarity right this follows the sign of r. The 400 MHz column is the
  tuning regime (deviation D1) and is drawn as such, not as a test.
- ``--metric``: a detection table with columns host, freq_mhz, r, point, lo, hi (one row per
  sweep value, e.g. void-trained mAP with its cell-bootstrap CI from
  ``src/models/transfer_stats.py``). This is the paper's main H1 figure: H1 predicts a sharp drop
  where r changes sign, not a slope with |r|.

Several geometry cells per (host, freq, r) are summarised as median with the 10 to 90% band.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

HOST_COLORS = {"dry_sand": "tab:orange", "limestone": "tab:blue"}


SAVE_DPI = 130  # scripts/render_submission_figures.py raises it for print


def _rows(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open()))


def physics_series(rows: list[dict], y: str = "corr_vs_void") -> dict:
    """(freq, host) -> sorted list of (r, median, p10, p90, n), void left out (it is the anchor)."""
    acc: dict = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["target_type"] == "void" or r.get(y) in (None, ""):
            continue
        acc[(float(r["freq_mhz"]), r["host"])][float(r["r"])].append(float(r[y]))
    out = {}
    for key, by_r in acc.items():
        out[key] = [
            (
                rv,
                float(np.median(v)),
                float(np.percentile(v, 10)),
                float(np.percentile(v, 90)),
                len(v),
            )
            for rv, v in sorted(by_r.items())
        ]
    return out


def metric_series(rows: list[dict]) -> dict:
    """(freq, host) -> sorted list of (r, point, lo, hi, 1)."""
    out: dict = defaultdict(list)
    for r in rows:
        out[(float(r["freq_mhz"]), r["host"])].append(
            (float(r["r"]), float(r["point"]), float(r["lo"]), float(r["hi"]), 1)
        )
    return {k: sorted(v) for k, v in out.items()}


def sign_agreement(series: dict) -> dict:
    """(freq, host) -> fraction of |r| >= 0.10 points whose median has the sign of r."""
    out = {}
    for key, pts in series.items():
        gated = [(r, m) for r, m, *_ in pts if abs(r) >= 0.10]
        out[key] = sum(np.sign(m) == np.sign(r) for r, m in gated) / len(gated) if gated else None
    return out


def plot(
    series: dict, ylabel: str, title: str, out_png: Path, zero_line: bool = True, ylim=None
) -> None:
    """*ylim* pins the y axis (metric plots use 0 to 1 so small effects aren't magnified)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    freqs = sorted({f for f, _ in series}, reverse=True)
    fig, axes = plt.subplots(1, len(freqs), figsize=(6.2 * len(freqs), 4.4), squeeze=False)
    for ax, f in zip(axes[0], freqs):
        for host, color in HOST_COLORS.items():
            pts = series.get((f, host))
            if not pts:
                continue
            r, m, lo, hi, n = (np.array(c) for c in zip(*pts))
            ax.fill_between(r, lo, hi, color=color, alpha=0.18, lw=0)
            ax.plot(
                r,
                m,
                "o-",
                color=color,
                ms=4,
                lw=1.4,
                label=host if n.max() <= 1 else f"{host} (n/pt {int(n.max())})",
            )
        ax.axvline(0, color="k", lw=0.8, ls=":")
        if zero_line:
            ax.axhline(0, color="k", lw=0.6)
        regime = "polarity condition" if f >= 800 else "tuning regime, reported only (D1)"
        ax.set_title(f"{f:.0f} MHz: {regime}", fontsize=10)
        ax.set_xlabel("signed reflection coefficient r (r > 0 void side)")
        ax.set_ylabel(ylabel)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=SAVE_DPI)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--physics", type=Path, help="fidelity sweep CSV")
    g.add_argument("--metric", type=Path, help="detection metric CSV (host,freq_mhz,r,point,lo,hi)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ylabel", default=None)
    a = p.parse_args()
    if a.physics:
        s = physics_series(_rows(a.physics))
        plot(s, a.ylabel or "apex correlation with void", "Simulated polarity vs signed r", a.out)
        for k, v in sorted(sign_agreement(s).items()):
            print(f"{k[1]:10s} {k[0]:5.0f} MHz: sign agreement at |r| >= 0.10: {v}")
    else:
        s = metric_series(_rows(a.metric))
        plot(
            s,
            a.ylabel or "mAP@0.5 (void-trained)",
            "Transfer vs signed r",
            a.out,
            zero_line=False,
            ylim=(0.0, 1.02),
        )
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
