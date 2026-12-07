"""Figures for experiments 08 to 12 (setup labels, background swap, cutout and content controls).

    python -m src.vision.plot_setup_swap --data-dir D

Reads only frozen outputs (gate JSONs, explore logs, mask-gate keys and ratings, 09b analysis
JSONs if they exist) and writes PNGs to results/figures/.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.vision.annotate_consensus import read_csv  # noqa: E402

ATTRS = ["background", "scale", "colour_chart", "label", "fill", "views"]
NAMES = {"background": "background", "scale": "scale bar", "colour_chart": "colour chart",
         "label": "label", "fill": "fill", "views": "views"}
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
BLUE_SEQ = ["#1b5aa6", "#6aa5ec", "#c9dff8"]  # good, partial, bad: dark to light
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
OUT = Path("results/figures")


def style(ax) -> None:
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, length=0)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def explore(log: Path, who: str) -> dict[str, float]:
    """Per-attribute agreement with the reference for one annotator from an explore log."""
    out = {}
    for line in log.read_text(encoding="utf-8").splitlines():
        m = re.match(rf"(\w+)\s+.*\b{who} agree ([\d.]+)", line)
        if m and m.group(1) in ATTRS:
            out[m.group(1)] = float(m.group(2))
    return out


def fig_gate() -> None:
    g8 = json.loads(Path("results/experiment_08/gate.json").read_text())["gate"]
    g8b = json.loads(Path("results/experiment_08b/gate_08b.json").read_text())["gate"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    y = list(range(len(ATTRS)))[::-1]
    for ax, key, bar, title in [
            (axes[0], "kappa", 0.60, "Agreement between the two annotators (kappa)"),
            (axes[1], "ref_agree", 0.85, "Consensus agrees with the reference")]:
        style(ax)
        for yi, a in zip(y, ATTRS):
            v0, v1 = g8[a][key], g8b[a][key]
            ax.plot([v0, v1], [yi, yi], color=GRID, lw=2, zorder=1)
            ax.scatter(v0, yi, s=60, color=ORANGE, edgecolor="white", lw=2, zorder=3,
                       label="08: Qwen + zero-shot ensemble" if yi == y[0] else None)
            ax.scatter(v1, yi, s=60, color=BLUE, edgecolor="white", lw=2, zorder=3,
                       label="08b: Qwen + Pixtral" if yi == y[0] else None)
        ax.axvline(bar, color=INK, lw=1, ls=(0, (3, 3)))
        ax.text(bar + 0.01, -0.45, f"bar {bar:.2f}", color=INK, fontsize=8, ha="left")
        ax.set_ylim(-0.6, len(ATTRS) - 0.5)
        ax.set_xlim(0, 1.02)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
    axes[0].set_yticks(y, [NAMES[a] for a in ATTRS], color=INK)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper left", bbox_to_anchor=(0.005, 0.95), ncol=2, frameon=False,
               fontsize=8)
    fig.suptitle("Experiments 08 and 08b: an attribute passes only if it clears both bars; "
                 "only views does (08b)", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "exp08_annotator_gate.png", dpi=200)
    plt.close(fig)


def fig_annotators() -> None:
    q = explore(Path("results/logs/exp08_gate_explore.log"), "qwen")
    e = explore(Path("results/logs/exp08_gate_explore.log"), "clip")
    p = explore(Path("results/logs/exp08b_gate_explore.log"), "pixtral")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    style(ax)
    y = list(range(len(ATTRS)))[::-1]
    for d, c, lab, dy in [(q, BLUE, "Qwen3-VL-8B", 0.18), (p, ORANGE, "Pixtral-12B", 0),
                          (e, AQUA, "zero-shot ensemble", -0.18)]:
        ax.scatter([d[a] for a in ATTRS], [yi + dy for yi in y], s=60, color=c,
                   edgecolor="white", lw=2, label=lab, zorder=3)
    ax.axvline(0.85, color=INK, lw=1, ls=(0, (3, 3)))
    ax.text(0.85, len(ATTRS) - 0.4, "0.85", color=INK, fontsize=8, ha="center")
    ax.set_yticks(y, [NAMES[a] for a in ATTRS], color=INK)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("share of the 200 reference photos where the annotator matches the reference",
                  color=INK2, fontsize=8)
    ax.legend(loc="lower left", frameon=False, fontsize=8, ncol=3, bbox_to_anchor=(0, 1.0))
    ax.set_title("Each annotator alone (exploratory): the two VLMs are good at different things",
                 fontsize=10, color=INK, loc="left", pad=24)
    fig.tight_layout()
    fig.savefig(OUT / "exp08_annotators_vs_reference.png", dpi=200)
    plt.close(fig)


def k0_counts(data: Path, swap: str) -> dict[str, Counter]:
    views = {r["file"]: r["views"] for r in read_csv(data / "_setup" / "attributes_08b.csv")}
    md = data / swap / "maskcheck"
    key = {r["id"]: r for r in read_csv(md / "key.csv")}
    rat = {r["id"]: r["rating"].strip().lower() for r in read_csv(md / "annot_sonnet.csv")}
    out = {"one": Counter(), "several or unknown": Counter(), "inverted control": Counter()}
    for i, r in key.items():
        if r["control"] == "True":
            out["inverted control"][rat[i]] += 1
        else:
            out["one" if views[r["file"]] == "one" else "several or unknown"][rat[i]] += 1
    return out


def fig_k0(data: Path) -> None:
    panels = [("_swap", "Experiment 09 (all usable photos), bar 0.70")]
    if (data / "_swap_09b" / "maskcheck" / "annot_sonnet.csv").exists():
        panels.append(("_swap_09b", "Experiment 09b (views = one only), bar 0.80"))
    fig, axes = plt.subplots(len(panels), 1, figsize=(8, 1.9 * len(panels) + 0.5), squeeze=False)
    for ax, (swap, title) in zip(axes[:, 0], panels):
        c = k0_counts(data, swap)
        rows = [(k, v) for k, v in c.items() if sum(v.values())][::-1]
        style(ax)
        ax.xaxis.grid(False)
        for yi, (k, v) in enumerate(rows):
            n, left = sum(v.values()), 0.0
            for rating, col in zip(["good", "partial", "bad"], BLUE_SEQ):
                w = v[rating] / n
                if w:
                    ax.barh(yi, w, left=left, color=col, height=0.6, edgecolor="white", lw=2)
                    if w >= 0.06:
                        ax.text(left + w / 2, yi, str(v[rating]), ha="center", va="center",
                                fontsize=8, color="white" if rating == "good" else INK)
                    left += w
        label = {"one": "views = one", "several or unknown": "several or unknown",
                 "inverted control": "inverted controls"}
        ax.set_yticks(range(len(rows)),
                      [f"{label[k]} (n = {sum(v.values())})" for k, v in rows], color=INK)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
        real = c["one"] + c["several or unknown"]
        ax.set_title(f"{title}: {real['good']} of {sum(real.values())} good", fontsize=10,
                     color=INK, loc="left")
    handles = [plt.Rectangle((0, 0), 1, 1, color=col) for col in BLUE_SEQ]
    axes[0, 0].legend(handles, ["good", "partial", "bad"], ncol=3, frameon=False, fontsize=8,
                      loc="lower right", bbox_to_anchor=(1, 1.12))
    fig.suptitle("Mask gate: Sonnet's blind ratings by the 08b views label", fontsize=10,
                 color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "exp09_mask_gate.png", dpi=200)
    plt.close(fig)


def fig_shares(res_dir: Path) -> None:
    files = {b: res_dir / f"{b}.json" for b in ("dinov2", "siglip2")}
    if not all(f.exists() for f in files.values()):
        return
    res = {b: json.loads(f.read_text()) for b, f in files.items()}
    fig, ax = plt.subplots(figsize=(7, 2.8))
    style(ax)
    rows = [("background_share", "background share"), ("fossil_share", "fossil share")]
    for (b, r), c, dy, lab in zip(res.items(), [BLUE, ORANGE], [0.12, -0.12],
                                  ["DINOv2", "SigLIP 2"]):
        for yi, (k, _) in enumerate(rows[::-1]):
            v, (lo, hi) = r[k]["value"], r[k]["ci"]
            ax.plot([lo, hi], [yi + dy] * 2, color=c, lw=2)
            ax.scatter(v, yi + dy, s=60, color=c, edgecolor="white", lw=2, zorder=3,
                       label=lab if yi == 0 else None)
            ax.text(hi + 0.02, yi + dy, f"{v:.2f}", va="center", fontsize=8, color=INK)
    for x, t in [(0.5, "supported if >= 0.50"), (0.2, "lower bound must clear 0.20")]:
        ax.axvline(x, color=INK, lw=1, ls=(0, (3, 3)))
        ax.text(x + 0.01, -0.42, t, fontsize=7, color=INK2, ha="left")
    ax.set_ylim(-0.5, 1.4)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks([0, 1], [t for _, t in rows[::-1]], color=INK)
    ax.set_xlabel("share of the museum signal, 95% CI over genera", color=INK2, fontsize=8)
    ax.legend(loc="upper left", frameon=False, fontsize=8, ncol=2)
    ax.set_title("Experiment 09b: does the museum probe follow the background or the fossil?",
                 fontsize=10, color=INK, loc="left", pad=18)
    fig.tight_layout()
    fig.savefig(OUT / "exp09b_swap_shares.png", dpi=200)
    plt.close(fig)


def fig_example(data: Path) -> None:
    """The first quadruple in quads.csv order (not picked by outcome): originals and composites,
    with each backbone's predicted museum."""
    sw = data / "_swap_09b"
    if not (sw / "quads.csv").exists():
        return
    from PIL import Image

    rows = read_csv(sw / "quads.csv")
    qid = rows[0]["qid"]
    d = {r["kind"]: r for r in rows if r["qid"] == qid}
    pred = {}
    for b in ("dinov2", "siglip2"):
        f = Path(f"results/experiment_09b/{b}_predictions.csv")
        if f.exists():
            pred[b] = next(r for r in read_csv(f) if r["qid"] == qid)
    r0 = d["S"]
    A, B = r0["A"], r0["B"]
    panels = [(data / r0["a"], f"photo a ({A})"), (data / r0["b"], f"photo b ({B})"),
              (sw / "composites" / d["S"]["image"], "S: fossil a on b's background"),
              (sw / "composites" / d["CA"]["image"], f"CA: fossil a on a' background ({A})"),
              (sw / "composites" / d["CB"]["image"], f"CB: fossil b' on b's background ({B})")]
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.6))
    for i, (ax, (img, t)) in enumerate(zip(axes, panels)):
        ax.imshow(Image.open(img).convert("RGB"))
        ax.set_axis_off()
        ax.set_title(t, fontsize=8, color=INK)
        if i >= 2 and pred:
            kind = ["S", "CA", "CB"][i - 2]
            ax.text(0.5, -0.06, "  ".join(f"{n}: {pred[b][kind]}" for b, n in
                                          [("dinov2", "DINOv2"), ("siglip2", "SigLIP 2")]
                                          if b in pred),
                    transform=ax.transAxes, ha="center", va="top", fontsize=8, color=INK2)
    fig.suptitle(f"Experiment 09b, one quadruple ({r0['genus'].split('|')[1]}, first in file "
                 "order): predicted museum under each composite", fontsize=10, color=INK,
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "exp09b_example_quadruple.png", dpi=150)
    plt.close(fig)


def fig_cutout() -> None:
    """Experiment 10: retained museum signal per view (decision views and exploratory)."""
    d = Path("results/experiment_10")
    need = [d / f"{b}{t}.json" for b in ("dinov2", "siglip2") for t in ("", "_explore")]
    if not all(f.exists() for f in need + [d / "explore_silhouette.json"]):
        return
    sil = json.loads((d / "explore_silhouette.json").read_text())
    rows = [("C", "cutout (fossil only)", False), ("B", "background only", False),
            ("Ccrop", "cutout, cropped", True), ("Cgw", "cutout, white-balanced", True),
            ("Sil", "outline only", True), ("SilCrop", "outline only, cropped", True)]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    style(ax)
    y = list(range(len(rows)))[::-1]
    for b, c, dy, lab in [("dinov2", BLUE, 0.13, "DINOv2"), ("siglip2", ORANGE, -0.13,
                                                               "SigLIP 2")]:
        r = json.loads((d / f"{b}_explore.json").read_text())["R"]
        r.update({k: v for k, v in sil[b]["R"].items() if k.startswith("Sil")})
        for yi, (k, _, _) in zip(y, rows):
            v, (lo, hi) = r[k]["value"], r[k]["ci"]
            ax.plot([lo, hi], [yi + dy] * 2, color=c, lw=2)
            ax.scatter(v, yi + dy, s=55, color=c, edgecolor="white", lw=2, zorder=3,
                       label=lab if yi == y[0] else None)
    ax.axhline(3.5, color=GRID, lw=1)
    ax.text(0.01, 3.62, "decision views (M1, M2)", fontsize=7, color=INK2)
    ax.text(0.01, 3.24, "exploratory", fontsize=7, color=INK2)
    for x, t in [(0.5, "M1 supported if <= 0.50"), (0.8, "0.80")]:
        ax.axvline(x, color=INK, lw=1, ls=(0, (3, 3)))
        ax.text(x + 0.01, -0.62, t, fontsize=7, color=INK2)
    ax.axvline(1.0, color=INK2, lw=0.8)
    ax.set_ylim(-0.75, len(rows) - 0.4)
    ax.set_xlim(0, 1.2)
    ax.set_yticks(y, [t for _, t, _ in rows], color=INK)
    ax.set_xlabel("museum signal kept, relative to the full photo (95% CI over genera)",
                  color=INK2, fontsize=8)
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.25), frameon=False, fontsize=8)
    ax.set_title("Experiment 10: the museum survives in the cutout, the background\n"
                 "and even the fossil's outline", fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "exp10_cutout_retained.png", dpi=200)
    plt.close(fig)


def fig_outline() -> None:
    """Experiment 10b: share of the SAM silhouette's museum signal kept by each outline view."""
    f = Path("results/experiment_10b/explore.json")
    if not f.exists():
        return
    res = json.loads(f.read_text())
    rows = [("Sm", "smoothed (no fine edge detail)"), ("H", "convex hull (gross shape)"),
            ("G", "GrabCut outline"), ("E", "moment ellipse"),
            ("Hrot", "hull, major axis horizontal"), ("Erot", "ellipse, major axis horizontal")]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    style(ax)
    y = list(range(len(rows)))[::-1]
    for b, c, dy, lab in [("dinov2", BLUE, 0.13, "DINOv2"), ("siglip2", ORANGE, -0.13,
                                                               "SigLIP 2")]:
        k = res[b]["K"]
        for yi, (v, _) in zip(y, rows):
            val, (lo, hi) = k[v]["value"], k[v]["ci"]
            ax.plot([lo, hi], [yi + dy] * 2, color=c, lw=2)
            ax.scatter(val, yi + dy, s=55, color=c, edgecolor="white", lw=2, zorder=3,
                       label=lab if yi == y[0] else None)
    ax.axhline(2.5, color=GRID, lw=1)
    ax.text(0.01, 2.62, "decision views (O1 to O3)", fontsize=7, color=INK2)
    ax.text(0.01, 2.24, "exploratory", fontsize=7, color=INK2)
    for x, t in [(0.5, "0.50"), (0.8, "0.80")]:
        ax.axvline(x, color=INK, lw=1, ls=(0, (3, 3)))
        ax.text(x + 0.01, -0.62, t, fontsize=7, color=INK2)
    ax.axvline(1.0, color=INK2, lw=0.8)
    ax.set_ylim(-0.75, len(rows) - 0.4)
    ax.set_xlim(0, 1.2)
    ax.set_yticks(y, [t for _, t in rows], color=INK)
    ax.set_xlabel("museum signal kept, relative to the SAM silhouette (95% CI over genera)",
                  color=INK2, fontsize=8)
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.2), frameon=False, fontsize=8)
    ax.set_title("Experiment 10b: the outline's museum signal is in gross shape,\n"
                 "and much of it is elongation alone", fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "exp10b_outline_retained.png", dpi=200)
    plt.close(fig)


def fig_elongation(data: Path) -> None:
    """Experiment 10c: elongation from SAM against BiRefNet per photo, and per-cell museum P1n."""
    f, g = Path("results/experiment_10c/result.json"), data / "_elong" / "elong.csv"
    if not (f.exists() and g.exists()):
        return
    res = json.loads(f.read_text())
    rows = read_csv(g)
    e_s = np.array([float(r["e_S"]) for r in rows])
    e_r = np.array([float(r["e_R"]) for r in rows])
    ok = ~np.isnan(e_r)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax in (a, b):
        style(ax)
    a.scatter(e_s[ok], e_r[ok], s=6, color=BLUE, alpha=0.5, lw=0,
              label=f"both found ({ok.sum()})")
    a.scatter(e_s[~ok], np.zeros((~ok).sum()) - 0.12, s=10, color=ORANGE, marker="|",
              label=f"BiRefNet found nothing ({(~ok).sum()}, 54 YPM)")
    lim = max(np.nanmax(e_s), np.nanmax(e_r)) * 1.03
    a.plot([0, lim], [0, lim], color=INK2, lw=0.8, ls=(0, (3, 3)))
    a.set_xlim(-0.05, lim)
    a.set_ylim(-0.2, lim)
    a.set_xlabel("elongation, SAM mask (box prompt)", color=INK2, fontsize=8)
    a.set_ylabel("elongation, BiRefNet mask (no prompt)", color=INK2, fontsize=8)
    a.legend(frameon=False, fontsize=7, loc="upper left")
    a.set_title(f"Per photo: Spearman {res['spearman_eS_eR']:.2f}", fontsize=9, color=INK,
                loc="left")
    ps, pr = np.array(res["P1n_per_cell"]["S"]), np.array(res["P1n_per_cell"]["R"])
    b.scatter(ps, pr, s=30, color=BLUE, edgecolor="white", lw=1, zorder=3)
    lo, hi = min(ps.min(), pr.min()) - 0.05, max(ps.max(), pr.max()) + 0.05
    b.plot([lo, hi], [lo, hi], color=INK2, lw=0.8, ls=(0, (3, 3)))
    b.axhline(0, color=GRID, lw=1)
    b.axvline(0, color=GRID, lw=1)
    b.set_xlabel("museum signal from SAM elongation (P1n)", color=INK2, fontsize=8)
    b.set_ylabel("museum signal from BiRefNet elongation (P1n)", color=INK2, fontsize=8)
    e2 = res["E2"]
    b.set_title(f"Per genus cell: K_R {e2['K_R']:.2f} [{e2['ci'][0]:.2f}, {e2['ci'][1]:.2f}],"
                f" {e2['verdict']}", fontsize=9, color=INK, loc="left")
    fig.suptitle("Experiment 10c: a box-free segmenter sees the same elongation, except on "
                 "YPM rock close-ups", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "exp10c_elongation.png", dpi=200)
    plt.close(fig)


def _ratio(path: str, *keys) -> tuple[float, float, float] | None:
    f = Path(path)
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    for k in keys[:-1]:
        d = d[k]
    last = d[keys[-1]]
    if isinstance(last, dict):
        v, ci = last["value"], last["ci"]
    else:
        v, ci = last, d["ci"]
    return float(v), float(ci[0]), float(ci[1])


def museum_summary_rows() -> list[dict]:
    """One row per pre-registered ratio in experiments 10 to 12: what fraction of the museum
    signal is kept under each control. None where a backbone doesn't apply."""
    r10 = {b: f"results/experiment_10/{b}.json" for b in ("dinov2", "siglip2")}
    rows = [
        {"exp": "10", "what": "fossil cutout / full photo", "verdict": "M1 refuted",
         **{b: _ratio(r10[b], "R", "C") for b in r10}},
        {"exp": "10", "what": "background only / full photo", "verdict": "M2 supported",
         **{b: _ratio(r10[b], "R", "B") for b in r10}},
        {"exp": "10b", "what": "smoothed outline / SAM outline", "verdict": "O1 refuted",
         **{b: _ratio("results/experiment_10b/result.json", b, "K", "Sm") for b in r10}},
        {"exp": "10b", "what": "convex hull / SAM outline", "verdict": "O2 supported",
         **{b: _ratio("results/experiment_10b/result.json", b, "K", "H") for b in r10}},
        {"exp": "10c", "what": "box-free elongation / SAM elongation", "verdict": "E2 inconclusive",
         "shape": _ratio("results/experiment_10c/result.json", "E2", "K_R")},
        {"exp": "11", "what": "one species / its genus", "verdict": "S1 supported",
         **{b: _ratio("results/experiment_11/result.json", b, "K_sp") for b in r10}},
        {"exp": "12", "what": "one species in one state / that species",
         "verdict": "not decided (L0 failed)",
         **{b: _ratio("results/experiment_12/result.json", b, "K_loc") for b in r10}},
    ]
    return rows


def fig_museum_summary() -> None:
    """Experiments 10 to 12 on one axis: share of the museum signal each control keeps."""
    rows = museum_summary_rows()
    fig, ax = plt.subplots(figsize=(9.6, 4.8))
    style(ax)
    ax.axvspan(0.5, 0.8, color="#f5f5f5", zorder=0)
    for x in (0.5, 0.8, 1.0):
        ax.axvline(x, color=INK if x != 1.0 else INK2, lw=0.8,
                   ls=(0, (3, 3)) if x != 1.0 else "-", zorder=1)
    y = np.arange(len(rows))[::-1]
    series = (("dinov2", "DINOv2", BLUE, 0.13), ("siglip2", "SigLIP 2", ORANGE, -0.13),
              ("shape", "one shape feature", INK2, 0.0))
    seen = set()
    for r, yi in zip(rows, y):
        weak = r["verdict"].split()[-1] not in ("supported", "refuted")
        for key, lab, c, dy in series:
            v = r.get(key)
            if v is None:
                continue
            ax.plot([v[1], v[2]], [yi + dy] * 2, color=c, lw=2, zorder=2)
            ax.scatter(v[0], yi + dy, s=55, zorder=3, lw=2,
                       color="white" if weak else c, edgecolor=c,
                       label=None if lab in seen else lab)
            seen.add(lab)
        ax.text(1.42, yi, r["verdict"], fontsize=8, color=INK2, va="center")
    ax.set_yticks(y, [f"{r['exp']}  {r['what']}" for r in rows], color=INK, fontsize=8)
    ax.set_xlim(0.3, 1.4)
    ax.set_xlabel("share of the museum signal kept (ratio of normalised probe scores, 95% CI)",
                  color=INK2, fontsize=8)
    ax.text(0.65, -0.75, "inconclusive band", fontsize=7, color=INK2, ha="center")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax.set_ylim(-0.95, len(rows) - 0.4)
    fig.suptitle("Experiments 10 to 12: no control removes the museum signal; "
                 "hollow markers: inconclusive or not decided", fontsize=10, color=INK,
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "museum_photo_summary.png", dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    fig_museum_summary()
    fig_outline()
    fig_elongation(Path(a.data_dir))
    fig_gate()
    fig_annotators()
    fig_k0(Path(a.data_dir))
    fig_shares(Path("results/experiment_09b"))
    fig_example(Path(a.data_dir))
    fig_cutout()
    print("figures in", OUT)


if __name__ == "__main__":
    main()
