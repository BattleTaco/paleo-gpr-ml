"""A8 (H1d rewritten): the void-trained detectors and Cbase on published fossil-bone radargrams.

Crops and calibration: ``src/data/a8_crops.json`` (logged before any detector run). Steps, as
registered in experiment_03 (A8 and its addendum):

1. Digitize: grey level to signed amplitude (mid grey = 0, white = +1, black = -1); saturated
   author marks and label boxes masked and filled by linear interpolation across distance.
2. Resample a 0.38 m x 12 ns window centred on the bone (or host) column onto the A1 grid
   (96 traces), padding outside the panel with zero amplitude; A1 image steps without extra
   time gain (figures are already gained); 416 px.
3. The 25 main void-trained detectors; per image the highest-confidence box containing the
   centre column.
4. P1 detection (bone vs paired host), P2 box placement, P3 Cbase sign (polarity-referenced only).

    python -m src.models.a8_real_anchor   # results/tables/a8_real_anchor.csv + printed readout
"""

from __future__ import annotations

import csv
import json
from math import comb
from pathlib import Path

import numpy as np

from src.config import RESULTS_DIR

ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT / "src" / "data" / "a8_crops.json"
N_TRACES = 96  # A1: 96 traces at 4 mm
N_SAMPLES = 1200  # 10 ps, finer than any figure's pixel
SIZE = 416
SAT_MASK = 30  # max-min over RGB above this is an author's colour mark (data is grey)
INSET = 4  # px trimmed off each panel edge, so frame lines stay out


def label_boxes(sub: np.ndarray) -> np.ndarray:
    """Mask of white rectangular label boxes (author text boxes), filled to their bounding box."""
    from scipy import ndimage as ndi

    white = sub.min(2) >= 245
    closed = ndi.binary_closing(white, structure=np.ones((5, 5)), iterations=2)
    lab, _ = ndi.label(closed)
    out = np.zeros(white.shape, bool)
    for sl in ndi.find_objects(lab):
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        fill = closed[sl].mean()
        if h * w >= 2000 and w >= 2.5 * h and fill >= 0.6:
            out[sl] = True
    return out


def signed_panel(crop: dict) -> tuple[np.ndarray, np.ndarray]:
    """(signed amplitude, mask of filled pixels) for the crop's panel, in panel pixels."""
    from PIL import Image
    from scipy import ndimage as ndi

    rgb = np.asarray(Image.open(ROOT / crop["figure"]).convert("RGB")).astype(float)
    x0, y0, x1, y1 = crop["panel_px"]
    sub = rgb[y0 + INSET : y1 - INSET, x0 + INSET : x1 - INSET]
    mask = ndi.binary_dilation((sub.max(2) - sub.min(2)) > SAT_MASK, iterations=1)
    if crop.get("has_label_boxes"):
        mask |= ndi.binary_dilation(label_boxes(sub), iterations=2)
    amp = (sub.mean(2) - 127.5) / 127.5
    cols = np.arange(amp.shape[1])
    for i in range(amp.shape[0]):
        m = mask[i]
        if m.any() and (~m).sum() >= 2:
            amp[i, m] = np.interp(cols[m], cols[~m], amp[i, ~m])
    return amp, mask


def time_ns_of_row(crop: dict, rows: np.ndarray) -> np.ndarray:
    y = rows + crop["panel_px"][1] + INSET
    if crop["axis"] == "time":
        return (y - crop["t0_px"]) / crop["time_px_per_ns"]
    z = (y - crop["z0_px"]) / crop["depth_px_per_m"]
    return 2 * z / crop["v_m_per_ns"]


def row_of_time_ns(crop: dict, t_ns: np.ndarray) -> np.ndarray:
    if crop["axis"] == "time":
        y = crop["t0_px"] + t_ns * crop["time_px_per_ns"]
    else:
        y = crop["z0_px"] + t_ns * crop["v_m_per_ns"] / 2 * crop["depth_px_per_m"]
    return y - crop["panel_px"][1] - INSET


def col_of_dist_m(crop: dict, d: np.ndarray) -> np.ndarray:
    x = crop["dist0_px"] + (d - crop["dist0_m"]) * crop["dist_px_per_m"]
    return x - crop["panel_px"][0] - INSET


def window(crop: dict, amp: np.ndarray, centre_m: float, spec: dict) -> np.ndarray:
    """B-scan (N_SAMPLES, N_TRACES) on the A1 grid, centred on ``centre_m``."""
    from scipy.ndimage import map_coordinates

    half = spec["window_m"] / 2
    d = centre_m + np.linspace(-half, half, N_TRACES)
    t = np.linspace(0, spec["window_ns"], N_SAMPLES)
    rr, cc = np.meshgrid(row_of_time_ns(crop, t), col_of_dist_m(crop, d), indexing="ij")
    out = map_coordinates(amp, [rr, cc], order=1, mode="constant", cval=0.0)
    inside = (rr >= 0) & (rr <= amp.shape[0] - 1) & (cc >= 0) & (cc <= amp.shape[1] - 1)
    return np.where(inside, out, 0.0)


def to_image(bscan: np.ndarray) -> np.ndarray:
    from PIL import Image

    from src.data.process_gprmax_output import to_uint8_image

    img = to_uint8_image(bscan)  # no time gain: the figures are already gained
    return np.asarray(Image.fromarray(img).resize((SIZE, SIZE), Image.Resampling.BILINEAR))


def bone_top_ns(crop: dict) -> float:
    if "bone_top_ns" in crop:
        return float(crop["bone_top_ns"])
    return 2 * crop["bone_top_z_m"] / crop["v_m_per_ns"]


def sign_test_one_sided(wins: int, n: int) -> float:
    return sum(comb(n, k) for k in range(wins, n + 1)) / 2**n


def mf_sign(trace: np.ndarray, dt_ns: float, freq_mhz: float, lo: int, hi: int) -> int:
    """Sign of the strongest Ricker matched-filter response within samples [lo, hi)."""
    from src.data.forward_model_1d import ricker_wavelet
    from src.models.polarity_matched_filter import normalized_cross_correlation

    ncc = normalized_cross_correlation(trace, ricker_wavelet(freq_mhz, dt_ns, 4e3 / freq_mhz))
    k = lo + int(np.argmax(np.abs(ncc[lo:hi])))
    return int(np.sign(ncc[k]))


def relative_sign(bscan: np.ndarray, dt_ns: float, freq_mhz: float, t_top: float, col: int) -> int:
    """Sign of the event within T/2 of t_top on ``col``, relative to the direct wave's sign."""
    period = 1e3 / freq_mhz
    n_dw = int(1.5 * period / dt_ns)
    dw = int(
        np.sign(
            np.median(
                [mf_sign(bscan[:, j], dt_ns, freq_mhz, 0, n_dw) for j in range(bscan.shape[1])]
            )
        )
    )
    lo = max(int((t_top - period / 2) / dt_ns), 0)
    hi = int((t_top + period / 2) / dt_ns) + 1
    return mf_sign(bscan[:, col], dt_ns, freq_mhz, lo, hi) * dw


def a1_expected_sign() -> int:
    """Relative sign (top echo vs direct wave) of r > 0 targets in A1: 400 MHz dry sand voids."""
    from src.config import PROCESSED_DATA_DIR
    from src.data.process_gprmax_output import apex_point, merged_bscan_path, read_merged_bscan

    raw = PROCESSED_DATA_DIR / "synthetic" / "a1_full"
    signs = []
    for r in csv.DictReader((raw / "manifest.csv").open()):
        if r["target_type"] == "void" and r["freq_mhz"] == "400.0" and r["host_name"] == "dry_sand":
            b, dt = read_merged_bscan(merged_bscan_path(raw, Path(r["in_file"]).stem))
            ax, ay = apex_point(r, b.shape[0], dt)
            dt_ns = dt * 1e9
            signs.append(
                relative_sign(b, dt_ns, 400.0, ay * b.shape[0] * dt_ns, int(ax * b.shape[1]))
            )
    vals, counts = np.unique(signs, return_counts=True)
    print(
        f"A1 400 MHz dry sand voids, relative top sign: {dict(zip(vals.tolist(), counts.tolist()))}"
    )
    if len(counts) > 1 and counts.max() == counts.min():
        return 0  # tie: the A1 reference gives no expected sign
    return int(vals[np.argmax(counts)])


def main() -> None:
    import argparse

    from PIL import Image
    from ultralytics import YOLO

    from src.models.antenna_bscan_detect import best_in_column

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cond", default="void", help="detector set under results/transfer_cv")
    ap.add_argument("--suffix", default="", help="appended to the output table name")
    a = ap.parse_args()
    spec = json.loads(SPEC.read_text())
    local = ROOT / "data" / "external" / "a8_crops_local"
    local.mkdir(parents=True, exist_ok=True)
    images, bscans = {}, {}
    for crop in spec["crops"]:
        amp, mask = signed_panel(crop)
        for kind, centre in (("bone", crop["bone_m"]), ("host", crop["host_m"])):
            b = window(crop, amp, centre, spec)
            bscans[(crop["id"], kind)] = b
            images[(crop["id"], kind)] = to_image(b)
            Image.fromarray(images[(crop["id"], kind)]).save(local / f"{crop['id']}__{kind}.png")
        print(f"{crop['id']}: {mask.mean():.1%} of panel pixels filled")
    weights = sorted(
        (RESULTS_DIR / "transfer_cv" / a.cond).glob("fold*/seed*/train/weights/best.pt")
    )
    rows = []
    for w in weights:
        det = YOLO(str(w))
        for (cid, kind), img in images.items():
            rgb = np.repeat(img[..., None], 3, axis=2)
            res = det.predict(rgb, imgsz=SIZE, conf=0.001, device="cpu", verbose=False)[0]
            r = best_in_column(res, SIZE / 2)
            rows.append({"model": f"{w.parts[-5]}/{w.parts[-4]}", "crop": cid, "kind": kind} | r)
    out = RESULTS_DIR / "tables" / f"a8_real_anchor{a.suffix}.csv"
    with out.open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    def med(cid, kind, key="score"):
        return float(np.nanmedian([r[key] for r in rows if r["crop"] == cid and r["kind"] == kind]))

    print("\nP1 detection (median over 25 detectors, score in the bone / host column):")
    wins = 0
    for c in spec["crops"]:
        sb, sh = med(c["id"], "bone"), med(c["id"], "host")
        wins += sb > sh
        print(
            f"  {c['id']:12s} bone {sb:.3f}  host {sh:.3f}  "
            f"{'bone wins' if sb > sh else 'host wins'}"
        )
    n = len(spec["crops"])
    p = sign_test_one_sided(wins, n)
    ok = wins >= 0.75 * n and (n < 5 or p < 0.05)
    print(
        f"  bone wins {wins}/{n}, one-sided sign test p = {p:.3f} -> "
        f"{'supported' if ok else 'not supported'}"
    )

    print("\nP2 box placement (best in-column box vs the authors' bone top, T nominal):")
    for c in spec["crops"]:
        t_top, period = bone_top_ns(c), 1e3 / c["freq_mhz"]
        rs = [r for r in rows if r["crop"] == c["id"] and r["kind"] == "bone" and r["score"] > 0]
        near = sum(abs(r["top_ns"] - t_top) <= 0.5 * period for r in rs)
        slid = sum(r["top_ns"] - t_top >= 0.5 * period for r in rs)
        print(
            f"  {c['id']:12s} ({c['side']}) top {t_top:.2f} ns, T {period:.2f}: box top within T/2 "
            f"{near}/{len(rs)}, at least T/2 late {slid}/{len(rs)}, median box top "
            f"{med(c['id'], 'bone', 'top_ns'):.2f} ns"
        )
    print("  r < 0 half: untestable (no author-read r < 0 crop), as registered.")

    print("\nP3 Cbase sign (polarity-referenced crops only):")
    expected = a1_expected_sign()
    for c in spec["crops"]:
        if c["polarity_ref"].startswith("none"):
            continue
        b = bscans[(c["id"], "bone")]
        got = relative_sign(
            b, spec["window_ns"] / N_SAMPLES, c["freq_mhz"], bone_top_ns(c), N_TRACES // 2
        )
        if expected == 0:
            side = "indeterminate (the A1 reference sign is split)"
        else:
            side = "r > 0 (void-like)" if got == expected else "r < 0 (dense)"
        print(
            f"  {c['id']}: relative sign {got:+d} -> Cbase reads {side}; authors read {c['side']}"
        )
    print(f"\nwrote {out}; crop images (local only) in {local}")


if __name__ == "__main__":
    main()
