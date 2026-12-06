"""Statistics for the H1 transfer experiment (experiment_03 sections 1, 4 and 6).

What is here and why:

- ``ap50`` and ``recall_at_fppi``: single-class detection metrics computed from per-image boxes
  and scores. I compute them myself rather than taking the detector's own mAP so that the test
  set can be resampled: a bootstrap needs the metric as a function of which images are in.
- ``cluster_bootstrap``: the resampling unit is the **geometry cell**, not the image. Images of
  one cell are paired across the r sweep (same geometry, only eps differs), so they are not
  independent. Resampling cells keeps the pairing and gives honest intervals.
- Seeds: every bootstrap draw evaluates every seed on the same resampled cells and averages, so
  the interval is for the seed-mean (section 6: >= 5 seeds, mean and 95% bootstrap CI).
- Paired differences use the same draw for both conditions, so shared test variance cancels.
- ``h1b_mirror_difference`` and ``h1b_shape``: the amended H1b readouts (pooled mirror-pair
  difference D, and the hinge fit a + b+ |r| [r>0] + b- |r| [r<0] with its pre-set "sharp"
  reading).
- ``sign_test_one_sided``: H1d.

With grouped 5-fold CV (amendment A2), each seed's "run" is the pooled out-of-fold predictions:
every cell's images scored by the model of the round that held that cell out. The cell
bootstrap then covers all cells. It treats the 5 fold models of a seed as one detector, so the
interval covers test-cell sampling and seed variation, not variation between fold models on
the same cell, which CV cannot separate. This is the usual reading of pooled CV and is stated as
such in experiment_03.

Nothing here reads results or sets thresholds beyond what experiment_03 fixed: 0.10 for H1a and
H1b, 10,000 resamples, 95% intervals, b- <= 0.25 b+ for "sharp".
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

N_BOOT = 10_000
H1_MIN_EFFECT = 0.10
SHARP_RATIO = 0.25


# ---------------------------------------------------------------------------------------------
# Detection metrics
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ImageResult:
    """Detections and ground truth for one image. Boxes are (x1, y1, x2, y2)."""

    image_id: str
    cell: str
    gt: np.ndarray  # (n_gt, 4)
    boxes: np.ndarray  # (n_det, 4)
    scores: np.ndarray  # (n_det,)
    gt_pts: np.ndarray | None = None  # (n_gt, 2) apex points (x, y), for the column-hit metric


# Pass as iou_thr for the column hit (A4): the box contains the apex column and overlaps the
# label box in time.
HIT = "hit"


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix between box sets a (n, 4) and b (m, 4)."""
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


def _match(images: Sequence[ImageResult], iou_thr: float):
    """Greedy per-image matching by score. Returns (scores, is_tp, n_gt)."""
    scores, tps, n_gt = [], [], 0
    for im in images:
        gt = np.asarray(im.gt, float).reshape(-1, 4)
        n_gt += len(gt)
        order = np.argsort(-np.asarray(im.scores, float))
        boxes = np.asarray(im.boxes, float).reshape(-1, 4)[order]
        used = np.zeros(len(gt), bool)
        if iou_thr == HIT:
            pts = (
                np.zeros((0, 2))
                if im.gt_pts is None
                else np.asarray(im.gt_pts, float).reshape(-1, 2)
            )
            ious = (
                (boxes[:, None, 0] <= pts[None, :, 0])
                & (pts[None, :, 0] <= boxes[:, None, 2])
                & (
                    np.minimum(boxes[:, None, 3], gt[None, :, 3])
                    > np.maximum(boxes[:, None, 1], gt[None, :, 1])
                )
            ).astype(float)
            thr = 0.5
        else:
            ious = box_iou(boxes, gt) if len(gt) and len(boxes) else np.zeros((len(boxes), len(gt)))
            thr = iou_thr
        for k, s in enumerate(np.asarray(im.scores, float)[order]):
            j = int(np.argmax(ious[k])) if len(gt) and len(boxes) else -1
            hit = j >= 0 and ious[k, j] >= thr and not used[j]
            if hit:
                used[j] = True
            scores.append(s)
            tps.append(hit)
    return np.asarray(scores), np.asarray(tps, bool), n_gt


def ap50(images: Sequence[ImageResult], iou_thr: float | str = 0.5) -> float:
    """Single-class AP at IoU 0.5, all-point interpolation (VOC 2010+ / COCO style per class).

    ``iou_thr=HIT`` scores a detection as a hit when its box contains the target's apex column
    and overlaps the label box in time (amendment A4). That doesn't depend on how tall the box
    is or on which event of the target's response (top echo, lens-focused base echo) it sits on.

    Images with no ground truth (null and r = 0 targets) contribute false positives only.
    Returns nan when the set has no ground-truth boxes.
    """
    scores, tp, n_gt = _match(images, iou_thr)
    if n_gt == 0:
        return float("nan")
    if len(scores) == 0:
        return 0.0
    order = np.argsort(-scores, kind="stable")
    tp = tp[order]
    ctp = np.cumsum(tp)
    cfp = np.cumsum(~tp)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1)
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[0.0], precision, [0.0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def recall_at_fppi(images: Sequence[ImageResult], fppi: float = 0.1, iou_thr: float = 0.5) -> float:
    """Recall at the score threshold that gives at most *fppi* false positives per image."""
    scores, tp, n_gt = _match(images, iou_thr)
    if n_gt == 0:
        return float("nan")
    order = np.argsort(-scores, kind="stable")
    tp = tp[order]
    fp_allowed = fppi * len(images)
    cfp = np.cumsum(~tp)
    ok = cfp <= fp_allowed
    return float(np.cumsum(tp)[ok][-1] / n_gt) if ok.any() else 0.0


# ---------------------------------------------------------------------------------------------
# Cluster bootstrap over geometry cells, averaged over seeds
# ---------------------------------------------------------------------------------------------


def _by_cell(images: Sequence[ImageResult]) -> dict[str, list[ImageResult]]:
    out: dict[str, list[ImageResult]] = {}
    for im in images:
        out.setdefault(im.cell, []).append(im)
    return out


def _cells_draws(cells: list[str], n_boot: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, len(cells), size=(n_boot, len(cells)))


def _seed_mean(metric, runs: Sequence[Sequence[ImageResult]], cells, pick) -> float:
    vals = []
    for run in runs:
        bc = _by_cell(run)
        ims = [im for i in pick for im in bc.get(cells[i], [])]
        vals.append(metric(ims))
    return float(np.nanmean(vals))


class APMetric:
    """``ap50`` at one threshold, plus a batched path for cell-bootstrap draws.

    Matching (``_match``) is per image, so it doesn't depend on which cells a draw picks. Each run
    is matched once, its detections sorted by score once, and a draw becomes a vector of cell
    multiplicities. AP for every draw is then one weighted cumulative sum over that sorted list.
    Calling it on an image list is exactly ``ap50``. The batched values equal ``ap50`` on the
    resampled list (tests/test_transfer_stats.py), except that exact score ties between two
    different cells can be ordered differently, which no metric definition pins down anyway.
    """

    CHUNK = 256  # draws per block: bounds memory at CHUNK x n_detections floats

    def __init__(self, iou_thr: float | str = 0.5):
        self.iou_thr = iou_thr

    def __call__(self, images: Sequence[ImageResult]) -> float:
        return ap50(images, iou_thr=self.iou_thr)

    def _prep(self, run: Sequence[ImageResult], cells: list[str]):
        bc = _by_cell(run)
        tps, cidx, scores = [], [], []
        n_gt = np.zeros(len(cells))
        for ci, c in enumerate(cells):
            s, t, n = _match(bc.get(c, []), self.iou_thr)
            scores.append(s)
            tps.append(t)
            cidx.append(np.full(len(s), ci))
            n_gt[ci] = n
        s = np.concatenate(scores) if scores else np.zeros(0)
        order = np.argsort(-s, kind="stable")  # same tie rule as ap50
        tp = np.concatenate(tps).astype(float)[order] if tps else np.zeros(0)
        ci = np.concatenate(cidx)[order] if cidx else np.zeros(0, int)
        return tp, ci, n_gt

    def batch(
        self, run: Sequence[ImageResult], cells: list[str], weights: np.ndarray
    ) -> np.ndarray:
        """AP for each row of *weights* (draws x cells, cell multiplicities)."""
        tp, ci, n_gt_cell = self._prep(run, cells)
        n_gt = weights @ n_gt_cell
        out = np.full(len(weights), np.nan)
        if tp.size == 0:
            out[n_gt > 0] = 0.0
            return out
        fp = 1.0 - tp
        for a in range(0, len(weights), self.CHUNK):
            w = weights[a : a + self.CHUNK][:, ci]
            ctp = np.cumsum(w * tp, axis=1)
            cfp = np.cumsum(w * fp, axis=1)
            ng = n_gt[a : a + self.CHUNK, None]
            recall = ctp / np.where(ng > 0, ng, 1.0)
            precision = ctp / np.maximum(ctp + cfp, 1.0)
            b = len(w)
            mrec = np.hstack([np.zeros((b, 1)), recall, np.ones((b, 1))])
            mpre = np.hstack([np.zeros((b, 1)), precision, np.zeros((b, 1))])
            mpre = np.maximum.accumulate(mpre[:, ::-1], axis=1)[:, ::-1]
            ap = np.sum(np.diff(mrec, axis=1) * mpre[:, 1:], axis=1)
            out[a : a + self.CHUNK] = np.where(ng[:, 0] > 0, ap, np.nan)
        return out


class RecallAtFPPI(APMetric):
    """``recall_at_fppi`` with the same batched bootstrap path as ``APMetric``.

    The registered secondary metric (experiment_03 section 4): recall at the score threshold that
    allows ``fppi`` false positives per image. In a draw, the image count and the false positives
    both scale with each cell's multiplicity, so the threshold moves with the draw.
    """

    def __init__(self, iou_thr: float | str = 0.5, fppi: float = 0.1):
        super().__init__(iou_thr)
        self.fppi = fppi

    def __call__(self, images: Sequence[ImageResult]) -> float:
        return recall_at_fppi(images, fppi=self.fppi, iou_thr=self.iou_thr)

    def batch(
        self, run: Sequence[ImageResult], cells: list[str], weights: np.ndarray
    ) -> np.ndarray:
        tp, ci, n_gt_cell = self._prep(run, cells)
        bc = _by_cell(run)
        n_img_cell = np.array([len(bc.get(c, [])) for c in cells], float)
        n_gt = weights @ n_gt_cell
        allowed = self.fppi * (weights @ n_img_cell)
        out = np.full(len(weights), np.nan)
        if tp.size == 0:
            out[n_gt > 0] = 0.0
            return out
        fp = 1.0 - tp
        for a in range(0, len(weights), self.CHUNK):
            w = weights[a : a + self.CHUNK][:, ci]
            ctp = np.cumsum(w * tp, axis=1)
            cfp = np.cumsum(w * fp, axis=1)
            last = (cfp <= allowed[a : a + self.CHUNK, None]).sum(axis=1) - 1  # cfp is monotone
            got = np.where(last >= 0, ctp[np.arange(len(w)), np.maximum(last, 0)], 0.0)
            ng = n_gt[a : a + self.CHUNK]
            out[a : a + self.CHUNK] = np.where(ng > 0, got / np.where(ng > 0, ng, 1.0), np.nan)
        return out


def _weights(draws: np.ndarray, n_cells: int) -> np.ndarray:
    w = np.zeros((len(draws), n_cells))
    np.add.at(w, (np.repeat(np.arange(len(draws)), draws.shape[1]), draws.ravel()), 1.0)
    return w


def _seed_means(
    metric, runs: Sequence[Sequence[ImageResult]], cells, draws: np.ndarray
) -> np.ndarray:
    """``_seed_mean`` for every draw at once; batched when *metric* is an ``APMetric``."""
    if not isinstance(metric, APMetric):
        return np.array([_seed_mean(metric, runs, cells, d) for d in draws])
    w = _weights(draws, len(cells))
    vals = np.vstack([metric.batch(run, cells, w) for run in runs])
    with np.errstate(all="ignore"):
        allnan = np.all(np.isnan(vals), axis=0)
        m = np.nanmean(np.where(allnan[None, :], 0.0, vals), axis=0)
    return np.where(allnan, np.nan, m)


@dataclass(frozen=True)
class Estimate:
    point: float
    lo: float
    hi: float

    @property
    def excludes_zero(self) -> bool:
        return self.lo > 0 or self.hi < 0


def cluster_bootstrap(
    runs: Sequence[Sequence[ImageResult]],
    metric: Callable[[Sequence[ImageResult]], float] = ap50,
    n_boot: int = N_BOOT,
    seed: int = 0,
    alpha: float = 0.05,
) -> Estimate:
    """Seed-mean metric with a percentile CI from resampling geometry cells.

    *runs* holds one list of ImageResult per training seed, all on the same test cells.
    """
    cells = sorted({im.cell for im in runs[0]})
    point = _seed_mean(metric, runs, cells, range(len(cells)))
    draws = _cells_draws(cells, n_boot, seed)
    boots = _seed_means(metric, runs, cells, draws)
    lo, hi = np.nanpercentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return Estimate(point, float(lo), float(hi))


def paired_difference(
    runs_a: Sequence[Sequence[ImageResult]],
    runs_b: Sequence[Sequence[ImageResult]],
    metric: Callable[[Sequence[ImageResult]], float] = ap50,
    n_boot: int = N_BOOT,
    seed: int = 0,
    alpha: float = 0.05,
) -> Estimate:
    """metric(a) - metric(b), both seed-means, with the same cell draw for both sides.

    a and b may be different conditions on the same test cells (H1a, H1c) or the same detector
    on two target values of the same cells (H1b mirror pairs). Cells must match.
    """
    cells = sorted({im.cell for im in runs_a[0]})
    if cells != sorted({im.cell for im in runs_b[0]}):
        raise ValueError("paired difference needs the same test cells on both sides")
    full = range(len(cells))
    point = _seed_mean(metric, runs_a, cells, full) - _seed_mean(metric, runs_b, cells, full)
    draws = _cells_draws(cells, n_boot, seed)
    boots = _seed_means(metric, runs_a, cells, draws) - _seed_means(metric, runs_b, cells, draws)
    lo, hi = np.nanpercentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return Estimate(point, float(lo), float(hi))


def supported(est: Estimate, min_effect: float = H1_MIN_EFFECT) -> bool:
    """The experiment_03 rule for H1a/H1b: effect >= 0.10 and the CI excludes 0."""
    return est.point >= min_effect and est.lo > 0


# ---------------------------------------------------------------------------------------------
# H1b readouts on the r sweep
# ---------------------------------------------------------------------------------------------


def h1b_mirror_difference(
    runs_by_r: dict[float, Sequence[Sequence[ImageResult]]],
    abs_rs: Sequence[float] = (0.10, 0.20, 0.30),
    metric: Callable[[Sequence[ImageResult]], float] = ap50,
    n_boot: int = N_BOOT,
    seed: int = 0,
    alpha: float = 0.05,
) -> Estimate:
    """D = mean over mirror pairs of metric(+|r|) - metric(-|r|), one shared cell draw.

    *runs_by_r* maps signed r to the per-seed test results of the void-trained detector. Pool
    hosts by passing their images together (cell ids are unique across hosts).
    """
    cells = sorted({im.cell for im in runs_by_r[abs_rs[0]][0]})

    def d_of(pick) -> float:
        return float(
            np.mean(
                [
                    _seed_mean(metric, runs_by_r[a], cells, pick)
                    - _seed_mean(metric, runs_by_r[-a], cells, pick)
                    for a in abs_rs
                ]
            )
        )

    point = d_of(range(len(cells)))
    draws = _cells_draws(cells, n_boot, seed)
    boots = np.mean(
        [
            _seed_means(metric, runs_by_r[a], cells, draws)
            - _seed_means(metric, runs_by_r[-a], cells, draws)
            for a in abs_rs
        ],
        axis=0,
    )
    lo, hi = np.nanpercentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return Estimate(point, float(lo), float(hi))


def hinge_fit(rs: np.ndarray, ys: np.ndarray) -> tuple[float, float, float]:
    """Least squares y = a + b_pos |r| [r > 0] + b_neg |r| [r < 0]. Returns (a, b_pos, b_neg).

    Reading for a void-trained detector: on the void side (r > 0) more contrast should help, so
    b_pos > 0. If polarity is what matters, the inverted side gains little or nothing from more
    contrast, so b_neg is near 0 (or below). Raw slopes, compared as experiment_03 writes them.
    """
    rs = np.asarray(rs, float)
    x = np.column_stack([np.ones_like(rs), np.where(rs > 0, rs, 0.0), np.where(rs < 0, -rs, 0.0)])
    coef, *_ = np.linalg.lstsq(x, np.asarray(ys, float), rcond=None)
    return float(coef[0]), float(coef[1]), float(coef[2])


def h1b_shape(
    runs_by_r: dict[float, Sequence[Sequence[ImageResult]]],
    metric: Callable[[Sequence[ImageResult]], float] = ap50,
    n_boot: int = N_BOOT,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Hinge fit over the sweep with cell-bootstrap CIs and the pre-set reading.

    "sharp": b+ CI excludes 0 and (b- CI includes 0 or b- <= 0.25 b+).
    "gradual": the b+ and b- CIs overlap. Both can be false (then it's reported as neither).
    r = 0 (null) has no ground truth and is left out of the fit.
    """
    rs = sorted(r for r in runs_by_r if r != 0)
    cells = sorted({im.cell for im in runs_by_r[rs[0]][0]})

    def fit(pick):
        ys = [_seed_mean(metric, runs_by_r[r], cells, pick) for r in rs]
        return hinge_fit(np.array(rs), np.array(ys))

    a, bp, bn = fit(range(len(cells)))
    draws = _cells_draws(cells, n_boot, seed)
    ys = np.vstack([_seed_means(metric, runs_by_r[r], cells, draws) for r in rs])  # r x draws
    boots = np.array([hinge_fit(np.array(rs), ys[:, k]) for k in range(ys.shape[1])])
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    bp_ci = tuple(float(v) for v in np.nanpercentile(boots[:, 1], q))
    bn_ci = tuple(float(v) for v in np.nanpercentile(boots[:, 2], q))
    bp_excl = bp_ci[0] > 0 or bp_ci[1] < 0
    bn_incl = bn_ci[0] <= 0 <= bn_ci[1]
    sharp = bp_excl and (bn_incl or bn <= SHARP_RATIO * bp)
    gradual = not (bp_ci[1] < bn_ci[0] or bn_ci[1] < bp_ci[0])
    return {
        "a": a,
        "b_pos": bp,
        "b_neg": bn,
        "b_pos_ci": bp_ci,
        "b_neg_ci": bn_ci,
        "sharp": bool(sharp),
        "gradual": bool(gradual),
    }


# ---------------------------------------------------------------------------------------------
# H1d
# ---------------------------------------------------------------------------------------------


def sign_test_one_sided(diffs: Sequence[float]) -> tuple[int, int, float]:
    """One-sided sign test for median(diff) > 0. Ties dropped. Returns (n_pos, n, p)."""
    d = [x for x in diffs if x != 0]
    n, k = len(d), sum(x > 0 for x in d)
    p = sum(math.comb(n, i) for i in range(k, n + 1)) / 2**n if n else 1.0
    return k, n, float(p)
