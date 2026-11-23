"""Protocol-v1 matching and calibration statistics. Undefined values become None."""
from fractions import Fraction

import numpy as np
from sklearn.metrics import roc_auc_score


def iou(box, others):
    others = np.asarray(others, dtype=float).reshape(-1, 4)
    lo = np.maximum(box[:2], others[:, :2])
    hi = np.minimum(box[2:], others[:, 2:])
    inter = np.maximum(0, hi-lo).prod(axis=1)
    union = np.prod(np.subtract(box[2:], box[:2])) + np.prod(others[:, 2:]-others[:, :2], axis=1) - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def match(boxes, truth):
    """Return matched XML-order target index per saved prediction (-1 means FP)."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 6)
    truth = np.asarray(truth, dtype=float).reshape(-1, 5)
    available = np.ones(len(truth), dtype=bool)
    indices = np.full(len(boxes), -1, dtype=int)
    for i in np.argsort(-boxes[:, 4], kind="stable"):
        eligible = np.flatnonzero(available & (truth[:, 4] == boxes[i, 5]))
        if len(eligible):
            overlaps = iou(boxes[i, :4], truth[eligible, :4])
            best = overlaps.argmax()
            if overlaps[best] >= .5:
                index = eligible[best]
                available[index] = False
                indices[i] = index
    return indices


def threshold_search(conf, tp, n_truth):
    best = None
    grid = []
    for t in range(1, 100):
        retained = conf >= t/100
        found = int(tp[retained].sum())
        n = int(retained.sum())
        f1 = Fraction(2*found, n + n_truth) if n+n_truth else None
        grid.append(dict(threshold=t/100, tp=found, fp=n-found, fn=n_truth-found,
                         f1=float(f1) if f1 is not None else None))
        if found and (best is None or (f1, t) > best):
            best = (f1, t)
    if best is None:
        raise ValueError("Protocol stop: no validation TP on threshold grid")
    return best[1]/100, grid


def ap101(ordered_tp, n_truth):
    if n_truth == 0:
        return None
    tp = np.cumsum(ordered_tp)
    precision = tp/np.arange(1, len(tp)+1)
    envelope = np.r_[np.maximum.accumulate(precision[::-1])[::-1], 0.]
    # Integer comparison avoids floating-point ambiguity at exact recall boundaries.
    indices = np.searchsorted(100*tp, np.arange(101)*n_truth, side="left")
    return float(envelope[indices].mean())


def brier(y, p):
    return float(np.mean((np.asarray(p)-np.asarray(y))**2)) if len(p) else None


def bin_stats(y, p, k, weights=None):
    edges = np.arange(k+1, dtype=float)/k
    ids = np.minimum(np.searchsorted(edges, p, side="right")-1, k-1)
    weights = np.ones(len(p), dtype=int) if weights is None else weights
    n = np.bincount(ids, weights=weights, minlength=k)
    scores = np.bincount(ids, weights=weights*p, minlength=k)
    hits = np.bincount(ids, weights=weights*y, minlength=k)
    ece = float(np.abs(scores-hits).sum()/n.sum()) if n.sum() else None
    return ece, [dict(lower=float(edges[i]), upper=float(edges[i+1]), n=int(n[i]),
                      mean_confidence=float(scores[i]/n[i]) if n[i] else None,
                      fraction_tp=float(hits[i]/n[i]) if n[i] else None) for i in range(k)]


def calibration_scores(y, p, weights=None):
    weights = np.ones(len(y), dtype=int) if weights is None else weights
    n = int(weights.sum())
    hits = int(weights @ y)
    bs = brier(y, p) if n and np.all(weights == 1) else (
        float(weights @ ((p-y)**2)/n) if n else None)
    auc = float(roc_auc_score(y, p, sample_weight=weights)) if 0 < hits < n else None
    return dict(brier=bs, ece10=bin_stats(y, p, 10, weights)[0],
                ece5=bin_stats(y, p, 5, weights)[0], auroc=auc)


def group_multiplicities(rng, n_groups):
    return np.bincount(rng.integers(n_groups, size=n_groups), minlength=n_groups)


def paired_bootstrap(all_groups, detection_groups, y, raw, calibrated, repetitions=1000):
    group_index = {g:i for i, g in enumerate(sorted(set(all_groups)))}
    ids = np.array([group_index[g] for g in detection_groups], dtype=int)
    rng = np.random.default_rng(2027)
    differences = {k: [] for k in ("brier", "ece10", "ece5", "auroc")}
    for _ in range(repetitions):
        weights = group_multiplicities(rng, len(group_index))[ids]
        a, b = (calibration_scores(y, p, weights) for p in (raw, calibrated))
        for key in differences:
            if a[key] is not None and b[key] is not None:
                differences[key].append(b[key]-a[key])
    return {key: dict(valid=len(values), total=repetitions, groups=len(group_index),
                      ci95=np.percentile(values, [2.5, 97.5], method="linear").tolist()
                      if len(values) >= 950 and len(group_index) >= 2 else None)
            for key, values in differences.items()}
