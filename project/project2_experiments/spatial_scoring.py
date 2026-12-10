"""Fixed image aggregation of unchanged AnomalyDINO patch distances."""
import numpy as np


def aggregate(grid):
    a = np.asarray(grid)
    if a.ndim != 2 or min(a.shape) < 3 or not np.isfinite(a).all():
        raise ValueError('Expected finite 2D patch grid at least 3x3')
    flat = a.ravel()
    count = max(1, int(len(flat) * .01))
    # Match official descending sort and NumPy mean precision for the baseline.
    top1 = float(np.sort(flat)[::-1][:count].mean())
    windows = np.lib.stride_tricks.sliding_window_view(a, (3, 3))
    local = windows.mean(axis=(-2, -1), dtype=np.float64)
    return {'top1': top1, 'max': float(flat.max()), 'local3': float(local.max())}


def image_auc(labels, scores):
    y, s = np.asarray(labels), np.asarray(scores, dtype=np.float64)
    if y.ndim != 1 or y.shape != s.shape or not np.isfinite(s).all():
        raise ValueError('Invalid labels/scores')
    if not np.isin(y, [0, 1]).all() or not 0 < y.sum() < len(y):
        raise ValueError('AUC requires both binary classes')
    order = np.argsort(s, kind='stable')
    values = s[order]
    starts = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1]
    ends = np.r_[starts[1:], len(s)]
    ranks = np.repeat((starts + 1 + ends) / 2, ends - starts)
    n1 = int(y.sum())
    return float((ranks[y[order] == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def operating_metrics(labels, scores, calibration):
    y, s = np.asarray(labels), np.asarray(scores)
    threshold = float(np.quantile(calibration, .95, method='linear'))
    fp = int(((y == 0) & (s > threshold)).sum())
    fn = int(((y == 1) & (s <= threshold)).sum())
    return dict(image_auroc=image_auc(y, s), threshold=threshold,
                false_positives=fp, false_negatives=fn,
                false_positive_rate=fp / int((y == 0).sum()),
                false_negative_rate=fn / int((y == 1).sum()))
