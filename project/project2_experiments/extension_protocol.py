"""Fixed sampling, calibration and aggregation for the exposed-data extension."""
import math
import numpy as np
from sklearn.metrics import roc_auc_score

CATEGORIES = ['macaroni1', 'macaroni2', 'pcb1', 'pcb2', 'pcb3', 'pcb4']
SHOTS = [1, 2, 4, 8]
SEEDS = list(range(10))
METHODS = ['template', 'sketch', 'anomalydino']
COUNTS = {'macaroni1': (900, 100, 100), 'macaroni2': (900, 100, 100),
          'pcb1': (904, 100, 100), 'pcb2': (901, 100, 100),
          'pcb3': (905, 101, 100), 'pcb4': (904, 101, 100)}
MEASURES = ['image_auroc', 'pixel_auroc', 'false_positive_rate', 'false_negative_rate']


def remaining_output_bytes(samples, completed):
    if len(samples)!=3 or {r['method'] for r in samples} != set(METHODS):
        raise ValueError('Need one measured smoke setting per method')
    counts = {m:sum(r['method']==m for r in completed) for m in METHODS}
    if any(n>240 for n in counts.values()) or any(r['method'] not in METHODS for r in completed):
        raise ValueError('Unexpected completed settings')
    return sum(r['output_bytes']*(240-counts[r['method']]) for r in samples)


def choose(names, shot, seed):
    names = sorted(names)
    if len(names) < 108 or len(set(names)) != len(names):
        raise ValueError('Need at least 108 unique normal training images')
    if shot not in SHOTS or seed not in SEEDS:
        raise ValueError('Setting is outside the frozen matrix')
    calibration, candidates = names[:100], names[100:]
    refs = np.random.default_rng(seed).permutation(candidates).tolist()[:shot]
    return calibration, refs


def calibrated_metrics(calibration, labels, scores):
    calibration = np.asarray(calibration, dtype=float)
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels)
    if calibration.shape != (100,) or not np.isfinite(calibration).all():
        raise ValueError('Exactly 100 finite normal calibration scores required')
    if scores.shape != labels.shape or not np.isfinite(scores).all() or set(labels.tolist()) != {0, 1}:
        raise ValueError('Finite raw scores and both test classes required')
    threshold = float(np.sort(calibration)[math.ceil(101 * .95) - 1])
    predicted = scores > threshold
    fp = int(predicted[labels == 0].sum())
    fn = int((~predicted[labels == 1]).sum())
    return dict(threshold=threshold, image_auroc=float(roc_auc_score(labels, scores)),
                false_positives=fp, false_negatives=fn,
                false_positive_rate=fp / int((labels == 0).sum()),
                false_negative_rate=fn / int((labels == 1).sum()))


def aggregate(rows, categories=CATEGORIES, shots=SHOTS):
    lookup = {(r['method'], r['category'], r['shot'], r['seed']): r for r in rows}
    expected = {(m, c, k, s) for m in METHODS for c in categories for k in shots for s in SEEDS}
    if len(lookup) != len(rows) or set(lookup) != expected:
        raise ValueError('Refuse incomplete, duplicate or unexpected matrix')
    def stats(values):
        return {f'{key}_{name}': float(fn([v[key] for v in values]))
                for key in MEASURES for name, fn in [('mean', np.mean), ('std', lambda a: np.std(a, ddof=1))]}
    per_category, macro, paired_category, paired_macro = [], [], [], []
    for k in shots:
        for m in METHODS:
            seed_means = []
            for c in categories:
                values = [lookup[m, c, k, s] for s in SEEDS]
                per_category.append(dict(method=m, category=c, shot=k, **stats(values)))
            for s in SEEDS:
                seed_means.append({key: np.mean([lookup[m, c, k, s][key] for c in categories]) for key in MEASURES})
            macro.append(dict(method=m, shot=k, **stats(seed_means)))
        differences = {}
        for c in categories:
            values = [{key: lookup['sketch', c, k, s][key] - lookup['template', c, k, s][key]
                       for key in MEASURES} for s in SEEDS]
            differences[c] = values
            paired_category.append(dict(category=c, shot=k, comparison='sketch-minus-template', **stats(values)))
        means = [{key: np.mean([differences[c][s][key] for c in categories]) for key in MEASURES} for s in SEEDS]
        paired_macro.append(dict(shot=k, comparison='sketch-minus-template', **stats(means)))
    return dict(per_category=per_category, macro=macro, paired_category=paired_category, paired_macro=paired_macro)
