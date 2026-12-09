"""Exact binary AUROC on CUDA: full float64 ranking with tied-score groups."""


def exact_auc_cuda(labels, scores, chunk_size=2_000_000):
    import numpy as np
    import torch
    assert len(labels) == len(scores) and len(labels) > 0
    y = torch.as_tensor(np.asarray(labels), device='cuda', dtype=torch.uint8)
    positive = int(y.sum().item())
    negative = len(labels) - positive
    assert positive > 0 and negative > 0
    values = torch.as_tensor(np.asarray(scores), device='cuda', dtype=torch.float64)
    assert bool(torch.isfinite(values).all())
    ordered, indices = torch.sort(values)
    del values
    cumulative_positive = y[indices].cumsum(0, dtype=torch.int64)
    del y, indices
    previous_positive = torch.zeros(1, device='cuda', dtype=torch.int64)
    previous_negative = torch.zeros_like(previous_positive)
    wins = torch.zeros((), device='cuda', dtype=torch.float64)
    count = ordered.numel()
    for start in range(0, count, chunk_size):
        end = min(start + chunk_size, count)
        if end < count:
            boundary = ordered[start:end] != ordered[start+1:end+1]
        else:
            boundary = torch.ones(end-start, dtype=torch.bool, device='cuda')
            boundary[:-1] = ordered[start:end-1] != ordered[start+1:end]
        group_end = boundary.nonzero().flatten() + start
        if not group_end.numel():
            continue
        tp = cumulative_positive[group_end]
        fp = group_end + 1 - tp
        previous_tp = torch.cat([previous_positive, tp[:-1]])
        previous_fp = torch.cat([previous_negative, fp[:-1]])
        wins += ((tp-previous_tp).double() * (previous_fp.double() + (fp-previous_fp).double()/2)).sum()
        previous_positive, previous_negative = tp[-1:], fp[-1:]
    result = float(wins.item() / (positive * negative))
    assert 0 <= result <= 1
    return result


def validate():
    import numpy as np
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(42)
    largest = 0
    for count in [5, 37, 1000, 100_003]:
        for tied in [False, True]:
            y = rng.integers(0, 2, size=count, dtype=np.uint8)
            y[:2] = [0, 1]
            scores = rng.normal(size=count)
            if tied:
                scores = np.round(scores, 1)
            expected = roc_auc_score(y, scores)
            actual = exact_auc_cuda(y, scores, chunk_size=31 if count<=1000 else 4096)
            largest = max(largest, abs(actual-expected))
            assert abs(actual-expected) < 1e-12, (actual, expected)
    print('Exact CUDA AUROC checked against sklearn with ties/chunk boundaries; max error',largest)


if __name__ == '__main__':
    validate()
