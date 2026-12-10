"""Read-only replay of 72 course settings; no feature extraction or test tuning."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import time

import numpy as np
from spatial_scoring import aggregate, operating_metrics

CATEGORIES = ['candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'pipe_fryum']
METHODS = ['top1', 'max', 'local3']
PROTOCOL = dict(study='exploratory; all test classes previously viewed',
    categories=CATEGORIES, shots=[1, 2, 4, 8], seeds=[0, 1, 2],
    input='unchanged official masked patch distances, before native resize/smoothing',
    top1='official highest max(1,floor(N*.01)) mean',
    max='single highest patch',
    local3='maximum valid 3x3 sliding window arithmetic mean, float64 accumulation',
    borders='valid windows only; original zero-masked patches retained',
    calibration='same 20 normal training images; linear 95th quantile; strict score>threshold',
    pixel_metric='inherited unchanged because pixel map is identical; no new pixel sorting',
    selection='original selections reused without modifications',
    tuning='no window sweep, per-class parameters, or test-label fitting')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def run(root, output):
    output.mkdir(parents=True, exist_ok=True)
    assert not (output / 'complete.json').exists(), 'Choose a new output for another run'
    code = {n: sha(Path(__file__).parent / n) for n in
            ['spatial_scoring.py', 'run_spatial_scoring.py', 'test_spatial_scoring.py']}
    frozen = dict(protocol=PROTOCOL, code_sha256=code, python=platform.python_version(),
                  numpy=np.__version__, created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    if (output / 'freeze.json').exists():
        prior = read(output / 'freeze.json')
        assert prior['protocol'] == PROTOCOL and prior['code_sha256'] == code
    else:
        write(output / 'freeze.json', frozen)
    metrics, hashes, changed = [], {}, []
    processed = 0
    max_error = 0.
    for category in CATEGORIES:
        for shot in [1, 2, 4, 8]:
            for seed in [0, 1, 2]:
                src = root / 'results/anomalydino' / category / f'shot{shot}_seed{seed}'
                dest = output / category / src.name
                old = read(src / 'metrics.json')
                rows = read(src / 'scores.json')
                selection = read(src / 'selection.json')
                for name in ['metrics.json', 'scores.json', 'selection.json']:
                    hashes[str((src / name).relative_to(root))] = sha(src / name)
                assert old['category'] == category and old['shot'] == shot and old['seed'] == seed
                reference_hash = hashlib.sha256(json.dumps(selection, sort_keys=True).encode()).hexdigest()
                assert old['reference_sha256'] == reference_hash
                assert len({r['image'] for r in rows}) == len(rows)
                assert len([r for r in rows if r['kind'] == 'calibration']) == 20
                data = read(root / 'manifests' / f'{category}_data.json')
                expected = {r['image']: r for r in data['test'] + selection['calibration']}
                assert set(expected) == {r['image'] for r in rows}
                assert not {r['image'] for r in selection['references']} & {r['image'] for r in selection['calibration']}
                rescored = []
                for row in rows:
                    assert row['label'] == expected[row['image']]['label']
                    path = (src / row['map']).resolve()
                    assert path.is_relative_to(src.resolve())
                    before = sha(path)
                    a = np.load(path, allow_pickle=False)
                    start = time.perf_counter()
                    scores = aggregate(a)
                    seconds = time.perf_counter() - start
                    assert sha(path) == before
                    hashes[str(path.relative_to(root.resolve()))] = before
                    error = abs(scores['top1'] - row['score'])
                    max_error = max(max_error, error)
                    assert error < 1e-7, (path, error)
                    rescored.append(dict(image=row['image'], label=row['label'], kind=row['kind'],
                        original_score=row['score'], scores=scores, map_sha256=before,
                        patch_shape=list(a.shape), aggregation_all_three_seconds=seconds))
                test = [r for r in rescored if r['kind'] != 'calibration']
                calibration = [r for r in rescored if r['kind'] == 'calibration']
                assert len(test) == old['test_images']
                setting_metrics = []
                for method in METHODS:
                    m = operating_metrics([r['label'] for r in test],
                        [r['scores'][method] for r in test], [r['scores'][method] for r in calibration])
                    m.update(category=category, shot=shot, seed=seed, method=method,
                        pixel_auroc=old['pixel_auroc'], pixel_auroc_inherited=True,
                        test_images=len(test), normal_test_images=sum(r['label'] == 0 for r in test),
                        anomalous_test_images=sum(r['label'] == 1 for r in test),
                        reference_sha256=reference_hash)
                    if method == 'top1':
                        for key in ['image_auroc', 'threshold', 'false_positives', 'false_negatives']:
                            assert abs(m[key] - old[key]) < (1e-7 if key == 'threshold' else 1e-12), (src, key)
                    setting_metrics.append(m)
                    metrics.append(m)
                thresholds = {m['method']: m['threshold'] for m in setting_metrics}
                for r in test:
                    predictions = {k: r['scores'][k] > thresholds[k] for k in METHODS}
                    if predictions['top1'] != predictions['local3']:
                        changed.append(dict(category=category, shot=shot, seed=seed,
                            image=r['image'], label=r['label'], predictions=predictions,
                            scores=r['scores'], thresholds=thresholds))
                write(dest / 'metrics.json', setting_metrics)
                write(dest / 'scores.json', rescored)
                write(dest / 'selection.json', selection)
                processed += 1
        write(output / 'progress.json', dict(settings=processed, category=category))
        print(f'Completed {category}: {processed}/72 settings', flush=True)
    summaries = []
    for method in METHODS:
        for shot in [1, 2, 4, 8]:
            summary = dict(method=method, shot=shot)
            for key in ['image_auroc', 'pixel_auroc', 'false_positive_rate', 'false_negative_rate']:
                seed_means = [float(np.mean([m[key] for m in metrics if m['method'] == method
                              and m['shot'] == shot and m['seed'] == seed])) for seed in [0, 1, 2]]
                summary[key + '_mean'] = float(np.mean(seed_means))
                summary[key + '_std_ddof1'] = float(np.std(seed_means, ddof=1))
            summaries.append(summary)
    # Recheck all source scores, metrics, selections and patch maps after evaluation.
    assert all(sha(root / p) == digest for p, digest in hashes.items())
    write(output / 'source_sha256.json', hashes)
    write(output / 'all_metrics.json', metrics)
    write(output / 'summary.json', summaries)
    write(output / 'changed_decisions.json', changed)
    write(output / 'complete.json', dict(settings=processed, method_settings=len(metrics),
        source_files_verified_unchanged=len(hashes), max_original_score_abs_error=max_error,
        code_sha256=code, pixel_maps_unchanged=True,
        completed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.root.resolve(), args.output.resolve())
