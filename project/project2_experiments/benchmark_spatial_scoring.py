"""Uncached common DINO pipeline with separately timed image aggregators.

Each reported variant is common measured work plus its measured aggregation.
This avoids comparing sequential GPU runs under changing shared-server load.
"""
import os
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(os.environ['SPATIAL_EXPERIMENT_ROOT']).resolve()
sys.path.insert(0, str(ROOT))
from run_experiments import make_model, DATA, read_json, save_json
from protocol import CATEGORIES
from resource_monitor import ResourceMonitor
from src.utils import augment_image, dists2map
from src.post_eval import mean_top1p
import cv2
import faiss
import torch


def benchmark():
    out = ROOT / 'results/spatial_pooling_20261210'
    model = make_model()
    model.enabled = False
    model.write_cache = False
    faiss.omp_set_num_threads(4)
    results = []
    for category in CATEGORIES:
        selection = read_json(ROOT / f'results/anomalydino/{category}/shot1_seed0/selection.json')
        expected = {r['image']: r for r in read_json(out / category / 'shot1_seed0/scores.json')}
        images = read_json(ROOT / f'manifests/{category}_data.json')['test']
        torch.cuda.reset_peak_memory_stats()
        monitor = ResourceMonitor(gpu=True).start()
        start = time.perf_counter()
        features = []
        for row in selection['references']:
            rgb = cv2.cvtColor(cv2.imread(str(DATA / row['image'])), cv2.COLOR_BGR2RGB)
            for augmented in augment_image(rgb):
                tensor, grid = model.prepare_image(augmented)
                tokens = model.extract_features(tensor)
                mask = model.compute_background_mask(tokens, grid, threshold=10, masking_type=False)
                features.append(tokens[mask])
        features = np.concatenate(features).astype(np.float32)
        faiss.normalize_L2(features)
        resources = faiss.StandardGpuResources()
        index = faiss.GpuIndexFlatL2(resources, features.shape[1])
        index.add(features)
        torch.cuda.synchronize()
        bank_seconds = time.perf_counter() - start
        latencies, error = [], 0.
        for row in images:
            torch.cuda.synchronize()
            start = time.perf_counter()
            rgb = cv2.cvtColor(cv2.imread(str(DATA / row['image'])), cv2.COLOR_BGR2RGB)
            tensor, grid = model.prepare_image(rgb)
            tokens = model.extract_features(tensor)
            mask = model.compute_background_mask(tokens, grid, threshold=10, masking_type=True)
            tokens = tokens[mask].copy()
            faiss.normalize_L2(tokens)
            distances, _ = index.search(tokens, 1)
            output = np.zeros(mask.shape, dtype=float)
            output[mask] = (distances / 2).squeeze()
            patch = output.reshape(grid)
            torch.cuda.synchronize()
            pre = time.perf_counter() - start
            score_times, scores = {}, {}
            functions = {'top1': lambda: float(mean_top1p(output)),
                         'max': lambda: float(output.max()),
                         'local3': lambda: float(np.lib.stride_tricks.sliding_window_view(patch, (3, 3)).mean(axis=(-2, -1), dtype=np.float64).max())}
            for name, fn in functions.items():
                begin = time.perf_counter()
                scores[name] = fn()
                score_times[name] = time.perf_counter() - begin
                diff = abs(scores[name] - expected[row['image']]['scores'][name])
                error = max(error, diff)
                assert diff < 5e-5, (category, row['image'], name, diff)
            start = time.perf_counter()
            native = dists2map(patch, rgb.shape)
            assert np.isfinite(native).all()
            torch.cuda.synchronize()
            common = pre + time.perf_counter() - start
            latencies.append(dict(image=row['image'], common_seconds=common, aggregation_seconds=score_times))
        monitor.finish()
        result = dict(category=category, shot=1, seed=0, test_images=len(images),
            bank_seconds=bank_seconds, max_score_abs_error=error,
            gpu_peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
            gpu_process_peak_mib_sampled=monitor.peak_gpu_mib,
            mean_full_seconds={k: float(np.mean([r['common_seconds'] + r['aggregation_seconds'][k] for r in latencies])) for k in functions},
            mean_aggregation_seconds={k: float(np.mean([r['aggregation_seconds'][k] for r in latencies])) for k in functions},
            latencies=latencies,
            scope='uncached decode, geometry, frozen backbone, PCA, GPU exact FAISS, aggregation, native map; shared measured common path plus separately timed aggregator; excludes writes and AUROC',
            hardware='RTX A6000 shared server; paired common path; not independent full reruns',
            precision='float32 features/FAISS; float64 patch and local mean', caches_enabled=False)
        save_json(out / 'cost' / f'{category}.json', result)
        results.append(result)
        print('Cost complete: ' + category, flush=True)
        del index, resources, features
        torch.cuda.empty_cache()
    save_json(out / 'cost_summary.json', dict(categories=results,
        equal_class_mean_full_seconds={k: float(np.mean([r['mean_full_seconds'][k] for r in results])) for k in functions},
        equal_class_mean_aggregation_seconds={k: float(np.mean([r['mean_aggregation_seconds'][k] for r in results])) for k in functions}))


if __name__ == '__main__':
    benchmark()
