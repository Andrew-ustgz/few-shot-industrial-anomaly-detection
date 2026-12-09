"""Full uncached inference benchmark on fixed 1-shot seed 0, all test images."""
import gc
import json
from pathlib import Path
import threading
import time
import subprocess
import os
import argparse

import cv2
import faiss
import numpy as np
from PIL import Image
import psutil
import torch

from protocol import CATEGORIES, geometry, template_map, top_fraction
from run_experiments import ROOT, DATA, make_model, matching_reference, read_json, save_json, native_map, setting_dir
from src.utils import augment_image, dists2map
from src.post_eval import mean_top1p
from resource_monitor import ResourceMonitor


def benchmark(categories=CATEGORIES,methods=('template','anomalydino')):
    selections = read_json(ROOT / 'manifests' / 'references.json')
    records = []
    model = None
    faiss.omp_set_num_threads(4)
    for category in categories:
        selection = selections[f'{category}/1/0']
        images = read_json(ROOT / 'manifests' / f'{category}_data.json')['test']
        for method in methods:
            target = ROOT / 'provenance' / 'benchmarks' / f'{method}_{category}.json'
            if target.exists():
                previous=read_json(target)
                if previous.get('benchmark_revision')=='build_and_inference_v2':
                    records.append(previous)
                    continue
                save_json(ROOT/'provenance/benchmarks_before_memory_scope_fix'/target.name,previous)
            if method == 'anomalydino' and model is None:
                model = make_model()
                model.enabled = False
                model.write_cache = False
            if method == 'anomalydino':
                torch.cuda.reset_peak_memory_stats()
            monitor=ResourceMonitor(gpu=method=='anomalydino').start()
            start = time.perf_counter()
            if method == 'template':
                references = [geometry(Image.open(DATA / r['image'])) for r in selection['references']]
            else:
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
                gpu_resources = faiss.StandardGpuResources()
                index = faiss.GpuIndexFlatL2(gpu_resources, features.shape[1])
                index.add(features)
                torch.cuda.synchronize()
            bank_seconds = time.perf_counter() - start
            expected = {r['image']: r for r in read_json(setting_dir(method, category, 1, 0) / 'scores.json')}
            latencies = []
            max_score_difference = 0
            for row in images:
                if method == 'anomalydino':
                    torch.cuda.synchronize()
                start = time.perf_counter()
                if method == 'template':
                    rgb = Image.open(DATA / row['image']).convert('RGB')
                    query = geometry(rgb)
                    anomaly, nearest = template_map(query, [matching_reference(r, query.shape) for r in references])
                    score = top_fraction(anomaly)
                    native = cv2.resize(anomaly, (rgb.width, rgb.height), interpolation=cv2.INTER_LINEAR)
                else:
                    rgb = cv2.cvtColor(cv2.imread(str(DATA / row['image'])), cv2.COLOR_BGR2RGB)
                    tensor, grid = model.prepare_image(rgb)
                    tokens = model.extract_features(tensor)
                    mask = model.compute_background_mask(tokens, grid, threshold=10, masking_type=True)
                    tokens = tokens[mask].copy()
                    faiss.normalize_L2(tokens)
                    distances, matches = index.search(tokens, 1)
                    output = np.zeros(mask.shape, dtype=float)
                    output[mask] = (distances / 2).squeeze()
                    score = float(mean_top1p(output))
                    native = dists2map(output.reshape(grid), rgb.shape)
                    torch.cuda.synchronize()
                assert np.isfinite(native).all()
                latencies.append(time.perf_counter() - start)
                difference = abs(score - expected[row['image']]['score'])
                max_score_difference = max(max_score_difference, difference)
                assert difference < 5e-5, (method, row['image'], difference)
            monitor.finish()
            metrics = {'method': method, 'category': category, 'shot': 1, 'seed': 0, 'test_images': len(images),
                'full_inference_mean_seconds': float(np.mean(latencies)), 'full_inference_p95_seconds': float(np.quantile(latencies, .95)),
                'uncached_bank_seconds': bank_seconds, 'peak_rss_gib_sampled': monitor.peak_rss/2**30,
                'gpu_peak_allocated_gib': torch.cuda.max_memory_allocated()/2**30 if method == 'anomalydino' else 0,
                'gpu_process_peak_mib_sampled_200ms': monitor.peak_gpu_mib,
                'benchmark_revision':'build_and_inference_v2',
                'memory_scope':'bank construction and inference; excludes model loading and warmup',
                'max_abs_score_difference_vs_matrix': max_score_difference,
                'scope': 'all test images; file decode, geometry, feature extraction/PCA/FAISS for DINO, image scoring and native-resolution map reconstruction; excludes output file writing and AUROC sorting; caches disabled',
                'precision': 'float32 backbone/FAISS, float64 DINO map', 'batch_size': 1, 'faiss_location': 'GPU' if method == 'anomalydino' else 'not used',
                'latencies_seconds': latencies}
            save_json(target, metrics)
            records.append(metrics)
            print('BENCHMARK '+json.dumps({k:v for k,v in metrics.items() if k!='latencies_seconds'}), flush=True)
            gc.collect()
            if method=='anomalydino':
                del index,gpu_resources,features
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    all_records=[read_json(p) for p in (ROOT/'provenance/benchmarks').glob('*.json')]
    save_json(ROOT / 'provenance' / 'cost_benchmarks.json', [r for r in all_records if r.get('benchmark_revision')=='build_and_inference_v2'])


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--categories',nargs='+',choices=CATEGORIES,default=CATEGORIES)
    parser.add_argument('--methods',nargs='+',choices=['template','anomalydino'],default=['template','anomalydino'])
    arguments=parser.parse_args()
    benchmark(arguments.categories,arguments.methods)
