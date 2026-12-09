"""Course Part 1/2 runner. Official algorithm is called unchanged; protocol is external."""
import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image
import psutil
from sklearn.metrics import roc_auc_score

from protocol import CATEGORIES, SHOTS, SEEDS, COUNTS, COMMIT, geometry, template_map, top_fraction, choose_references, validate_reference_sets, sha256

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / '1cls'
OFFICIAL = ROOT / 'official' / 'AnomalyDINO'
sys.path.insert(0, str(OFFICIAL))


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    temp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def link(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        assert target.resolve() == source.resolve()
    elif not target.exists():
        target.symlink_to(source.resolve(), target_is_directory=source.is_dir())


def prepare():
    source = ROOT / 'data' / 'VisA'
    split = ROOT / 'data' / '1cls.csv'
    rows = list(csv.DictReader(split.open()))
    selected = [row for row in rows if row['object'] in CATEGORIES]
    manifests = {category: [] for category in CATEGORIES}
    for row in selected:
        category = row['object']
        normal = row['label'] == 'normal'
        subset = 'good' if normal else 'bad'
        raw = source / row['image']
        assert raw.exists(), raw
        image = Image.open(raw)
        image.verify()
        image = Image.open(raw)
        width, height = image.size
        relative = Path(category) / row['split'] / subset / raw.name
        link(raw, DATA / relative)
        mask_relative = None
        if not normal:
            original = np.asarray(Image.open(source / row['mask']))
            assert original.shape[:2] == (height, width), row
            if original.ndim == 3:
                original = original.max(axis=2)
            binary = (original > 0).astype(np.uint8) * 255
            assert binary.any(), row
            mask_relative = Path(category) / 'ground_truth' / 'bad' / (raw.stem + '.png')
            destination = DATA / mask_relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                Image.fromarray(binary).save(destination)
            assert np.array_equal(np.asarray(Image.open(destination)), binary)
        manifests[category].append({'image': relative.as_posix(), 'mask': mask_relative.as_posix() if mask_relative else None,
                                    'label': int(not normal), 'split': row['split'], 'shape': [height, width], 'sha256': sha256(raw)})
    references = {}
    for category, records in manifests.items():
        train = sorted([r for r in records if r['split'] == 'train'], key=lambda x: x['image'])
        tests = sorted([r for r in records if r['split'] == 'test'], key=lambda x: x['image'])
        assert (len(train), sum(r['label'] == 0 for r in tests), sum(r['label'] == 1 for r in tests)) == COUNTS[category]
        names = [Path(r['image']).name for r in train]
        by_name = {Path(r['image']).name: r for r in train}
        for shot in SHOTS:
            for seed in SEEDS:
                calibration, names_ref = choose_references(names, shot, seed)
                validate_reference_sets(names, calibration, names_ref, names_ref)
                references[f'{category}/{shot}/{seed}'] = {'category': category, 'shot': shot, 'seed': seed,
                    'calibration': [by_name[n] for n in calibration], 'references': [by_name[n] for n in names_ref]}
        save_json(ROOT / 'manifests' / f'{category}_data.json', {'train': train, 'test': tests})
    save_json(ROOT / 'manifests' / 'references.json', references)
    freeze = {'protocol_sha256': sha256(ROOT / 'frozen_protocol.json'), 'references_sha256': sha256(ROOT / 'manifests' / 'references.json'),
              'source_split_sha256': sha256(split), 'anomalydino_commit': COMMIT,
              'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
              'script_sha256': {p.name: sha256(p) for p in [ROOT / 'protocol.py', ROOT / 'run_experiments.py']}}
    freeze_path = ROOT / 'provenance' / 'before_test_freeze.json'
    if freeze_path.exists():
        previous = read_json(freeze_path)
        for key in ['protocol_sha256','references_sha256','source_split_sha256','anomalydino_commit']:
            assert previous[key] == freeze[key], f'Frozen protocol changed: {key}'
    else:
        save_json(freeze_path, freeze)
    print('PREPARED six categories, shared references, calibration exclusions and pre-test protocol', flush=True)


@lru_cache(maxsize=64)
def rgb_input(relative):
    return geometry(Image.open(DATA / relative))


def matching_reference(reference, shape):
    if reference.shape[:2] == shape[:2]:
        return reference
    # Only needed when native aspect ratios differ within a product category.
    return np.clip(np.stack([cv2.resize(reference[:, :, c], (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC) for c in range(3)], axis=2), 0, 1)


def make_model():
    import torch
    from src.backbones import DINOv2Wrapper
    torch.set_num_threads(4)
    original = torch.hub.load
    local_repo = ROOT / 'official' / 'dinov2'
    try:
        torch.hub.load = lambda repo, name, **kwargs: original(str(local_repo), name, source='local')
        model = DINOv2Wrapper('dinov2_vits14', 'cuda:0', smaller_edge_size=448)
    finally:
        torch.hub.load = original
    model.model.requires_grad_(False)
    image = sorted((DATA / 'cashew' / 'train' / 'good').glob('*'))[20]
    for _ in range(25):
        tensor, grid = model.prepare_image(str(image))
        model.extract_features(tensor)
    torch.cuda.synchronize()
    # Direct check that the template geometry is identical to official preprocessing.
    actual = geometry(Image.open(image))
    restored = tensor.numpy().transpose(1, 2, 0) * np.array([.229, .224, .225]) + np.array([.485, .456, .406])
    assert actual.shape == restored.shape and np.max(np.abs(actual - restored)) < 2e-7
    return CachedModel(model)


class CachedModel:
    def __init__(self, model):
        self.base = model
        self.device = model.device
        self.enabled = True
        self.write_cache = True
        self.feature_seconds = []
        self.hits = 0
        self.misses = 0
        (ROOT / 'cache' / 'features').mkdir(parents=True, exist_ok=True)
        (ROOT / 'cache' / 'masks').mkdir(parents=True, exist_ok=True)
        from execution_identity import model_payload, signature
        cache_identity=signature(model_payload())
        marker=ROOT/'cache/model_identity.json'
        if marker.exists():
            assert read_json(marker)['signature']==cache_identity,'Model cache identity changed; use a new cache directory'
        else:
            assert not list((ROOT/'cache/features').glob('*.npy')),'Existing cache needs an explicit provenance audit'
            save_json(marker,{'signature':cache_identity,'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())})

    def __getattr__(self, key):
        return getattr(self.base, key)

    def extract_features(self, tensor):
        import torch
        digest = hashlib.sha256(tensor.numpy().tobytes()).hexdigest()
        path = ROOT / 'cache' / 'features' / (digest + '.npy')
        if self.enabled and path.exists():
            self.hits += 1
            return np.load(path).copy()
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = self.base.extract_features(tensor)
        torch.cuda.synchronize()
        self.feature_seconds.append(time.perf_counter() - start)
        self.misses += 1
        if self.write_cache:
            temp=path.with_suffix('.tmp')
            with temp.open('wb') as handle:np.save(handle,result)
            temp.replace(path)
        return result.copy()

    def compute_background_mask(self, features, grid_size, threshold=10, masking_type=False, **kwargs):
        key = hashlib.sha256(features.tobytes() + str((grid_size, threshold, masking_type, kwargs)).encode()).hexdigest()
        path = ROOT / 'cache' / 'masks' / (key + '.npy')
        if self.enabled and path.exists():
            return np.load(path).copy()
        state = np.random.get_state()
        np.random.seed(int(key[:8], 16))
        try:
            result = self.base.compute_background_mask(features, grid_size, threshold=threshold, masking_type=masking_type, **kwargs)
        finally:
            np.random.set_state(state)
        if self.write_cache:
            temp=path.with_suffix('.tmp')
            with temp.open('wb') as handle:np.save(handle,result)
            temp.replace(path)
        return result


def setup_view(selection):
    category, shot, seed = selection['category'], selection['shot'], selection['seed']
    view = ROOT / 'data' / 'views' / f'{category}_{shot}_{seed}'
    for item in selection['references']:
        link(DATA / item['image'], view / category / 'train' / 'good' / Path(item['image']).name)
    for subset in ['good', 'bad']:
        link(DATA / category / 'test' / subset, view / category / 'test' / subset)
    for item in selection['calibration']:
        link(DATA / item['image'], view / category / 'test' / 'calibration' / Path(item['image']).name)
    names = sorted(p.name for p in (view / category / 'train' / 'good').iterdir())
    assert names == sorted(Path(x['image']).name for x in selection['references'])
    return view


def setting_dir(method, category, shot, seed):
    return ROOT / 'results' / method / category / f'shot{shot}_seed{seed}'


def template_run(selection, directory, records):
    start = time.perf_counter()
    references = [rgb_input(r['image']) for r in selection['references']]
    bank_time = time.perf_counter() - start
    outputs = []
    for item in records:
        start = time.perf_counter()
        query = rgb_input(item['image'])
        refs = [matching_reference(r, query.shape) for r in references]
        anomaly, nearest = template_map(query, refs)
        score = top_fraction(anomaly)
        elapsed = time.perf_counter() - start
        kind = 'calibration' if item['split'] == 'train' else ('bad' if item['label'] else 'good')
        relative = f'maps/{kind}/{Path(item["image"]).stem}.npz'
        path = directory / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, anomaly=anomaly)
        outputs.append({'image': item['image'], 'kind': kind, 'label': item['label'], 'score': score,
                        'map': relative, 'nearest_reference': selection['references'][nearest]['image'],
                        'cached_pipeline_seconds': elapsed})
    return outputs, bank_time


def dino_run(model, selection, directory, records):
    import faiss
    from src.detection import run_anomaly_detection
    faiss.omp_set_num_threads(4)
    view = setup_view(selection)
    scores, bank_time, inference = run_anomaly_detection(model, selection['category'], str(view), -1,
        {selection['category']: ['bad', 'calibration']}, str(directory), save_examples=False,
        masking=True, mask_ref_images=False, rotation=True, knn_metric='L2_normalized',
        knn_neighbors=1, faiss_on_cpu=False, seed=selection['seed'], save_patch_dists=True, save_tiffs=False)
    outputs = []
    for item in records:
        kind = 'calibration' if item['split'] == 'train' else ('bad' if item['label'] else 'good')
        sample = kind + '/' + Path(item['image']).name
        relative = f'anomaly_maps/seed={selection["seed"]}/{selection["category"]}/test/{kind}/{Path(item["image"]).stem}.npy'
        assert (directory / relative).exists()
        outputs.append({'image': item['image'], 'kind': kind, 'label': item['label'], 'score': float(scores[sample]),
                        'map': relative, 'cached_pipeline_seconds': float(inference[sample])})
    assert len(scores) == len(records)
    return outputs, bank_time


def native_map(method, path, shape):
    if method == 'template':
        with np.load(path) as data:
            return cv2.resize(data['anomaly'], (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR).astype(np.float64)
    from src.utils import dists2map
    return dists2map(np.load(path), shape)


def evaluate(method, directory, outputs, records):
    lookup = {r['image']: r for r in records}
    assert len(lookup) == len(records)
    test = [r for r in outputs if r['kind'] != 'calibration']
    assert {r['image'] for r in test} == {r['image'] for r in records if r['split'] == 'test'}
    total = sum(int(np.prod(lookup[r['image']]['shape'])) for r in test)
    scores_file, labels_file = directory / '_pixel_scores.dat', directory / '_pixel_labels.dat'
    scores = np.memmap(scores_file, dtype=np.float64, mode='w+', shape=(total,))
    labels = np.memmap(labels_file, dtype=np.uint8, mode='w+', shape=(total,))
    offset = 0
    for row in test:
        item = lookup[row['image']]
        anomaly = native_map(method, directory / row['map'], item['shape'])
        mask = np.asarray(Image.open(DATA / item['mask'])) > 0 if item['mask'] else np.zeros(item['shape'], bool)
        assert anomaly.shape == mask.shape == tuple(item['shape'])
        assert np.isfinite(anomaly).all()
        assert bool(mask.any()) == bool(item['label'])
        count = mask.size
        scores[offset:offset+count] = anomaly.ravel()
        labels[offset:offset+count] = mask.ravel()
        offset += count
    assert offset == total
    start = time.perf_counter()
    torch_module = sys.modules.get('torch')
    reference_error = None
    if torch_module is not None and torch_module.cuda.is_available():
        from exact_auc import exact_auc_cuda
        pixel_auc = exact_auc_cuda(labels, scores)
        backend = 'exact CUDA float64 ranks, tie-aware; validated against sklearn'
        if method == 'anomalydino' and directory.parent.name == 'cashew' and directory.name == 'shot1_seed0':
            reference_auc = float(roc_auc_score(labels,scores))
            reference_error = abs(reference_auc-pixel_auc)
            assert reference_error < 1e-12
    else:
        pixel_auc = float(roc_auc_score(labels, scores))
        backend = 'sklearn.metrics.roc_auc_score CPU'
    pixel_metric_seconds = time.perf_counter() - start
    image_auc = float(roc_auc_score([r['label'] for r in test], [r['score'] for r in test]))
    del scores, labels
    gc.collect()
    scores_file.unlink()
    labels_file.unlink()
    calibration = [r['score'] for r in outputs if r['kind'] == 'calibration']
    assert len(calibration) == 20
    threshold = float(np.quantile(calibration, .95, method='linear'))
    for row in outputs:
        row['prediction'] = 'NG' if row['score'] > threshold else 'OK'
    negatives = [r for r in test if not r['label']]
    positives = [r for r in test if r['label']]
    return {'image_auroc': image_auc, 'pixel_auroc': pixel_auc, 'test_images': len(test), 'evaluated_pixels': total,
            'normal_test_images': len(negatives), 'anomalous_test_images': len(positives), 'threshold': threshold,
            'false_positives': sum(r['prediction'] == 'NG' for r in negatives),
            'false_negatives': sum(r['prediction'] == 'OK' for r in positives), 'pixel_metric_seconds': pixel_metric_seconds,
            'pixel_auc_backend': backend, 'full_native_sklearn_abs_error': reference_error}


def run(stage, methods=('template', 'anomalydino')):
    torch = None
    if 'anomalydino' in methods:
        import torch
    import fcntl
    lock = (ROOT / 'provenance' / 'runner.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    lock.write(str(os.getpid()))
    lock.flush()
    freeze = read_json(ROOT / 'provenance' / 'before_test_freeze.json')
    assert freeze['protocol_sha256'] == sha256(ROOT / 'frozen_protocol.json')
    assert freeze['references_sha256'] == sha256(ROOT / 'manifests' / 'references.json')
    selections = read_json(ROOT / 'manifests' / 'references.json')
    from execution_identity import payload, signature
    identity_payload=payload()
    identity=signature(identity_payload)
    save_json(ROOT/'provenance/current_execution_identity.json',{'signature':identity,'payload':identity_payload})
    initial = [('cashew', 1, 0)] + [(c, 1, 0) for c in CATEGORIES if c != 'cashew']
    all_settings = initial + [(c, k, s) for c in CATEGORIES for k in SHOTS for s in SEEDS if (c, k, s) not in initial]
    settings = initial[:1] if stage == 'smoke' else initial if stage == 'initial' else all_settings
    model = None
    for category, shot, seed in settings:
        selection = selections[f'{category}/{shot}/{seed}']
        data = read_json(ROOT / 'manifests' / f'{category}_data.json')
        records = data['test'] + selection['calibration']
        reference_hash = hashlib.sha256(json.dumps(selection, sort_keys=True).encode()).hexdigest()
        for method in methods:
            directory = setting_dir(method, category, shot, seed)
            metric_path = directory / 'metrics.json'
            if metric_path.exists():
                old = read_json(metric_path)
                assert old['protocol_sha256'] == freeze['protocol_sha256'] and old['reference_sha256'] == reference_hash
                assert old.get('compatibility_identity')==identity,'Execution code/model/data changed; audit or rerun affected settings before resume'
                assert old['test_images'] == len(data['test'])
                outputs = read_json(directory / 'scores.json')
                assert len(outputs) == len(records) and all((directory / r['map']).exists() for r in outputs)
                print(f'REUSE {method} {category} shot={shot} seed={seed}', flush=True)
                continue
            directory.mkdir(parents=True, exist_ok=True)
            save_json(directory / 'selection.json', selection)
            start = time.perf_counter()
            print(f'START {method} {category} shot={shot} seed={seed}', flush=True)
            if method == 'template':
                outputs, bank_time = template_run(selection, directory, records)
            else:
                if model is None:
                    model = make_model()
                torch.cuda.reset_peak_memory_stats()
                outputs, bank_time = dino_run(model, selection, directory, records)
            metrics = evaluate(method, directory, outputs, records)
            metrics.update(method=method, category=category, shot=shot, seed=seed,
                protocol_sha256=freeze['protocol_sha256'], reference_sha256=reference_hash,
                bank_seconds_with_cache=bank_time, setting_wall_seconds=time.perf_counter()-start,
                max_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
                gpu_peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30 if method == 'anomalydino' else 0,
                cached_inference_mean_seconds=float(np.mean([r['cached_pipeline_seconds'] for r in outputs])),
                feature_cache_hits=model.hits if model else 0, feature_cache_misses=model.misses if model else 0,
                created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
            metrics.update(compatibility_identity=identity,executed_runner_sha256=identity_payload['code']['run_experiments.py'])
            save_json(directory / 'scores.json', outputs)
            save_json(metric_path, metrics)
            print('COMPLETE '+json.dumps(metrics), flush=True)
            rgb_input.cache_clear()
            gc.collect()
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'run'])
    parser.add_argument('--stage', choices=['smoke', 'initial', 'full'], default='smoke')
    parser.add_argument('--methods', nargs='+', choices=['template','anomalydino'], default=['template','anomalydino'])
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare()
    else:
        run(args.stage,args.methods)
