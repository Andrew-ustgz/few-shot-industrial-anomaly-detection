"""Exposed-category extension; old course artifacts and algorithms stay intact."""
import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import cv2
import numpy as np
from PIL import Image
import psutil
import torch

import run_experiments as base
import run_sketch as edges
from protocol import geometry, template_map, top_fraction, sha256
from extension_protocol import CATEGORIES, COUNTS, SHOTS, SEEDS, METHODS, choose, calibrated_metrics, aggregate
from resource_monitor import ResourceMonitor
from execution_identity import model_payload, signature

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results/extension_20261207'
META = OUT / 'metadata'
read = base.read_json
write = base.save_json
CONFIG = {
    'version': 'exposed_extension_v1', 'study_type': 'exploratory', 'test_data_previously_viewed': True,
    'authorization': '2026-12-07 user confirmed test exposure and requested experiments',
    'categories': CATEGORIES, 'shots': SHOTS, 'seeds': SEEDS, 'methods': METHODS,
    'calibration': 'first 100 lexicographically sorted normal training filenames, excluded from references',
    'sampling': 'numpy.default_rng(seed).permutation(sorted remaining filenames)[:shot]; nested across shot',
    'threshold': '96th ascending calibration score, NG iff raw score strictly greater; ties OK',
    'algorithms': 'reuse frozen protocol.py RGB, run_sketch.py Canny and official AnomalyDINO via run_experiments.dino_run unchanged',
    'pixel_metric': 'all native pixels of all official test images including zero masks for normal images; exact tie-aware float64 CUDA AUROC',
    'summary': 'category equal weight; sample std ddof=1 over reference seeds; paired sketch minus template',
    'failures': '1-shot seed0; FP largest score-threshold, FN smallest score-threshold; ties path order',
    'matrix_timing': 'DINO frozen feature/PCA caches allowed; matrix timings are cached pipeline costs',
    'cost_protocol': 'all test images per category 1-shot seed0, caches disabled; decode through native map and score; exclude map writing and AUROC; bank measured separately',
}


def prepare():
    META.mkdir(parents=True, exist_ok=True)
    if (META / 'freeze.json').exists():
        verify()
        return
    source = ROOT / 'data/VisA'
    rows = list(csv.DictReader((ROOT / 'data/1cls.csv').open()))
    manifests = {}
    for cat in CATEGORIES:
        records = []
        for row in (r for r in rows if r['object'] == cat):
            raw = source / row['image']
            with Image.open(raw) as im:
                width, height = im.size
                im.verify()
            bad = row['label'] == 'anomaly'
            assert row['label'] in ('normal', 'anomaly')
            relative = f'{cat}/{row["split"]}/{"bad" if bad else "good"}/{raw.name}'
            base.link(raw, base.DATA / relative)
            mask_name = None
            mask_hash = None
            if bad:
                assert row['split'] == 'test'
                with Image.open(source / row['mask']) as im:
                    mask = np.asarray(im)
                if mask.ndim == 3:
                    mask = mask.max(axis=2)
                assert mask.shape == (height, width) and (mask > 0).any()
                binary = (mask > 0).astype(np.uint8) * 255
                mask_name = f'{cat}/ground_truth/bad/{raw.stem}.png'
                dest = base.DATA / mask_name
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists():
                    Image.fromarray(binary).save(dest)
                with Image.open(dest) as im:
                    assert np.array_equal(np.asarray(im), binary)
                mask_hash = sha256(dest)
            records.append(dict(image=relative, mask=mask_name, mask_sha256=mask_hash, label=int(bad),
                                split=row['split'], shape=[height, width], sha256=sha256(raw)))
        train = sorted([r for r in records if r['split']=='train'], key=lambda r: r['image'])
        test = sorted([r for r in records if r['split']=='test'], key=lambda r: r['image'])
        assert (len(train), sum(r['label']==0 for r in test), sum(r['label']==1 for r in test)) == COUNTS[cat]
        assert all(r['label']==0 and r['mask'] is None for r in train)
        assert len({r['image'] for r in records}) == len(records)
        manifests[cat] = dict(train=train, test=test)
        write(META / f'{cat}_data.json', manifests[cat])
    selections = {}
    for cat, manifest in manifests.items():
        lookup = {Path(r['image']).name:r for r in manifest['train']}
        for shot in SHOTS:
            for seed in SEEDS:
                cal, refs = choose(list(lookup), shot, seed)
                selections[f'{cat}/{shot}/{seed}'] = dict(category=cat, shot=shot, seed=seed,
                    references=[lookup[n] for n in refs], calibration=[lookup[n] for n in cal])
    write(META / 'references.json', selections)
    write(META / 'protocol.json', dict(CONFIG, inherited_rgb_dino=read(ROOT/'frozen_protocol.json'), inherited_sketch=edges.CONFIG))
    code = ['protocol.py', 'run_sketch.py', 'run_experiments.py', 'exact_auc.py', 'execution_identity.py',
            'resource_monitor.py', 'extension_protocol.py', 'run_extension.py', 'launch_extension.sh']
    (META/'source').mkdir(exist_ok=True)
    for name in code + ['test_extension_protocol.py', 'test_extension_pipeline.py']:
        shutil.copyfile(ROOT/name, META/'source'/name)
    payload = dict(code={n:sha256(ROOT/n) for n in code}, model=model_payload(),
                   manifests={c:sha256(META/f'{c}_data.json') for c in CATEGORIES},
                   references=sha256(META/'references.json'), protocol=sha256(META/'protocol.json'),
                   source_split=sha256(ROOT/'data/1cls.csv'))
    write(META / 'freeze.json', dict(signature=signature(payload), payload=payload, frozen_unix=time.time(),
                                     scope='freeze before this extension run, after prior test exposure'))
    print('PREPARED extension: 240 shared selections, 100 calibration images per class, all masks checked', flush=True)


def verify():
    freeze = read(META/'freeze.json')
    p = freeze['payload']
    assert freeze['signature'] == signature(p)
    assert all(sha256(ROOT/n)==h for n,h in p['code'].items()), 'Execution source differs from freeze'
    assert p['model'] == model_payload(), 'Model identity changed'
    assert p['references'] == sha256(META/'references.json')
    assert p['protocol'] == sha256(META/'protocol.json')
    assert read(META/'protocol.json')['version'] == CONFIG['version']
    assert p['source_split'] == sha256(ROOT/'data/1cls.csv')
    refs = read(META/'references.json')
    assert len(refs) == len(CATEGORIES)*len(SHOTS)*len(SEEDS)
    for cat in CATEGORIES:
        assert p['manifests'][cat] == sha256(META/f'{cat}_data.json')
        data = read(META/f'{cat}_data.json')
        for row in data['train']+data['test']:
            assert sha256(base.DATA/row['image']) == row['sha256']
            if row['mask']:
                assert sha256(base.DATA/row['mask']) == row['mask_sha256']
        names = {Path(r['image']).name:r for r in data['train']}
        for k in SHOTS:
            for s in SEEDS:
                cal, chosen = choose(list(names), k, s)
                selection = refs[f'{cat}/{k}/{s}']
                assert selection['calibration'] == [names[n] for n in cal]
                assert selection['references'] == [names[n] for n in chosen]
    return freeze


def cpu_run(method, selection, directory, records):
    begin = time.perf_counter()
    load = (lambda p: edges.sketch(p)[0]) if method=='sketch' else (lambda p: geometry(Image.open(p)))
    references = [load(base.DATA/r['image']) for r in selection['references']]
    bank_seconds = time.perf_counter()-begin
    outputs = []
    for r in records:
        begin = time.perf_counter()
        query = load(base.DATA/r['image'])
        if method=='sketch':
            anomaly, nearest = edges.anomaly_map(query, references)
        else:
            anomaly, nearest = template_map(query, [base.matching_reference(a, query.shape) for a in references])
        score = top_fraction(anomaly)
        elapsed = time.perf_counter()-begin
        kind = 'calibration' if r['split']=='train' else ('bad' if r['label'] else 'good')
        relative = f'maps/{kind}/{Path(r["image"]).stem}.npz'
        target = directory/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, anomaly=anomaly)
        outputs.append(dict(image=r['image'], kind=kind, label=r['label'], score=score, map=relative,
                            nearest_reference=selection['references'][nearest]['image'], cached_pipeline_seconds=elapsed))
    return outputs, bank_seconds


def native(method, directory, row, shape):
    return base.native_map('template' if method=='sketch' else method, directory/row['map'], shape)


def evaluate(method, directory, outputs, records):
    lookup = {r['image']:r for r in records}
    tests = [r for r in outputs if r['kind']!='calibration']
    assert len(outputs)==len(records) and len({r['image'] for r in outputs})==len(records)
    assert {r['image'] for r in tests}=={r['image'] for r in records if r['split']=='test'}
    total = sum(int(np.prod(lookup[r['image']]['shape'])) for r in tests)
    paths = [directory/'_pixel_scores.dat', directory/'_pixel_labels.dat']
    values = np.memmap(paths[0], mode='w+', dtype=np.float64, shape=(total,))
    labels = np.memmap(paths[1], mode='w+', dtype=np.uint8, shape=(total,))
    offset = 0
    try:
        for r in tests:
            item = lookup[r['image']]
            image_map = native(method, directory, r, item['shape'])
            if item['mask']:
                with Image.open(base.DATA/item['mask']) as im:
                    mask = np.asarray(im)>0
            else:
                mask = np.zeros(item['shape'], bool)
            assert image_map.shape == mask.shape == tuple(item['shape'])
            assert bool(mask.any()) == bool(item['label']) and np.isfinite(image_map).all()
            count = mask.size
            values[offset:offset+count] = image_map.ravel()
            labels[offset:offset+count] = mask.ravel()
            offset += count
        assert offset == total
        values.flush(); labels.flush()
        begin = time.perf_counter()
        from exact_auc import exact_auc_cuda
        pixel_auc = exact_auc_cuda(labels, values)
        pixel_seconds = time.perf_counter()-begin
    finally:
        del values, labels
        gc.collect()
        for p in paths:
            p.unlink(missing_ok=True)
    result = calibrated_metrics([r['score'] for r in outputs if r['kind']=='calibration'],
                                [r['label'] for r in tests], [r['score'] for r in tests])
    for r in outputs:
        r['prediction'] = 'NG' if r['score']>result['threshold'] else 'OK'
    result.update(pixel_auroc=pixel_auc, evaluated_pixels=total, pixel_metric_seconds=pixel_seconds,
                  test_images=len(tests), normal_test_images=sum(r['label']==0 for r in tests),
                  anomalous_test_images=sum(r['label']==1 for r in tests),
                  pixel_auc_backend='exact float64 CUDA all native pixels, ties included')
    return result


def check_completed(directory, freeze, refhash):
    m = read(directory/'metrics.json')
    assert m['freeze_signature']==freeze['signature'] and m['reference_sha256']==refhash
    assert m['scores_sha256']==sha256(directory/'scores.json')
    assert m['selection_sha256']==sha256(directory/'selection.json')
    for row in read(directory/'scores.json'):
        assert sha256(directory/row['map']) == row['map_sha256']
    return m


def run(stage):
    import fcntl
    lock = (META/'runner.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    lock.write(str(os.getpid())); lock.flush()
    freeze = verify()
    selections = read(META/'references.json')
    model = None
    all_settings = [(c,k,s,m) for c in CATEGORIES for k in SHOTS for s in SEEDS for m in METHODS]
    settings = all_settings if stage=='full' else all_settings[:3]
    for number, (cat,k,s,method) in enumerate(settings, 1):
        selection = selections[f'{cat}/{k}/{s}']
        refhash = signature(selection)
        directory = OUT/method/cat/f'shot{k}_seed{s}'
        if (directory/'metrics.json').exists():
            check_completed(directory, freeze, refhash)
            continue
        assert shutil.disk_usage(OUT).free > 8*2**30, 'Insufficient scratch disk; stop without deleting other artifacts'
        directory.mkdir(parents=True, exist_ok=True)
        write(directory/'selection.json', selection)
        data = read(META/f'{cat}_data.json')
        records = data['test']+selection['calibration']
        if method=='anomalydino' and model is None:
            model = base.make_model()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        monitor = ResourceMonitor(gpu=True).start()
        begin = time.perf_counter()
        print(f'START {number}/{len(settings)} {method} {cat} shot={k} seed={s}', flush=True)
        try:
            hits = model.hits if model else 0
            misses = model.misses if model else 0
            outputs, bank = base.dino_run(model, selection, directory, records) if method=='anomalydino' else cpu_run(method, selection, directory, records)
            inference_peak = torch.cuda.max_memory_allocated()
            result = evaluate(method, directory, outputs, records)
            monitor.finish()
            for row in outputs:
                row['map_sha256'] = sha256(directory/row['map'])
            write(directory/'scores.json', outputs)
            result.update(method=method, category=cat, shot=k, seed=s, study_type='exploratory',
                test_data_previously_viewed=True, exit_code=0, freeze_signature=freeze['signature'],
                reference_sha256=refhash, scores_sha256=sha256(directory/'scores.json'),
                selection_sha256=sha256(directory/'selection.json'), reference_bank_seconds=bank,
                cached_test_pipeline_seconds=sum(r['cached_pipeline_seconds'] for r in outputs if r['kind']!='calibration'),
                dino_feature_cache_hits=(model.hits-hits if method=='anomalydino' else 0),
                dino_feature_cache_misses=(model.misses-misses if method=='anomalydino' else 0),
                wall_seconds=time.perf_counter()-begin, gpu_inference_peak_allocated_bytes=inference_peak,
                gpu_evaluation_inclusive_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_process_rss_bytes=monitor.peak_rss, gpu_process_peak_mib_sampled=monitor.peak_gpu_mib,
                output_bytes=sum(p.stat().st_size for p in directory.rglob('*') if p.is_file()),
                disk_free_bytes=shutil.disk_usage(OUT).free, available_ram_bytes=psutil.virtual_memory().available)
            write(directory/'metrics.json', result)
            print(f'DONE {number}/{len(settings)} {method} {cat} {k}/{s} image={result["image_auroc"]:.6f} pixel={result["pixel_auroc"]:.6f} seconds={result["wall_seconds"]:.1f}', flush=True)
            write(OUT/'progress.json', dict(stage=stage, pid=os.getpid(), completed=len(list(OUT.glob('*/*/shot*/metrics.json'))),
                  expected=720, last_setting=[cat,k,s,method], updated_unix=time.time()))
        except BaseException as error:
            if not monitor.stop.is_set():
                monitor.finish()
            write(directory/'failure.json', dict(error=repr(error), failed_unix=time.time(), exit_code=1))
            raise
        gc.collect()
        torch.cuda.empty_cache()
    write(OUT/f'{stage}_complete.json', dict(settings=len(settings), exit_code=0, completed_unix=time.time(), freeze_signature=freeze['signature']))


def summarize():
    freeze = verify()
    selections = read(META/'references.json')
    rows = []
    failures = []
    for c in CATEGORIES:
        for k in SHOTS:
            for s in SEEDS:
                for m in METHODS:
                    directory = OUT/m/c/f'shot{k}_seed{s}'
                    r = check_completed(directory, freeze, signature(selections[f'{c}/{k}/{s}']))
                    rows.append(r)
                    if k==1 and s==0:
                        scores = read(directory/'scores.json')
                        for kind in ['false_positive', 'false_negative']:
                            chosen = [v for v in scores if v['kind']!='calibration' and
                                ((kind=='false_positive' and v['label']==0 and v['prediction']=='NG') or
                                 (kind=='false_negative' and v['label']==1 and v['prediction']=='OK'))]
                            chosen.sort(key=lambda v: ((-1 if kind=='false_positive' else 1)*(v['score']-r['threshold']), v['image']))
                            failures.extend(dict(method=m, category=c, failure_type=kind, rank=i+1, **v)
                                            for i,v in enumerate(chosen[:3]))
    result = aggregate(rows)
    write(OUT/'summary.json', dict(study_type='exploratory', **result))
    write(OUT/'failure_cases.json', failures)
    for name, table in dict(settings=rows, **result).items():
        fields = sorted({key for row in table for key in row})
        with (OUT/f'{name}.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader(); writer.writerows(table)
    write(OUT/'summary_complete.json', dict(settings=len(rows), completed_unix=time.time(), freeze_signature=freeze['signature']))
    print('SUMMARY 720/720 complete, category equal weights and paired differences saved', flush=True)


def benchmark():
    verify()
    selections = read(META/'references.json')
    model = None
    costs = []
    for c in CATEGORIES:
        selection = selections[f'{c}/1/0']
        tests = read(META/f'{c}_data.json')['test']
        for m in METHODS:
            directory = OUT/'costs'/m/c
            if (directory/'cost.json').exists():
                costs.append(read(directory/'cost.json'))
                continue
            directory.mkdir(parents=True, exist_ok=True)
            if m=='anomalydino' and model is None:
                model = base.make_model()
                model.enabled=False
                model.write_cache=False
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            monitor = ResourceMonitor(gpu=True).start()
            # Official runner also scores the calibration folder; exclude those latencies from test cost.
            records = tests+selection['calibration'] if m=='anomalydino' else tests
            outputs, bank = base.dino_run(model, selection, directory, records) if m=='anomalydino' else cpu_run(m, selection, directory, records)
            expected = {v['image']:v for v in read(OUT/m/c/'shot1_seed0/scores.json')}
            reconstruction = 0.
            max_error = 0.
            images = {r['image']:r for r in tests}
            for row in outputs:
                if row['kind']=='calibration':
                    continue
                # Map serialization is outside the inference timing contract.
                if m=='anomalydino':
                    small = np.load(directory/row['map'])
                else:
                    with np.load(directory/row['map']) as saved:
                        small = saved['anomaly']
                shape = images[row['image']]['shape']
                begin = time.perf_counter()
                if m=='anomalydino':
                    from src.utils import dists2map
                    from src.post_eval import mean_top1p
                    recomputed_score = float(mean_top1p(small.ravel()))
                    image_map = dists2map(small, shape)
                else:
                    image_map = cv2.resize(small, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
                reconstruction += time.perf_counter()-begin
                if m=='anomalydino':
                    assert abs(recomputed_score-row['score']) < 1e-12
                assert np.isfinite(image_map).all()
                max_error = max(max_error, abs(row['score']-expected[row['image']]['score']))
            assert max_error < 5e-5
            monitor.finish()
            pipeline = sum(v['cached_pipeline_seconds'] for v in outputs if v['kind']!='calibration')
            result = dict(method=m, category=c, shot=1, seed=0, test_images=len(tests),
                uncached_bank_seconds=bank, full_test_inference_seconds=pipeline+reconstruction,
                full_inference_mean_seconds=(pipeline+reconstruction)/len(tests),
                native_reconstruction_seconds=reconstruction, max_abs_score_difference_vs_matrix=max_error,
                peak_process_rss_bytes=monitor.peak_rss, gpu_process_peak_mib_sampled=monitor.peak_gpu_mib,
                gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                scope=CONFIG['cost_protocol'], caches_disabled=True,
                resource_scope='shared sequential benchmark process; after DINO is loaded CPU rows also include its resident memory; timings exclude that idle model',
                model_resident_in_process=model is not None)
            write(directory/'cost.json', result)
            costs.append(result)
            print(f'COST {m} {c} {result["full_inference_mean_seconds"]:.4f} s/image', flush=True)
    write(OUT/'costs.json', costs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'verify', 'run', 'summarize', 'benchmark'])
    parser.add_argument('--stage', choices=['smoke', 'full'], default='full')
    args = parser.parse_args()
    if args.action=='run':
        run(args.stage)
    else:
        globals()[args.action]()
