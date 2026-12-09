"""One explicit provenance migration for this session's known pre-identity runs."""
import ast
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from sklearn.metrics import roc_auc_score

from execution_identity import payload,signature,model_payload
from protocol import sha256,top_fraction
from run_experiments import ROOT,read_json,save_json


def function_tree(source,name):
    module=ast.parse(source)
    for node in module.body:
        if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name==name:
            return ast.dump(node,include_attributes=False)
    raise ValueError(name)


def audit():
    old_path=ROOT/'provenance/runner_before_identity.py'
    old=old_path.read_text()
    assert sha256(old_path)=='4bec17097651c8a486d723bcb7cf84747090a1474f51507263049fe98a1fa8d7'
    current=(ROOT/'run_experiments.py').read_text()
    compared=['prepare','rgb_input','matching_reference','make_model','template_run','dino_run','native_map','evaluate']
    for name in compared:
        assert function_tree(old,name)==function_tree(current,name),f'Scoring path changed: {name}'
    identity_payload=payload()
    current_identity=signature(identity_payload)
    original_records={}
    audited=[]
    for path in sorted((ROOT/'results').glob('*/*/shot*_seed*/metrics.json')):
        metrics=read_json(path)
        if 'compatibility_identity' in metrics:
            assert metrics['compatibility_identity']==current_identity
            continue
        category=metrics['category']
        selection=read_json(path.parent/'selection.json')
        ref_hash=hashlib.sha256(json.dumps(selection,sort_keys=True).encode()).hexdigest()
        assert metrics['reference_sha256']==ref_hash
        assert metrics['protocol_sha256']==identity_payload['protocol_sha256']
        outputs=read_json(path.parent/'scores.json')
        data=read_json(ROOT/'manifests'/f'{category}_data.json')
        expected={r['image']:r for r in data['test']+selection['calibration']}
        assert len(outputs)==len(expected)
        assert {r['image'] for r in outputs}==set(expected)
        for row in outputs:
            assert row['label']==expected[row['image']]['label'] and np.isfinite(row['score'])
            map_path=path.parent/row['map']
            if map_path.suffix=='.npz':
                with np.load(map_path) as content:anomaly=content['anomaly']
            else:anomaly=np.load(map_path)
            assert np.isfinite(anomaly).all()
            assert abs(top_fraction(anomaly)-row['score'])<1e-12
        tests=[r for r in outputs if r['kind']!='calibration']
        assert metrics['test_images']==len(tests)==len(data['test'])
        assert metrics['evaluated_pixels']==sum(int(np.prod(r['shape'])) for r in data['test'])
        image_auc=roc_auc_score([r['label'] for r in tests],[r['score'] for r in tests])
        assert abs(image_auc-metrics['image_auroc'])<1e-12
        calibration=[r['score'] for r in outputs if r['kind']=='calibration']
        assert len(calibration)==20
        assert abs(float(np.quantile(calibration,.95))-metrics['threshold'])<1e-12
        original_records[str(path.relative_to(ROOT))]=dict(metrics)
        legacy='c069cf5e679a18dc1d47e794045cff45a57bd7b80031d260c7d841ca4f4ec22f' if metrics['method']=='template' and category=='cashew' and metrics['shot']==1 and metrics['seed']==0 else sha256(old_path)
        metrics.update(compatibility_identity=current_identity,executed_runner_sha256=legacy,
            identity_recorded_after_run=True,legacy_identity_audit='provenance/legacy_identity_audit.json')
        save_json(path,metrics)
        audited.append(str(path.relative_to(ROOT)))
    save_json(ROOT/'provenance/legacy_metrics_original.json',original_records)
    save_json(ROOT/'provenance/legacy_identity_audit.json',{'audited_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        'audited_settings':audited,'source_before_metadata_fix':sha256(old_path),'current_payload':identity_payload,
        'equivalent_top_level_functions':compared,
        'cache_change':'Atomic writes and model identity guard only; extraction and PCA/scoring expressions unchanged.',
        'original_warmup_change':'Byte reconstruction against initial frozen SHA proves original difference was only warming up on first eligible reference rather than a calibration image.',
        'validation':'All preserved raw score maps, image AUROC, image/label identities, pixel counts, calibration quantiles checked; first DINO full-native-pixel AUROC previously exactly matched sklearn. No detector parameters changed. Compatibility identity was explicitly added after execution, not captured contemporaneously.'})
    # The cache was created in this session under the verified checkpoint/source above.
    corrupt=[]
    for directory in ['features','masks']:
        for path in (ROOT/'cache'/directory).glob('*.npy'):
            try:np.load(path,mmap_mode='r')
            except (ValueError,EOFError):
                target=path.with_suffix('.interrupted')
                path.rename(target)
                corrupt.append(str(target.relative_to(ROOT)))
    save_json(ROOT/'cache/model_identity.json',{'signature':signature(model_payload()),
        'audited_after_creation':True,'audit':'provenance/legacy_identity_audit.json','interrupted_cache_files':corrupt})
    save_json(ROOT/'provenance/current_execution_identity.json',{'signature':current_identity,'payload':identity_payload})
    print('AUDITED',len(audited),'completed settings; interrupted cache entries quarantined:',len(corrupt),flush=True)


if __name__=='__main__':audit()
