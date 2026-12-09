"""Content identities for explicit resume compatibility and model cache ownership."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess

from protocol import CATEGORIES, COMMIT, sha256

ROOT=Path(__file__).resolve().parent


def signature(payload):
    return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def model_payload():
    weights=json.loads((ROOT/'provenance/model_weight.json').read_text())
    assert sha256(ROOT/weights['file'])==weights['sha256'],'Model checkpoint changed'
    commits={}
    for name,file in [('AnomalyDINO','anomalydino_commit.txt'),('dinov2','dinov2_commit.txt')]:
        directory=ROOT/'official'/name
        commits[name]=subprocess.check_output(['git','-C',str(directory),'rev-parse','HEAD'],text=True).strip()
        assert commits[name]==(ROOT/'provenance'/file).read_text().strip()
        assert not subprocess.check_output(['git','-C',str(directory),'status','--porcelain'],text=True).strip(),'Upstream source changed'
    assert commits['AnomalyDINO']==COMMIT
    versions={name:importlib.metadata.version(name) for name in ['torch','torchvision','numpy','scipy','scikit-learn','pillow','opencv-python-headless','faiss-gpu-cu12']}
    return {'weights_sha256':weights['sha256'],'commits':commits,'versions':versions,'model':'dinov2_vits14','resolution':448,'precision':'float32'}


def payload():
    models=model_payload()
    masks={}
    manifests={}
    for category in CATEGORIES:
        path=ROOT/'manifests'/f'{category}_data.json'
        manifests[category]=sha256(path)
        records=json.loads(path.read_text())
        for row in records['train']+records['test']:
            assert sha256(ROOT/'data/1cls'/row['image'])==row['sha256'],'Dataset image changed'
            if row['mask']:
                masks[row['mask']]=sha256(ROOT/'data/1cls'/row['mask'])
    names=['protocol.py','run_experiments.py','exact_auc.py','execution_identity.py']
    return {'code':{name:sha256(ROOT/name) for name in names},'model':models,
            'data_manifests':manifests,'native_masks_sha256':signature(masks),
            'protocol_sha256':sha256(ROOT/'frozen_protocol.json'),
            'references_sha256':sha256(ROOT/'manifests/references.json')}
