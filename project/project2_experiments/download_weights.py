"""Download only the official ViT-S/14 backbone into this experiment's Torch cache."""
from pathlib import Path
from urllib.request import urlopen
import hashlib
import json

root=Path(__file__).resolve().parent
url='https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth'
target=root/'cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth'
target.parent.mkdir(parents=True,exist_ok=True)
if not target.exists():
    temp=target.with_suffix('.part')
    with urlopen(url,timeout=60) as response,temp.open('wb') as output:
        while chunk:=response.read(1024*1024):
            output.write(chunk)
    temp.replace(target)
digest=hashlib.sha256(target.read_bytes()).hexdigest()
metadata={'url':url,'file':str(target.relative_to(root)),'bytes':target.stat().st_size,'sha256':digest}
(root/'provenance/model_weight.json').write_text(json.dumps(metadata,indent=2))
print(json.dumps(metadata))
