"""Restore pinned upstream checkouts without changing existing directories."""
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[1] / 'project/project2_experiments/official'
root.mkdir(parents=True, exist_ok=True)
for name, url, commit in [
    ('AnomalyDINO', 'https://github.com/dammsi/AnomalyDINO.git', 'b9d1c2648e3a5247437d4d953d907a8f3d994457'),
    ('dinov2', 'https://github.com/facebookresearch/dinov2.git', '7764ea0f912e53c92e82eb78a2a1631e92725fc8'),
]:
    target = root / name
    if not target.exists():
        subprocess.run(['git', 'clone', '--no-checkout', url, str(target)], check=True)
        subprocess.run(['git', '-C', str(target), 'checkout', '--detach', commit], check=True)
    actual = subprocess.check_output(['git', '-C', str(target), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git', '-C', str(target), 'status', '--porcelain'], text=True).strip()
    if actual != commit or dirty:
        raise RuntimeError(f'{name}: expected clean checkout at {commit}; existing directory left untouched')
