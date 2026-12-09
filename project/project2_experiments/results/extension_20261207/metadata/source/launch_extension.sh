#!/usr/bin/env bash
set -euo pipefail
cd /path/to/project2_experiments
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLBACKEND=Agg
export TORCH_HOME="$PWD/cache/torch"
export LD_LIBRARY_PATH="/usr/local/cuda-12.4/lib64:${LD_LIBRARY_PATH:-}"
export _FAISS_WHEEL_DISABLE_CUDA_PRELOAD=1
mkdir -p results/extension_20261207
exec 9>results/extension_20261207/launcher.lock
flock -n 9
trap 'result=$?; printf "{\"exit_code\":%s,\"finished_unix\":%s}\n" "$result" "$(date +%s)" > results/extension_20261207/launcher_exit.json' EXIT
.venv/bin/python -m unittest test_extension_protocol.py test_extension_pipeline.py test_protocol.py > logs/extension_checks.log 2>&1
.venv/bin/python exact_auc.py >> logs/extension_checks.log 2>&1
.venv/bin/python -u run_extension.py prepare > logs/extension_prepare.log 2>&1
.venv/bin/python -u run_extension.py run --stage smoke > logs/extension_smoke.log 2>&1
# Inspect one setting's measured disk use before committing to the full matrix.
.venv/bin/python - <<'PY'
import json, shutil
from pathlib import Path
from extension_protocol import remaining_output_bytes
root=Path('results/extension_20261207')
metrics=[json.loads(p.read_text()) for p in root.glob('*/macaroni1/shot1_seed0/metrics.json')]
assert len(metrics)==3
freeze=json.loads((root/'metadata/freeze.json').read_text())
completed=[json.loads(p.read_text()) for p in root.glob('*/*/shot*/metrics.json')]
assert all(r['freeze_signature']==freeze['signature'] for r in completed)
estimate=remaining_output_bytes(metrics,completed)
assert shutil.disk_usage(root).free>estimate+10*2**30, 'Projected outputs exceed free disk budget'
(root/'resource_gate.json').write_text(json.dumps(dict(smoke_settings=3, completed_settings=len(completed), projected_remaining_output_bytes=estimate, free_disk_bytes=shutil.disk_usage(root).free)))
PY
.venv/bin/python -u run_extension.py run --stage full > logs/extension_full.log 2>&1
.venv/bin/python -u run_extension.py summarize > logs/extension_summary.log 2>&1
.venv/bin/python -u run_extension.py benchmark > logs/extension_benchmark.log 2>&1
.venv/bin/python - <<'PY'
import json,time
from pathlib import Path
root=Path('results/extension_20261207')
assert json.loads((root/'summary_complete.json').read_text())['settings']==720
assert len(json.loads((root/'costs.json').read_text()))==18
(root/'all_complete.json').write_text(json.dumps(dict(settings=720,costs=18,completed_unix=time.time(),study_type='exploratory')))
PY
