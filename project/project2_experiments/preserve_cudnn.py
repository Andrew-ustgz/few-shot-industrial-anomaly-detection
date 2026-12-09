"""Retain a completed wheel before stopping this task's slow all-dependency installer."""
import json
import os
from pathlib import Path
import shutil
import signal
import time
import zipfile

root=Path(__file__).resolve().parent
while True:
    found=None
    for directory in Path('/tmp').glob('pip-unpack-*'):
        if directory.stat().st_uid != os.getuid():
            continue
        for path in directory.glob('nvidia_cudnn_cu12-9.1.0.70-*.whl'):
            if path.stat().st_size>600_000_000 and zipfile.is_zipfile(path):
                found=path
                break
        if found:break
    if found:
        target=root/'cache/wheels'/found.name
        shutil.copyfile(found,target)
        command=Path('/proc/2687079/cmdline').read_bytes().decode().replace('\x00',' ')
        assert 'pip' in command and '.venv/bin/python' in command and 'torch-2.5.1' in command
        os.kill(2687079,signal.SIGTERM)
        print('Preserved completed cuDNN wheel; stopped only this task dependency downloader.',flush=True)
        break
    time.sleep(3)
