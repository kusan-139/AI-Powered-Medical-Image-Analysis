"""Run once, before changing pipeline files. Never rewrites an existing snapshot."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / 'src'))
os.environ['PYTHONIOENCODING'] = 'utf-8'
sys.stdout.reconfigure(encoding='utf-8')
from data.data_loader import load_chest_xray, load_ham10000, load_brain_mri

out = ROOT / 'outputs/legacy_before_repair_v3'
if out.exists():
    raise SystemExit('Snapshot already exists; refusing to replace evidence')
out.mkdir(parents=True)
for name in ['src', 'models', 'outputs/reports', 'outputs/plots', 'docs']:
    shutil.copytree(ROOT / name, out / name, ignore=shutil.ignore_patterns('__pycache__'))
for name in ['main.py', 'requirements.txt', 'README.md']:
    shutil.copy2(ROOT / name, out / name)
splits = {t: fn() for t, fn in [('pneumonia', load_chest_xray), ('skin', load_ham10000), ('brain', load_brain_mri)]}
(out / 'split_manifests.json').write_text(json.dumps(splits, indent=2), encoding='utf-8')
provenance = {'python': sys.version, 'platform': platform.platform(),
              'dependencies': sorted(f'{d.metadata["Name"]}=={d.version}' for d in importlib.metadata.distributions()),
              'files': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in (ROOT / 'models').rglob('*') if p.is_file()},
              'status': 'SUPERSEDED: skin duplicate leakage; MRI trained on mispaired targets; all runs only three epochs. Do not serve as repaired results.'}
(out / 'provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
print(out)
