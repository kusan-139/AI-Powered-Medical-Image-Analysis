"""Shared paths and provenance for isolated research runs. Invoke scripts from the project root."""
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
from models.saved_paths import PUBLISHED
from data.manifests import digest, write_json, manifest_directory

STUDY = ROOT / 'outputs/research-v2'
V1 = ROOT / 'outputs/research-v1'
TASKS = ('pneumonia', 'skin', 'brain', 'oct')
SEED = 2026


def run(task):
    return STUDY / task / '20261123-01'


def archive(task):
    version = 'provider-v3' if task in ('oct', 'pneumonia') else 'repair-v3'
    return ROOT / 'models/runs' / version / task


def checkpoint(task):
    return archive(task) / 'candidate.pt' if task == 'oct' else ROOT / 'models/saved' / PUBLISHED[task]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def token(value):
    return hashlib.sha256(str(value).encode()).hexdigest()[:20]


def group(task, row):
    return row['participant_id'] if task == 'brain' else row.get('group_id') or row['participant_id']


def csv_out(path, rows):
    rows = iter(rows)
    first = next(rows, None)
    if first is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def manifest(task):
    return manifest_directory(task) / (task + '.jsonl')
