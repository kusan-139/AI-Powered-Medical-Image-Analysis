"""Pinned offline research profile. Never treat a research selection as publication."""
import hashlib
import json
from pathlib import Path

from data.manifests import digest, load_manifest_audit
from models.checkpoint import load_model

ROOT = Path(__file__).resolve().parents[2]
SELECTION = ROOT / 'models/research/selection.json'
FINGERPRINT = '4ec0f3359d9ddde2bfbdf3972f34f880c13a6dd776b283fe5ff6fa4fee78d5b9'


def selection():
    blob = SELECTION.read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha256(blob).hexdigest() != FINGERPRINT:
        raise ValueError('Offline research selection or policy changed')
    return json.loads(blob)


def available(task):
    entry = selection()['tasks'][task]
    if task == 'oct' or entry['status'] != 'offline_only':
        raise ValueError(entry['reason'])
    if load_manifest_audit(task)['sha256'] != entry['manifest_sha256']:
        raise ValueError('Selected dataset manifest mismatch')
    return entry


def verified_entry(task):
    entry = available(task)
    if digest(ROOT / entry['checkpoint']) != entry['sha256']:
        raise ValueError('Selected checkpoint digest mismatch')
    return entry


def load_selected(task, device):
    entry = available(task)
    model, cfg = load_model(task, ROOT / entry['checkpoint'], device,
                            expected_sha256=entry['sha256'], require_published=task != 'pneumonia')
    if (cfg['backbone'] != entry['backbone'] or list(cfg['input_size']) != entry['input_size']
            or sum(p.numel() for p in model.parameters()) != entry['parameters']
            or cfg.get('calibration', {}).get('temperature') != entry['policy'].get('temperature')):
        raise ValueError('Selected configuration mismatch')
    return model, cfg, entry
