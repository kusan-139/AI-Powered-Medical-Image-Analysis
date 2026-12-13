"""Export the four reviewed choices from a complete local study, keeping OCT comparison-only."""
import hashlib
import json
import torch

from d201_data import ROOT, OUT, digest, read
from d201_report import verify
from models.checkpoint import load_model

from models.saved_paths import study_path


def export(task, label, key, reason):
    base = OUT / task
    report = read(base / 'test.json')
    verify(task, report)
    lock = read(base / 'frozen.json')
    source = read(base / 'inputs.json')
    if key == 'dense':
        path, sha = base / 'candidate.pt', lock['candidate']
    else:
        ref = source['controls']['current']
        path, sha = study_path(ROOT, ref['checkpoint']), ref['sha256']
    if digest(path) != sha:
        raise ValueError('Checkpoint changed')
    if key == 'dense':
        path = ROOT / 'models/saved' / f'{task}_densenet201.pt'
        if digest(path) != sha:
            raise ValueError('Saved weights differ from the study checkpoint')
    model, cfg = load_model(task, path, 'cpu')
    if task == 'brain':
        policy = dict(threshold=lock['threshold'])
    else:
        p = lock['policies'][key]
        policy = {k:p[k] for k in ('temperature','threshold') if k in p}
        if policy['temperature'] != cfg['calibration']['temperature']:
            raise ValueError('Temperature mismatch')
        if task == 'skin':
            policy.update(rotations_degrees=lock['rotations'], melanoma_index=4, retain_ordinary=True)
    m = report['arms'][key]
    result = dict(name=label, backbone=cfg['backbone'], input_size=cfg['input_size'],
                  parameters=sum(x.numel() for x in model.parameters()),
                  status='withheld' if task=='oct' else 'offline_only', reason=reason,
                  checkpoint=path.relative_to(ROOT).as_posix(), sha256=sha,
                  manifest_sha256=cfg['manifest_sha256'], frozen_sha256=report['frozen'],
                  policy=policy, n_samples=report['units'])
    if task in ('skin','pneumonia'):
        result['operating'] = m['operating']
        result['ordinary'] = {k:m[k] for k in ('accuracy','balanced_accuracy','f1','auc_roc','confusion_matrix')}
        result['ordinary']['calibration'] = {'ece_10_equal_width_top_label':m['calibration']['ece_10_equal_width_top_label']}
    if task=='pneumonia':
        h = read(base / 'train/history.json')
        result['history'] = {k:[row[k] for row in h] for k in ('train_metric','val_metric','train_loss','val_loss')}
        result['best_epoch'] = read(base / 'train/status.json')['best_epoch']
    return result


if __name__ == '__main__':
    torch.set_num_threads(2)
    study = dict(evidence='Single-seed historical replay, independent confirmation pending', tasks={
        'pneumonia':export('pneumonia','DenseNet-201','dense','36 false alerts among 234 normals at 385/387 detected.'),
        'skin':export('skin','EfficientNet-B1','start','77/92 melanomas referred with 88 false reviews.'),
        'brain':export('brain','U-Net / ResNet-34','resnet34','76.75% mean patient Dice and zero of 19 lesions missed.'),
        'oct':export('oct','DenseNet-201','dense','Withheld. DRUSEN recall reached 70.13%, below the 80% requirement.')
    })
    path = ROOT / 'models/research/selection.json'
    path.parent.mkdir(exist_ok=True)
    blob = (json.dumps(study, indent=2, sort_keys=True, allow_nan=False)+'\n').encode()
    path.write_bytes(blob)
    print(path, hashlib.sha256(blob).hexdigest())
