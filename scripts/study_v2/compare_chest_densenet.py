"""Freeze on development data, then replay both models on the same provider-v3 cases."""
import csv
import hashlib
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from train_chest_densenet import ARCHIVE, BASE, OUT, POLICY, ROOT, TASK, digest, read, write_json
from data.datasets import create_dataloaders
from data.manifests import load_data
from evaluation.evaluator import calibrate_task, collect
from evaluation.validated_metrics import bootstrap_groups, classifier_metrics, probabilities
from models.checkpoint import load_model

sys.path.insert(0, str(ROOT/'scripts'))
from operating_points import chest_threshold, describe

TRAIN = OUT/'train'
PATHS = {'B2': BASE, 'D121': TRAIN/'candidate.pt'}
LOCK = OUT/'frozen.json'


def metrics(y, pred):
    y = np.asarray(y, bool)
    tp, fp, tn, fn = (int(mask.sum()) for mask in (y & pred, ~y & pred, ~y & ~pred, y & ~pred))
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    return dict(tp=tp, fp=fp, tn=tn, fn=fn, sensitivity=sensitivity, specificity=specificity,
                accuracy=(tp+tn)/len(y), balanced_accuracy=(sensitivity+specificity)/2,
                precision=tp/max(1, tp+fp), pneumonia_F1=2*tp/max(1, 2*tp+fp+fn),
                alert_rate=(tp+fp)/len(y))


def paired(y, groups, a, b):
    y = np.asarray(y, bool)
    intervals = describe(y, a, b, groups)
    for name, v in [('accuracy', np.column_stack([a == y, b == y])),
                    ('alert_rate', np.column_stack([a, b]))]:
        values = v.astype(float)
        intervals[name] = {}
        for k, x in zip(('reference', 'policy', 'paired_difference'),
                        (values[:, 0], values[:, 1], values[:, 1]-values[:, 0])):
            intervals[name][k] = dict(value=float(x.mean()), **bootstrap_groups(x, groups, np.mean))
    left, right = metrics(y, a), metrics(y, b)
    return dict(B2=left, D121=right, paired_intervals=intervals,
                D121_minus_B2={k: right[k]-left[k] for k in left},
                cleared_false_alerts=int((~y & a & ~b).sum()), new_false_alerts=int((~y & ~a & b).sum()),
                recovered_pneumonias=int((y & ~a & b).sum()), newly_missed_pneumonias=int((y & a & ~b).sum()))


def pseudonym(value):
    return hashlib.sha256(('chest-d121/' + value).encode()).hexdigest()[:20]


def save_rows(split, subset, scores, policies):
    with (OUT/f'{split}.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['image', 'group', 'label', 'B2', 'D121', 'B2_at98', 'D121_at98', 'B2_at50', 'D121_at50'])
        for i, row in enumerate(subset['rows']):
            w.writerow([pseudonym(row['image_id']), pseudonym(row['group_id']), row['label'],
                        *[scores[k][i] for k in PATHS],
                        *[int(scores[k][i] >= policies[k]['threshold']) for k in PATHS],
                        *[int(scores[k][i] >= .5) for k in PATHS]])


def freeze(data, loaders):
    inputs = read(OUT/'inputs.json')
    if (inputs['baseline'] != digest(BASE) or inputs['policy'] != digest(POLICY)
            or inputs['data']['sha256'] != data['manifest_sha256']
            or inputs['protocol'] != digest(OUT/'PROTOCOL.md')):
        raise ValueError('Study inputs changed')
    status = read(TRAIN/'status.json')
    if status['status'] != 'validation early stopping' or not status['parameter_update_verified']:
        raise ValueError('Incomplete training')
    if LOCK.exists():
        frozen = read(LOCK)
        if frozen['inputs'] != digest(OUT/'inputs.json') or frozen['best'] != digest(TRAIN/'best.pt'):
            raise ValueError('Run mismatch')
        return frozen
    best = torch.load(TRAIN/'best.pt', weights_only=True, map_location='cpu')
    if best['epoch'] != status['best_epoch'] or best['task_config']['backbone'] != 'densenet121.tv_in1k':
        raise ValueError('Unexpected selected checkpoint')
    calibrate_task(TASK, output_dir=TRAIN)
    policies = {}
    scores = {'val': {}, 'calibration': {}}
    for k, path in PATHS.items():
        model, cfg = load_model(TASK, path, 'cuda', require_published=(k == 'B2'))
        temp = cfg['calibration']['temperature']
        for split in scores:
            z, y = collect(TASK, model, loaders[split], 'cuda')
            np.testing.assert_array_equal(y, data[split]['labels'])
            s = scores[split][k] = probabilities(z, temp)[:, 1]
            threshold = chest_threshold(y, s)
            if split == 'val':
                val = metrics(y, s >= threshold)
                if k == 'D121':
                    np.testing.assert_allclose(metrics(y, s >= .5)['balanced_accuracy'], status['best_metric'])
        if k == 'B2':
            original = read(POLICY)
            np.testing.assert_allclose(threshold, original['thresholds'][0], rtol=0, atol=1e-5)
            threshold = original['thresholds'][0]
        cal = metrics(y, s >= threshold)
        if cal['sensitivity'] < .98:
            raise ValueError('Calibration sensitivity below floor')
        policies[k] = dict(checkpoint=path.relative_to(ROOT).as_posix(), sha256=digest(path),
                           parameters=sum(p.numel() for p in model.parameters()),
                           temperature=temp, threshold=threshold, calibration=cal, validation_at_floor=val)
        print(k, policies[k], flush=True)
    for split in scores:
        save_rows(split, data[split], scores[split], policies)
    frozen = dict(inputs=digest(OUT/'inputs.json'), best=digest(TRAIN/'best.pt'), policies=policies,
                  validation_advanced=policies['D121']['validation_at_floor']['specificity'] >
                                      policies['B2']['validation_at_floor']['specificity'])
    write_json(LOCK, frozen)
    return read(LOCK)


def main():
    torch.set_num_threads(4)
    data = load_data(TASK)
    loaders = create_dataloaders(TASK, data, batch_size=8, img_size=(224, 224))
    frozen = freeze(data, loaders)
    policies = frozen['policies']
    subset = data['test']
    groups = np.array(subset['groups'])
    scores, ordinary, batch_check = {}, {}, {}
    # The original model evaluation used 16, while operating_points.py used 8.
    # Use identical input tensors for the numerical check. Keep both policies frozen.
    test_loader = create_dataloaders(TASK, data, batch_size=16, img_size=(224, 224))['test']
    batches = list(test_loader)
    small = [(x[i:i+8], y[i:i+8]) for x,y in batches for i in range(0,len(x),8)]
    for k, path in PATHS.items():
        arm = policies[k]
        if digest(path) != arm['sha256']:
            raise ValueError('Checkpoint changed after freeze')
        model, cfg = load_model(TASK, path, 'cuda', require_published=(k == 'B2'))
        if cfg['calibration']['temperature'] != arm['temperature']:
            raise ValueError('Calibration mismatch')
        z, y = collect(TASK, model, batches, 'cuda')
        z8, y8 = collect(TASK, model, small, 'cuda')
        np.testing.assert_array_equal(y, y8)
        np.testing.assert_array_equal(y, subset['labels'])
        p = probabilities(z, arm['temperature'])
        scores[k] = p[:, 1]
        s8 = probabilities(z8, arm['temperature'])[:, 1]
        batch_check[k] = dict(max_abs_delta=float(abs(s8-scores[k]).max()))
        for name, t in [('at98',arm['threshold']), ('at50',.5)]:
            batch_check[k][name] = dict(batch8=metrics(y, s8 >= t),
                                        changed=int(((s8 >= t) != (scores[k] >= t)).sum()))
        ordinary[k] = classifier_metrics(y, p, cfg['class_names'])
        if k == 'B2':
            with np.load(ARCHIVE/'test_predictions.npz') as old:
                np.testing.assert_array_equal(old['labels'], y)
                np.testing.assert_array_equal(old['groups'], groups)
                max_delta = float(abs(p-old['calibrated_probabilities']).max())
                np.testing.assert_allclose(p, old['calibrated_probabilities'], rtol=0, atol=1e-5)
                for t in (.5, arm['threshold']):
                    np.testing.assert_array_equal(scores[k] >= t, old['calibrated_probabilities'][:, 1] >= t)
    save_rows('test', subset, scores, policies)
    matched = paired(y, groups, *(scores[k] >= policies[k]['threshold'] for k in PATHS))
    half = paired(y, groups, *(scores[k] >= .5 for k in PATHS))
    report = dict(evidence='Single-seed historical replay, filename proxy groups',
                  models=policies, frozen_sha256=digest(LOCK), evaluation_script_sha256=digest(__file__),
                  validation_advanced=frozen['validation_advanced'], max_B2_probability_difference=max_delta,
                  batch16_vs_8=batch_check, at98=matched, at50=half, ordinary=ordinary,
                  predictions_sha256=digest(OUT/'test.csv'))
    def auc_difference(rows):
        return roc_auc_score(rows[:, 0], rows[:, 2])-roc_auc_score(rows[:, 0], rows[:, 1])
    rows = np.column_stack((y, scores['B2'], scores['D121']))
    report['AUROC_D121_minus_B2'] = dict(value=auc_difference(rows),
                                         **bootstrap_groups(rows, groups, auc_difference))
    write_json(OUT/'comparison.json', report)
    for mode in ('at98', 'at50'):
        print(mode, {k: report[mode][k] for k in PATHS}, flush=True)


if __name__ == '__main__':
    main()
