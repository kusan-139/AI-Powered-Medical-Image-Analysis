"""Paired offline classification studies. Run from the project root."""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from audit_melanoma_orientation import orientation_batch
from audit_melanoma_review import choose_threshold
from improve_melanoma_review import sweep
from models.saved_paths import PUBLISHED
from data.manifests import ROOT, digest, load_data, write_json
from evaluation.validated_metrics import bootstrap_groups, fit_temperature, probabilities
from models.checkpoint import load_model
from preprocessing.preprocess import decode, transform, letterbox

OUT = ROOT / 'outputs/research-v1'
PROTOCOL = ROOT / 'docs/OPERATING_POINTS_V1.md'


def index_lesions(rows, verified_groups=True):
    selected = {}
    for row in sorted(rows, key=lambda r: r['image_id']):
        lesion = (row.get('group_id') or row['lesion_id']) if verified_groups else row['lesion_id']
        selected.setdefault(lesion, row)
    return list(selected.values())


def chest_threshold(y, scores):
    positives = np.sort(scores[y == 1])[::-1]
    return float(positives[math.ceil(.98 * len(positives)) - 1])


def edge_image(image, size):
    boxed, (top, left, height, width) = letterbox(image, size)
    interior = boxed[top:top+height, left:left+width]
    return np.pad(interior, ((top, size[0]-height-top), (left, size[1]-width-left), (0, 0)), mode='edge')


@torch.inference_mode()
def score(task, rows, model, cfg, device):
    ordinary, alternate, times = [], [], []
    for start in range(0, len(rows), 8):
        images = [decode(ROOT / r['image_path']) for r in rows[start:start+8]]
        size = cfg['input_size']
        def batch(items):
            return torch.stack([transform(im, task, size)['image'] for im in items]).to(device)
        x = batch(images)
        z = model(x).float().cpu().numpy()
        ordinary.extend(z)
        if task == 'skin':
            # Time the actual extra eight-view call after the ordinary prediction, including synchronization.
            tick = time.perf_counter()
            alternate.extend(orientation_batch(model, x, cfg['calibration']['temperature'], cfg['class_names'].index('mel')))
            times.append(time.perf_counter() - tick)
        else:
            alternate.extend(model(batch([edge_image(im, size) for im in images])).float().cpu().numpy())
    z, alt = np.asarray(ordinary), np.asarray(alternate)
    if not np.isfinite(z).all() or not np.isfinite(alt).all():
        raise ValueError('Nonfinite classification output')
    return np.array([r['label'] for r in rows]), z, alt, 1000 * sum(times) / len(rows)


def describe(y, a, b, groups):
    positive = y.astype(bool)
    report = {'n': len(y), 'positive': int(positive.sum()), 'negative': int((~positive).sum())}
    for name, pred in [('reference', a), ('policy', b)]:
        report[name] = dict(tp=int(sum(pred & positive)), fp=int(sum(pred & ~positive)),
                            fn=int(sum(~pred & positive)), tn=int(sum(~pred & ~positive)),
                            reviews_per_100=float(100 * pred.mean()))
    for key, mask, sign in [('sensitivity', positive, 1), ('specificity', ~positive, -1)]:
        if mask.any():
            values = np.column_stack([a[mask], b[mask]]).astype(float)
            if sign == -1:
                values = 1 - values
            for i, name in enumerate(['reference', 'policy', 'paired_difference']):
                v = values[:, i] if i < 2 else values[:, 1] - values[:, 0]
                report.setdefault(key, {})[name] = {'value': float(v.mean()), **bootstrap_groups(v, groups[mask], np.mean)}
    return report


def run(task, external=None, nominal_ids=False):
    data = load_data(task)
    path = ROOT / 'models/saved' / PUBLISHED[task]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(3)
    model, cfg = load_model(task, path, device, require_published=True)
    study = 'skin_linked' if task == 'skin' and not nominal_ids else task
    policy_path = OUT / f'{study}_policy.json'
    output = OUT / f'{study}_replay.json'
    base = dict(checkpoint_sha256=digest(path), development_manifest_sha256=data['manifest_sha256'],
                protocol_sha256=digest(PROTOCOL), preprocessing=cfg['preprocessing'], classes=cfg['class_names'],
                calibration=cfg['calibration'])
    temperature = cfg['calibration']['temperature']
    skin = task == 'skin'
    if skin and not nominal_ids:
        base['linkage_amendment_sha256'] = digest(ROOT/'docs/LESION_LINKAGE_AMENDMENT_V1_1.md')
    target = cfg['class_names'].index('mel') if skin else 1
    if external is None:
        policy = dict(base)
        if not skin:
            y, z, alt, _ = score(task, data['val']['rows'], model, cfg, device)
            p, q = [probabilities(v, temperature)[:, 1] for v in (z, alt)]
            matched = [float((v[y == 0] < chest_threshold(y, v)).mean()) for v in (p, q)]
            policy['validation'] = dict(n=len(y), specificity_at_floor=matched,
                mean_score_shift=float((q-p).mean()), mean_abs_score_shift=float(abs(q-p).mean()),
                flips=int(sum((p >= .5) != (q >= .5))),
                counts_at_half=describe(y, p >= .5, q >= .5, np.array(data['val']['groups'])))
            policy['candidate_advanced'] = matched[1] > matched[0]
        cal = data['calibration']['rows']
        if skin:
            cal = index_lesions(cal, verified_groups=not nominal_ids)
        y, z, alt, _ = score(task, cal, model, cfg, device)
        policy['calibration_units'] = len(cal)
        if skin:
            pred = z.argmax(1)
            policy['thresholds'] = [choose_threshold(sweep(y, pred, v, target), 10)['threshold']
                                    for v in (probabilities(z, temperature)[:, target], alt)]
        else:
            policy['edge_temperature'] = fit_temperature(alt, y)
            policy['thresholds'] = [chest_threshold(y, probabilities(v, t)[:, 1])
                                    for v, t in [(z, temperature), (alt, policy['edge_temperature'])]]
        if policy_path.exists() and json.loads(policy_path.read_text()) != policy:
            raise ValueError('Frozen policy differs. Use a new study version.')
        write_json(policy_path, policy)
        rows = data['test']['rows']
    else:
        from research_manifest import external_rows, exclusions
        rows = external_rows(task, external)
        output = OUT / f'{study}_{digest(external)}.json'
        policy = json.loads(policy_path.read_text())
        if any(policy[k] != v for k, v in base.items()):
            raise ValueError('Frozen policy provenance differs')
    n_images = len(rows)
    if skin:
        rows = index_lesions(rows, verified_groups=not nominal_ids)
    y, z, alt, latency = score(task, rows, model, cfg, device)
    p = probabilities(z, temperature)[:, target]
    groups = np.array([r.get('participant_id') or r['group_id'] for r in rows])
    thresholds = policy['thresholds']
    ordinary = (z.argmax(1) == target) if skin else (p >= .5)
    truth = y == target
    if skin:
        arms = {'score_review': ordinary | (p >= thresholds[0]), 'orientation': ordinary | (alt >= thresholds[1])}
    else:
        q = probabilities(alt, policy['edge_temperature'])[:, 1]
        arms = {'edge_padding': q >= thresholds[1]}
    reference = ordinary if skin else p >= thresholds[0]
    result = dict(**base, policy_sha256=digest(policy_path), eligible_images=n_images, evaluated_units=len(rows),
                  excluded_secondary_views=n_images-len(rows), manifest_sha256=digest(external) if external else data['manifest_sha256'],
                  population='supplied cohort pending provenance review' if external else 'internal replay',
                  groups=len(set(groups)), extra_orientation_ms_per_unit=latency if skin else None, arms={})
    if external:
        result['screening'] = exclusions(external)
    result['decision_context'] = ('Offline review; independent lesion-level validation required' if skin else
        'Candidate eligible for independent comparison' if policy['candidate_advanced'] else
        'Padding stress test only; intervention failed development criterion')
    for name, pred in arms.items():
        summary = describe(truth, reference, pred, groups)
        if skin:
            negatives = int((~truth).sum())
            summary['false_reviews_per_100_nonmelanoma'] = 100 * summary['policy']['fp'] / negatives if negatives else None
            extra_work = 100 * (pred.astype(int)-reference.astype(int))
            summary['extra_reviews_per_100_interval'] = bootstrap_groups(extra_work,groups,np.mean)
            summary['meets_measured_endpoints'] = (summary['policy']['tp'] > summary['reference']['tp']
                and summary['false_reviews_per_100_nonmelanoma'] <= 10) if negatives and truth.any() else None
            summary['by_ordinary_call'] = {}
            for cls in ('nv', 'bkl'):
                match = z.argmax(1) == cfg['class_names'].index(cls)
                summary['by_ordinary_call'][cls] = dict(melanomas=int(sum(match & truth)),
                    recovered=int(sum(match & truth & pred)), additional_nonmelanomas=int(sum(match & ~truth & pred)))
        else:
            summary['reference_at_half'] = describe(truth, ordinary, ordinary, groups)['reference']
            paired = probabilities(alt, temperature)[:, 1] - p
            summary['fixed_temperature_perturbation'] = dict(mean_shift=float(paired.mean()), mean_abs_shift=float(abs(paired).mean()),
                flips_at_half=int(sum(ordinary != ((p + paired) >= .5))),
                counts=describe(truth, ordinary, (p+paired) >= .5, groups))
        summary['subgroups'] = {}
        for field in (('device','clinic','skin_tone') if skin else ('site','protocol')):
            values = np.array([r.get(field) or 'missing' for r in rows])
            summary['subgroups'][field] = {v: describe(truth[values==v], reference[values==v], pred[values==v],
                groups[values==v]) for v in np.unique(values)}
        result['arms'][name] = summary
    write_json(output, result)
    print(output, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=['pneumonia','skin'])
    parser.add_argument('--external', type=Path)
    parser.add_argument('--nominal-ids', action='store_true', help='Reproduce the archived nominal-lesion internal replay')
    args = parser.parse_args()
    if args.nominal_ids and (args.external or args.task != 'skin'):
        parser.error('--nominal-ids is only for historical skin replay')
    run(args.task, args.external, args.nominal_ids)
