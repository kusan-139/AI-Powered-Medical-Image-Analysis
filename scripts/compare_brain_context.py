"""Compare center-only and three-slice U-Nets on patient-grouped development data."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from audit_brain_thresholds import collect_masks, measure, THRESHOLDS
from data.datasets import create_dataloaders
from data.manifests import ROOT, digest, load_data, write_json
from data.mri_context import slice_key
from evaluation.validated_metrics import bootstrap_groups, overlap
from training.trainer import Trainer, build_model
from utils.config import load_config

RUNS = ROOT / 'models/runs/mri-context'


def split_partition(rows, patients):
    selected = [row for row in rows if row['participant_id'] in patients]
    return {
        'images': [str(ROOT / row['image_path']) for row in selected],
        'masks': [str(ROOT / row['mask_path']) for row in selected],
        'labels': [row['label'] for row in selected],
        'groups': [row['participant_id'] for row in selected], 'rows': selected,
    }


def development_fold(data, number):
    rows = data['train']['rows'] + data['val']['rows']
    patients = sorted({row['participant_id'] for row in rows})
    reserved = {row['participant_id'] for row in data['test']['rows']}
    if reserved.intersection(patients):
        raise ValueError('Internal test participant in development')
    random.Random(42).shuffle(patients)
    outer = set(patients[number-1::3])
    remaining = [patient for patient in patients if patient not in outer]
    random.Random(100 + number).shuffle(remaining)
    inner = set(remaining[:12])
    train = set(remaining[12:])
    result = {key: data[key] for key in ('class_names', 'num_classes', 'version')}
    for name, selected in [('train', train), ('val', inner)]:
        result[name] = split_partition(rows, selected)
    fingerprint = json.dumps([data['manifest_sha256'], sorted(train), sorted(inner), sorted(outer)])
    result['manifest_sha256'] = hashlib.sha256(fingerprint.encode()).hexdigest()
    return result, split_partition(rows, outer)


def train(run, data, context, args):
    status = run / 'status.json'
    best = run / 'best.pt'
    if status.is_file() and best.is_file():
        previous = json.loads(status.read_text(encoding='utf-8'))
        desired = 'smoke only' if args.smoke else 'validation early stopping'
        if previous['status'] == desired:
            return desired
    config = load_config(str(ROOT / 'src/config.yaml'))
    latest = run / 'latest.pt'
    config['training'].update(
        brain_context=context, weights_only_best=True, smoke=args.smoke,
        max_minutes=args.max_minutes, resume=str(latest) if latest.is_file() else None,
    )
    trainer = Trainer('brain', epochs=args.epochs, config=config, output_dir=run, experiment_data=data)
    status_text = trainer.run()
    del trainer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return status_text


def scores(checkpoint, subset, expected_fingerprint):
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    config = saved['task_config']
    if config['manifest_sha256'] != expected_fingerprint:
        raise ValueError('Checkpoint and fold fingerprint differ')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_model('brain', config, False).to(device).eval()
    model.load_state_dict(saved['model_state_dict'], strict=True)
    loader = create_dataloaders('brain', {'val': subset}, batch_size=8, img_size=config['input_size'],
                                brain_context=config.get('brain_context', False))['val']
    return collect_masks(model, loader, device)


def scan_index(subset):
    scans = defaultdict(list)
    for i, image in enumerate(subset['images']):
        scan, _ = slice_key(image)
        scans[scan.name].append(i)
    return scans


def risk_rows(center, context, targets, scans, threshold):
    results = []
    for scan, indexes in scans.items():
        a = center[indexes] >= .5
        b = context[indexes] >= threshold
        truth = targets[indexes]
        disagreement = 1 - float(overlap([[(a & b).sum(), a.sum(), b.sum()]])[0][0])
        dice = float(overlap([[(b & truth).sum(), b.sum(), truth.sum()]])[0][0])
        results.append({
            'scan': scan, 'disagreement': disagreement, 'both_empty': bool(not (a.any() or b.any())),
            'dice': dice, 'poor_mask': dice < .60,
            'complete_miss': bool(truth.any() and not b.any()),
        })
    return results


def select_review(inner_rows, budget=.25):
    thresholds = [float(np.nextafter(1., 2.))] + sorted({row['disagreement'] for row in inner_rows})
    candidates = []
    for threshold in thresholds:
        flagged = [row for row in inner_rows if row['disagreement'] >= threshold]
        if len(flagged) <= len(inner_rows)*budget:
            candidates.append((sum(row['poor_mask'] for row in flagged), -len(flagged), threshold))
    return max(candidates)[2]


def review_summary(rows, threshold, flag_both_empty=False):
    flagged = [r for r in rows if r['disagreement'] >= threshold or (flag_both_empty and r['both_empty'])]
    poor = sum(r['poor_mask'] for r in rows)
    caught = sum(r['poor_mask'] for r in flagged)
    return {
        'scans': len(rows), 'reviewed': len(flagged), 'review_fraction': len(flagged)/len(rows),
        'poor_masks': poor, 'poor_masks_caught': caught, 'poor_mask_recall': caught/poor if poor else None,
        'complete_misses': sum(r['complete_miss'] for r in rows),
        'complete_misses_caught': sum(r['complete_miss'] for r in flagged),
    }


def compare_fold(output, fold, outer):
    center = output / 'center'
    context = output / 'context'
    fingerprint = fold['manifest_sha256']
    inner = fold['val']
    inner_scans = scan_index(inner)
    a, y = scores(center / 'best.pt', inner, fingerprint)
    b, y2 = scores(context / 'best.pt', inner, fingerprint)
    np.testing.assert_array_equal(y, y2)
    baseline = measure(a, y, inner['groups'], inner_scans, .5)
    cap = baseline['mean_false_positive_pixels_per_scan']
    options = [measure(b, y, inner['groups'], inner_scans, threshold) for threshold in THRESHOLDS]
    feasible = [row for row in options if row['mean_false_positive_pixels_per_scan'] <= cap]
    selected = max(feasible, key=lambda row: (row['patient_dice'], -row['positive_slices_empty'])) if feasible else None
    threshold = selected['threshold'] if selected is not None else .5
    review_threshold = select_review(risk_rows(a, b, y, inner_scans, threshold))
    policy_path = output / 'frozen_fold_policy.json'
    policy = {
        'context_threshold': threshold, 'inner_fp_matched': selected is not None, 'inner_fp_cap': cap,
        'disagreement_threshold': review_threshold, 'review_calibration_budget': .25,
        'poor_mask_definition': 'Scan aggregate Dice below 0.60',
        'fold_fingerprint': fingerprint,
        'center_checkpoint_sha256': digest(center / 'best.pt'),
        'context_checkpoint_sha256': digest(context / 'best.pt'),
    }
    if policy_path.exists() and json.loads(policy_path.read_text(encoding='utf-8')) != policy:
        existing = json.loads(policy_path.read_text(encoding='utf-8'))
        if any(policy.get(key) != value for key, value in existing.items()):
            raise ValueError('Frozen fold policy differs from the proposed policy')
    write_json(policy_path, policy)
    del a, b, y, y2
    a, y = scores(center / 'best.pt', outer, fingerprint)
    b, y2 = scores(context / 'best.pt', outer, fingerprint)
    np.testing.assert_array_equal(y, y2)
    scans = scan_index(outer)
    risks = risk_rows(a, b, y, scans, threshold)
    center_scores = measure(a, y, outer['groups'], scans, .5)
    fixed_context_scores = measure(b, y, outer['groups'], scans, .5)
    selected_context_scores = measure(b, y, outer['groups'], scans, threshold)
    lowest = sorted(scans, key=lambda scan: (center_scores['scans'][scan]['patient_dice'], scan))
    lowest = lowest[:max(1, len(lowest)//4)]
    write_json(output / 'outer_validation.json', {
        'fingerprint': fingerprint,
        'frozen_policy_sha256': digest(policy_path),
        'center_fixed': center_scores, 'context_fixed': fixed_context_scores,
        'context_inner_selected': selected_context_scores,
        'lowest_center_dice_quartile': {scan: {
            'center_fixed': center_scores['scans'][scan],
            'context_inner_selected': selected_context_scores['scans'][scan],
        } for scan in lowest},
        'disagreement_review': review_summary(risks, review_threshold),
        'disagreement_or_both_empty_review': review_summary(risks, review_threshold, flag_both_empty=True),
        'review_scores': risks,
    })


def run_fold(data, number, args):
    fold, outer = development_fold(data, number)
    output = RUNS / f'fold-{number}'
    if (output / 'outer_validation.json').is_file():
        previous = json.loads((output / 'outer_validation.json').read_text(encoding='utf-8'))
        if previous['fingerprint'] != fold['manifest_sha256']:
            raise ValueError('Completed comparison belongs to a different fold')
        policy = json.loads((output / 'frozen_fold_policy.json').read_text(encoding='utf-8'))
        for name in ('center', 'context'):
            expected = policy.get(f'{name}_checkpoint_sha256')
            if expected is not None and digest(output / name / 'best.pt') != expected:
                raise ValueError('Completed comparison checkpoint has changed')
        if previous.get('frozen_policy_sha256') is not None:
            if previous['frozen_policy_sha256'] != digest(output / 'frozen_fold_policy.json'):
                raise ValueError('Completed comparison policy has changed')
        return True
    for name, context in [('center', False), ('context', True)]:
        run = output / name
        if train(run, fold, context, args) != 'validation early stopping':
            return False
        # Completed folds retain the selected model and history. Release resumable optimizer state.
        (run / 'latest.pt').unlink(missing_ok=True)
    compare_fold(output, fold, outer)
    return True


def summarize_folds():
    reports = [json.loads((RUNS / f'fold-{i}/outer_validation.json').read_text(encoding='utf-8'))
               for i in range(1, 4)]
    result = {}
    patient_scores = {}
    for arm in ('center_fixed', 'context_fixed', 'context_inner_selected'):
        by_patient = {}
        burdens = []
        for report in reports:
            for scan in report[arm]['scans'].values():
                by_patient[scan['participant']] = scan['patient_dice']
                burdens.append(scan['false_positive_pixels'])
        if len(by_patient) != 93:
            raise ValueError('Expected one outer evaluation per development patient')
        patient_scores[arm] = by_patient
        result[arm] = {
            'mean_patient_dice': float(np.mean(list(by_patient.values()))),
            'p10_patient_dice': float(np.quantile(list(by_patient.values()), .1)),
            'positive_slices_empty': sum(report[arm]['positive_slices_empty'] for report in reports),
            'positive_slices': sum(report[arm]['positive_slices'] for report in reports),
            'mean_false_positive_pixels_per_scan': float(np.mean(burdens)),
        }
    baseline = patient_scores['center_fixed']
    for arm in ('context_fixed', 'context_inner_selected'):
        changes = [patient_scores[arm][patient] - baseline[patient] for patient in baseline]
        result[arm]['paired_dice_difference_interval'] = bootstrap_groups(changes, list(baseline), np.mean)
    for policy in ('disagreement_review', 'disagreement_or_both_empty_review'):
        merged = {key: sum(report[policy][key] for report in reports) for key in (
            'scans', 'reviewed', 'poor_masks', 'poor_masks_caught', 'complete_misses', 'complete_misses_caught')}
        merged['review_fraction'] = merged['reviewed'] / merged['scans']
        merged['poor_mask_recall'] = merged['poor_masks_caught'] / merged['poor_masks'] if merged['poor_masks'] else None
        result[policy] = merged
    write_json(RUNS / 'paired_folds_summary.json', result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--fold', type=int, choices=(1, 2, 3), help='Patient-grouped outer fold')
    mode.add_argument('--all-folds', action='store_true', help='Run all three paired folds sequentially')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--max-minutes', type=float)
    args = parser.parse_args()
    data = load_data('brain')
    if args.fold is None and not args.all_folds:
        run = RUNS / ('smoke' if args.smoke else 'holdout') / 'context'
        development = {key: value for key, value in data.items() if key in
                       ('class_names', 'num_classes', 'manifest_sha256', 'version', 'train', 'val')}
        status = train(run, development, True, args)
        if status == 'validation early stopping':
            val = development['val']
            p, y = scores(run / 'best.pt', val, development['manifest_sha256'])
            write_json(run / 'holdout_validation.json', measure(p, y, val['groups'], scan_index(val), .5))
        return
    if args.smoke:
        parser.error('Use the holdout path for the smoke run')
    for number in range(1, 4) if args.all_folds else (args.fold,):
        if not run_fold(data, number, args):
            return
    if all((RUNS / f'fold-{i}/outer_validation.json').is_file() for i in range(1, 4)):
        summarize_folds()


if __name__ == '__main__':
    main()
