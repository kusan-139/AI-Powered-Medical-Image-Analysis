"""Compare fine-tuning recipes on the existing split or matched development folds."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from data.manifests import ROOT, digest, load_data, write_json
from training.trainer import Trainer
from utils.config import load_config


RUNS = ROOT / 'models/runs/skin-finetuning'
RECIPES = ('full', 'partial')


def development_folds(data):
    rows = sorted(data['train']['rows'] + data['val']['rows'], key=lambda row: row['image_id'])
    group_labels = {}
    for row in rows:
        if group_labels.setdefault(row['group_id'], row['label']) != row['label']:
            raise ValueError('Inconsistent label within lesion group')
    groups = sorted(group_labels)
    labels = [group_labels[group] for group in groups]
    splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    for train, val in splitter.split(groups, labels):
        fold = {key: data[key] for key in ('class_names', 'num_classes', 'version')}
        fingerprint = hashlib.sha256(data['manifest_sha256'].encode())
        for split, indices in [('train', train), ('val', val)]:
            selected = {groups[index] for index in indices}
            subset = [row for row in rows if row['group_id'] in selected]
            fold[split] = {
                'rows': subset, 'images': [str(ROOT / row['image_path']) for row in subset],
                'labels': [row['label'] for row in subset], 'groups': [row['group_id'] for row in subset],
                'masks': [],
            }
            fingerprint.update(f"{split}\n".encode())
            fingerprint.update('\n'.join(row['image_id'] for row in subset).encode())
        fold['manifest_sha256'] = fingerprint.hexdigest()
        counts = np.bincount(fold['train']['labels'], minlength=len(data['class_names']))
        weights = np.sqrt(counts.sum() / (len(counts) * counts))
        fold['class_weights'] = (weights / weights.mean()).tolist()
        yield fold


def summarize(run, trainer, status):
    winner = min(trainer.selection_frontier, key=lambda row: (row['nll'], -row['f1'], row['epoch']))
    metrics = trainer.history[winner['epoch']-1]['validation_metrics']
    result = {
        'status': status,
        'stopping_epoch': trainer.epoch,
        'peak_macro_f1': max(row['val_metric'] for row in trainer.history),
        'selected_epoch': winner['epoch'],
        'selected_macro_f1': winner['f1'],
        'selected_nll': winner['nll'],
        'per_class_recall': {name: values['recall'] for name, values in metrics['per_class'].items()},
        'checkpoint': str(run / f"selection_epoch_{winner['epoch']}.pt"),
        'split_fingerprint': trainer.data['manifest_sha256'],
        'split_counts': {split: len(trainer.data[split]['images']) for split in ('train', 'val')},
    }
    write_json(run / 'comparison.json', result)
    print(result, flush=True)


def lock_recipe(root):
    """Use only paired, completed development folds to choose the recipe."""
    scores = {recipe: [] for recipe in RECIPES}
    for fold in range(1, 4):
        results = {
            recipe: json.loads((root / f'fold-{fold}' / recipe / 'comparison.json').read_text())
            for recipe in RECIPES
        }
        if any(result['status'] != 'validation early stopping' for result in results.values()):
            raise ValueError(f'Both recipes must complete fold {fold}')
        if results['full']['split_fingerprint'] != results['partial']['split_fingerprint']:
            raise ValueError(f'Recipes used different data in fold {fold}')
        for recipe, result in results.items():
            scores[recipe].append(result)
    means = {
        recipe: {
            key: float(np.mean([result[key] for result in results]))
            for key in ('selected_macro_f1', 'selected_nll')
        }
        for recipe, results in scores.items()
    }
    peak_f1 = max(values['selected_macro_f1'] for values in means.values())
    eligible = [recipe for recipe in RECIPES if peak_f1 - means[recipe]['selected_macro_f1'] <= .002]
    winner = min(eligible, key=lambda recipe: (means[recipe]['selected_nll'], recipe))
    locked = {'recipe': winner, 'fold_results': scores, 'means': means,
              'rule': 'Mean validation macro F1 across three paired folds. Use mean unweighted NLL within 0.002 of peak mean F1.'}
    path = root / 'recipe_lock.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8')) != locked:
        raise ValueError('Recipe lock already exists with different results')
    write_json(path, locked)
    print(winner, means, flush=True)


def evaluate_locked_recipe(root):
    """Calibrate and evaluate the selected holdout checkpoint in the experiment directory."""
    import torch
    from data.datasets import create_dataloaders
    from evaluation.evaluator import collect
    from evaluation.validated_metrics import classifier_metrics, fit_temperature, probabilities
    from models.checkpoint import load_model

    lock_path = root / 'recipe_lock.json'
    lock = json.loads(lock_path.read_text(encoding='utf-8'))
    recipe = lock['recipe']
    run = root / 'holdout' / recipe
    comparison = json.loads((run / 'comparison.json').read_text(encoding='utf-8'))
    if comparison['status'] != 'validation early stopping':
        raise ValueError('Complete the selected holdout training run before evaluation')
    source = Path(comparison['checkpoint'])
    report_path = root / 'locked_internal_test.json'
    if report_path.exists():
        raise ValueError(f'Locked evaluation already exists at {report_path}')
    data = load_data('skin')
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, config = load_model('skin', source, device, require_calibration=False)
    loaders = create_dataloaders('skin', data, batch_size=16, img_size=config['input_size'])
    calibration_logits, calibration_y = collect('skin', model, loaders['calibration'], device)
    temperature = fit_temperature(calibration_logits, calibration_y)
    test_logits, test_y = collect('skin', model, loaders['test'], device)
    result = {
        'recipe': recipe, 'recipe_lock_sha256': digest(lock_path),
        'checkpoint_sha256': digest(source), 'checkpoint': str(source),
        'manifest_sha256': data['manifest_sha256'], 'temperature': temperature,
        'selected_epoch': comparison['selected_epoch'],
        'calibration_images': len(calibration_y), 'test_images': len(test_y),
        'evaluation_population': 'Previously inspected internal test',
        'raw': classifier_metrics(test_y, probabilities(test_logits), data['class_names']),
        'calibrated': classifier_metrics(test_y, probabilities(test_logits, temperature), data['class_names']),
    }
    write_json(report_path, result)
    print(report_path, flush=True)


def train_comparison(root, split, fold, recipes, args):
    for recipe in recipes:
        run = root / split / recipe
        config = load_config(str(ROOT / 'src/config.yaml'))
        status_file = run / 'comparison.json'
        if status_file.exists():
            if json.loads(status_file.read_text(encoding='utf-8'))['status'] == 'validation early stopping':
                print(f'{split}/{recipe} already completed', flush=True)
                continue
        latest = run / 'latest.pt'
        config['training'].update(partial_skin=recipe=='partial', nll_selection=True,
                                  max_minutes=args.max_minutes, resume=str(latest) if latest.exists() else None)
        trainer = Trainer('skin', epochs=args.epochs, config=config, output_dir=run, experiment_data=fold)
        status = trainer.run()
        if trainer.selection_frontier:
            summarize(run, trainer, status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--fold', type=int, choices=(1, 2, 3), help='Omit to use the existing holdout')
    action.add_argument('--all-folds', action='store_true', help='Run all three folds sequentially')
    parser.add_argument('--recipe', choices=(*RECIPES, 'both'), default='both')
    parser.add_argument('--epochs', type=int, help='Operational epoch budget')
    parser.add_argument('--max-minutes', type=float, help='Operational time budget per run')
    parser.add_argument('--run-root', type=Path, default=RUNS)
    action.add_argument('--lock', action='store_true', help='Lock recipe from three completed paired folds')
    action.add_argument('--evaluate-locked', action='store_true', help='Evaluate an already locked recipe')
    args = parser.parse_args()
    root = args.run_root.resolve()
    if args.lock:
        lock_recipe(root)
        return
    if args.evaluate_locked:
        evaluate_locked_recipe(root)
        return
    recipes = RECIPES if args.recipe == 'both' else (args.recipe,)
    if args.fold is None and not args.all_folds:
        train_comparison(root, 'holdout', None, recipes, args)
        return
    for index, fold in enumerate(development_folds(load_data('skin')), 1):
        if args.all_folds or args.fold == index:
            train_comparison(root, f'fold-{index}', fold, recipes, args)


if __name__ == '__main__':
    main()
