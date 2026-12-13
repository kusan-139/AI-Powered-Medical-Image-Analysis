"""Generate the offline results table and verify counts independently from paired CSV rows."""
import csv
import sys
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'outputs/chest-densenet/20261213'

sys.path.insert(0, str(ROOT / "src"))
from models.saved_paths import study_path


def load(path):
    return json.loads((OUT/path).read_text(encoding='utf-8'))


def verify(path, target):
    if hashlib.sha256(path.read_bytes()).hexdigest() != target:
        raise ValueError(f'Artifact mismatch: {path.name}')


def check(result):
    verify(OUT/'frozen.json', result['frozen_sha256'])
    verify(OUT/'test.csv', result['predictions_sha256'])
    with (OUT/'test.csv').open(encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 621 or len({r['image'] for r in rows}) != 621 or len({r['group'] for r in rows}) != 431:
        raise ValueError('Unexpected historical membership')
    y = np.array([int(r['label']) for r in rows])
    for k, model in result['models'].items():
        verify(study_path(ROOT, model['checkpoint']), model['sha256'])
        scores = np.array([float(r[k]) for r in rows])
        np.testing.assert_allclose(roc_auc_score(y, scores), result['ordinary'][k]['auc_roc'])
        for mode, t in [('at98', model['threshold']), ('at50', .5)]:
            pred = scores >= t
            np.testing.assert_array_equal(pred, [int(r[k+'_'+mode]) for r in rows])
            m = result[mode][k]
            np.testing.assert_array_equal(confusion_matrix(y, pred).ravel(), [m[s] for s in ('tn','fp','fn','tp')])
            np.testing.assert_allclose((pred == y).mean(), m['accuracy'])
    for mode, expected in [('at98', [383,4,174,60]), ('at50', [386,1,169,65])]:
        np.testing.assert_array_equal([result[mode]['B2'][k] for k in ('tp','fn','tn','fp')], expected)


def table(report, mode):
    r = report[mode]
    lines = ['| Measure | EfficientNet-B2 | DenseNet-121 | Change | Paired 95% interval |',
             '|---|---:|---:|---:|---:|']
    for key, name in [('fp','False alerts / 234'), ('tn','Normals cleared / 234'),
                      ('tp','Detected / 387'), ('fn','Missed / 387'), ('specificity','Specificity'),
                      ('sensitivity','Sensitivity'), ('accuracy','Accuracy'), ('balanced_accuracy','Balanced accuracy'),
                      ('precision','Pneumonia precision'), ('pneumonia_F1','Pneumonia F1'), ('alert_rate','Alert rate')]:
        a, b = r['B2'][key], r['D121'][key]
        count = isinstance(a, int)
        values = f'{a} | {b} | {b-a:+d}' if count else f'{a:.2%} | {b:.2%} | {(b-a)*100:+.2f} pp'
        ci = r['paired_intervals'].get(key, {}).get('paired_difference')
        interval = f"{100*ci['lower']:+.2f} to {100*ci['upper']:+.2f} pp" if ci else 'â€”'
        lines.append(f'| {name} | {values} | {interval} |')
    lines += ['', f"DenseNet cleared {r['cleared_false_alerts']} B2 false alerts and introduced "
              f"{r['new_false_alerts']} new ones. It recovered {r['recovered_pneumonias']} missed "
              f"pneumonia images and newly missed {r['newly_missed_pneumonias']}.", '']
    return lines


def main():
    r = load('comparison.json')
    check(r)
    status = load('train/status.json')
    lines = ['# Chest X-ray v2 model comparison', '',
             'Single-seed historical replay on 621 images in 431 filename-based groups. '
             'The groups are patient proxies. Of these images, 554 also match the earlier test by decoded hash. '
             'This study leaves the published B2 checkpoint and dashboard unchanged.', '',
             '## Training and calibration', '',
             'Both models use the same 3,979 training, 623 validation and 604 calibration images. '
             'The manifest excludes 29 duplicate images. B2 is the existing published model. '
             'DenseNet used the same trainer with manually loaded torchvision ImageNet weights. '
             'The automatic pretrained download flag is off. The source digest is in inputs.json. '
             'Pretraining recipes differ, so the comparison cannot isolate architecture alone.', '',
             f"DenseNet reached validation early stopping at epoch {status['last_complete_epoch']} after "
             f"{status['total_steps']} updates. Epoch {status['best_epoch']} was selected "
             f"at {status['best_metric']:.3%} validation balanced accuracy.", '',
             '| Model | Validation specificity at 98% floor | Temperature | Calibrated cutoff | Calibration sensitivity |',
             '|---|---:|---:|---:|---:|']
    for key, m in r['models'].items():
        lines.append(f"| {key} | {m['validation_at_floor']['specificity']:.2%} | {m['temperature']:.6f} | "
                     f"{m['threshold']:.9f} | {m['calibration']['tp']}/438 |")
    lines += ['', 'Validation advancement ' + ('passed.' if r['validation_advanced'] else
              'failed because specificity did not increase at the sensitivity floor.'),
              'The validation comparison uses validation ranks. Only the calibration cutoffs apply to the test images.',
              '', '## Historical replay at the 98% calibration target', '', *table(r, 'at98'),
              '## Historical replay at 0.50', '', *table(r, 'at50'),
              '## Ranking and probability quality', '',
              '| Measure | EfficientNet-B2 | DenseNet-121 |', '|---|---:|---:|']
    for name, fn in [('AUROC', lambda m: m['auc_roc']),
                     ('Pneumonia average precision', lambda m: m['per_class']['Pneumonia']['average_precision']),
                     ('Macro F1 at 0.50', lambda m: m['f1']),
                     ('Top-label ECE, 10 bins', lambda m: m['calibration']['ece_10_equal_width_top_label']),
                     ('Negative log likelihood', lambda m: m['calibration']['nll']),
                     ('Summed Brier score', lambda m: m['calibration']['brier_multiclass_sum'])]:
        lines.append(f"| {name} | {fn(r['ordinary']['B2']):.5f} | {fn(r['ordinary']['D121']):.5f} |")
    ci = r['AUROC_D121_minus_B2']
    lines += ['', f"AUROC change {ci['value']:+.5f} (95% interval {ci['lower']:+.5f} to {ci['upper']:+.5f}). "
              'Lower ECE, negative log likelihood and Brier are preferable. All changes are DenseNet minus B2. '
              'Intervals use 300 paired group bootstrap draws with seed 2026. For sensitivity and specificity '
              'only the relevant reference class is resampled. These intervals exclude training-seed variation.',
              '', '## Reproduction', '',
              'Run from the project root with the archived provider-v3 training configuration, predictions, '
              'policy, source data and pretrained weights available. The training command reuses a completed run. '
              'For fresh training use an isolated copy containing the protocol and no prior run artifacts.', '',
              '~~~powershell', 'python scripts/study_v2/train_chest_densenet.py',
              'python scripts/study_v2/compare_chest_densenet.py', 'python scripts/study_v2/report_chest_densenet.py',
              'python -m unittest discover -s tests -v', '~~~', '',
              'The report checks both checkpoint hashes and reconstructs both confusion matrices and AUROCs '
              'from test.csv. B2 decisions agree with the archived replay at both cutoffs.', '',
              '## Numerical audit', '',
              'The threshold study used batches of 8. The archived classifier report used 16. '
              'The first comparison against the archive exceeded the absolute probability tolerance of 1e-5 '
              'at batch size 8. At 16, the maximum B2 probability discrepancy against the archive was '
              f"{r['max_B2_probability_difference']:.8g}. The tables use 16 for both models. "
              'The frozen policies did not change.', '']
    for key, batch in r['batch16_vs_8'].items():
        lines.append(f"- {key} maximum probability shift {batch['max_abs_delta']:.8g}. "
                     f"Changed decisions at the calibrated cutoff {batch['at98']['changed']}/621 "
                     f"and at 0.50 {batch['at50']['changed']}/621.")
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('Verified paired rows and checkpoints', OUT/'RESULTS.md')


if __name__ == '__main__':
    main()
