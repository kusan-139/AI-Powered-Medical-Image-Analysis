"""Choose a melanoma review threshold on calibration and replay it on the internal test."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from data.manifests import ROOT, digest, load_data, write_json
from evaluation.validated_metrics import bootstrap_groups, probabilities


RUN = ROOT / 'models/runs/repair-v3/skin'
OUTPUT = ROOT / 'outputs/repair-v3-verification/melanoma_review'


def measures(y, predicted, flagged, melanoma):
    positive = y == melanoma
    baseline = predicted == melanoma
    added = flagged & ~baseline
    tp, fp = int((flagged & positive).sum()), int((flagged & ~positive).sum())
    return {
        'melanomas_flagged': tp, 'melanomas_missed': int(positive.sum()) - tp,
        'melanoma_sensitivity': tp / int(positive.sum()),
        'false_flags': fp, 'false_flags_per_100_nonmelanoma': 100 * fp / int((~positive).sum()),
        'total_reviews': int(flagged.sum()), 'extra_reviews': int(added.sum()),
        'extra_reviews_per_100_images': 100 * int(added.sum()) / len(y),
        'additional_melanomas_flagged': int((added & positive).sum()),
        'additional_nonmelanomas_flagged': int((added & ~positive).sum()),
    }


def choose_threshold(rows, capacity):
    eligible = [row for row in rows if row['false_flags_per_100_nonmelanoma'] <= capacity]
    if not eligible:
        raise ValueError('Capacity is lower than the false flag rate of existing melanoma calls')
    return max(eligible, key=lambda row: (row['melanomas_flagged'], -row['false_flags'], row['threshold']))


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def development_review(output, rows, labels, predicted, scores, classes):
    with (ROOT / 'data/raw/skin_lesion/HAM10000_metadata.csv').open(newline='', encoding='utf-8-sig') as handle:
        metadata = {row['image_id']: row for row in csv.DictReader(handle)}
    errors = []
    for index, (actual, guess) in enumerate(zip(labels, predicted)):
        actual, guess = classes[actual], classes[guess]
        if not ('mel' in (actual, guess) and {'nv', 'bkl'} & {actual, guess}):
            continue
        record = rows[index]
        meta = metadata[record['image_id']]
        errors.append({
            'image_id': record['image_id'], 'lesion_group': record['group_id'], 'reference': actual,
            'prediction': guess, 'melanoma_score': float(scores[index]),
            'diagnosis_source': meta['dx_type'], 'age': meta['age'], 'sex': meta['sex'],
            'location': meta['localization'], 'width': record['width'], 'height': record['height'],
            'image_path': record['image_path'],
        })
    errors.sort(key=lambda row: (row['reference'] != 'mel', row['prediction'], row['melanoma_score']))
    if not errors:
        return
    write_csv(output / 'development_confusions.csv', errors)
    for index in range(0, len(errors), 24):
        page = errors[index:index+24]
        sheet = Image.new('RGB', (1080, 164 * ((len(page)+5)//6)), 'white')
        draw = ImageDraw.Draw(sheet)
        for cell, row in enumerate(page):
            x, y = (cell % 6) * 180, (cell // 6) * 164
            with Image.open(ROOT / row['image_path']) as source:
                thumb = ImageOps.contain(source.convert('RGB'), (176, 128))
            sheet.paste(thumb, (x+(180-thumb.width)//2, y))
            draw.text((x+4, y+128), row['image_id'], fill='black')
            draw.text((x+4, y+143), f"{row['reference']} to {row['prediction']}  {row['diagnosis_source']}", fill='black')
        sheet.save(output / f'development_images_{index//24+1}.jpg', quality=91)
    return {f'{a} to {b}': count for (a, b), count in Counter((r['reference'], r['prediction']) for r in errors).items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capacity', type=float, default=10.0, help='Maximum calibration false flags per 100 non-melanomas')
    parser.add_argument('--output', type=Path, default=OUTPUT, help='Use a new output directory to freeze another operating point')
    args = parser.parse_args()
    if not 0 <= args.capacity <= 100:
        parser.error('capacity must be between 0 and 100')

    data = load_data('skin')
    classes = data['class_names']
    mel = classes.index('mel')
    calibration = json.loads((RUN / 'calibration.json').read_text(encoding='utf-8'))
    evaluation = json.loads((RUN / 'evaluation.json').read_text(encoding='utf-8'))
    served_hash = digest(ROOT / 'models/saved/skin_efficientnet_b1.pt')
    if (calibration['split'] != 'calibration'
        or calibration['manifest_sha256'] != data['manifest_sha256']
        or evaluation['manifest_sha256'] != data['manifest_sha256']
        or evaluation['checkpoint_sha256'] != served_hash
        or calibration['source_checkpoint_sha256'] != digest(RUN / 'best.pt')
        or evaluation['class_names'] != classes):
        raise ValueError('Saved predictions do not match the current Dermoscopy run')

    cal_path = RUN / 'calibration_predictions.npz'
    with np.load(cal_path, allow_pickle=False) as saved:
        y = saved['labels']
        p = probabilities(saved['logits'], calibration['temperature'])
    np.testing.assert_array_equal(y, data['calibration']['labels'])
    scores = p[:, mel]
    predicted = p.argmax(axis=1)
    thresholds = np.r_[np.nextafter(1.0, 2.0), np.sort(np.unique(scores))[::-1], 0.0]
    rows = [
        {'threshold': float(t), **measures(y, predicted, (predicted == mel) | (scores >= t), mel)}
        for t in thresholds
    ]
    baseline = rows[0]
    choice = choose_threshold(rows, args.capacity)
    scenarios = {str(cap): choose_threshold(rows, cap) for cap in (6, 8, 10, 15, 20)}

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    policy_path = output / 'operating_point.json'
    policy = {
        'use': 'Research replay. Capacity is an example unless provided by the review team.',
        'rule': 'Review existing melanoma predictions or scores at or above threshold.',
        'selection': 'Maximize melanoma sensitivity under the calibration false flag cap. Prefer fewer false flags, then higher threshold.',
        'calibration_capacity': args.capacity, 'manifest_sha256': data['manifest_sha256'],
        'checkpoint_sha256': served_hash, 'calibration_predictions_sha256': digest(cal_path),
        'melanoma_class': mel, 'temperature': calibration['temperature'],
        'calibration_baseline': baseline, 'calibration_selected': choice,
        'calibration_scenarios': scenarios,
    }
    if policy_path.exists() and json.loads(policy_path.read_text(encoding='utf-8')) != policy:
        raise ValueError('The operating point is already frozen in this output directory')
    write_json(policy_path, policy)
    write_csv(output / 'calibration_sweep.csv', rows)
    fig, ax = plt.subplots(figsize=(7.6, 4.5), layout='constrained')
    ax.step([r['false_flags_per_100_nonmelanoma'] for r in rows],
            [100*r['melanoma_sensitivity'] for r in rows], where='post', color='#225a50')
    for label, row in [('Seven-class melanoma calls', baseline), ('Selected review flag', choice)]:
        ax.scatter(row['false_flags_per_100_nonmelanoma'], 100*row['melanoma_sensitivity'], label=label, zorder=3)
    ax.set(xlabel='False flags per 100 non-melanoma images', ylabel='Melanoma sensitivity (%)',
           title='Dermoscopy review workload on the calibration split', xlim=(0, 100), ylim=(0, 102))
    ax.grid(alpha=.25)
    ax.legend(loc='lower right')
    fig.savefig(output / 'calibration_tradeoff.png', dpi=170)
    plt.close(fig)
    errors = development_review(output, data['calibration']['rows'], y, predicted, scores, classes)

    # The threshold has already been written. This previously inspected test is a descriptive replay.
    test_path = RUN / 'test_predictions.npz'
    with np.load(test_path, allow_pickle=False) as saved:
        test_y = saved['labels']
        test_p = probabilities(saved['raw_logits'], calibration['temperature'])
        np.testing.assert_allclose(test_p, saved['calibrated_probabilities'], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(saved['groups'], data['test']['groups'])
    np.testing.assert_array_equal(test_y, data['test']['labels'])
    guesses = test_p.argmax(axis=1)
    base = guesses == mel
    flagged = base | (test_p[:, mel] >= choice['threshold'])
    internal = {
        'population': 'Previously inspected internal test',
        'policy_sha256': digest(policy_path), 'test_predictions_sha256': digest(test_path),
        'baseline': measures(test_y, guesses, base, mel), 'selected': measures(test_y, guesses, flagged, mel),
        'seven_class_accuracy': float((guesses == test_y).mean()),
        'recovered_melanomas_by_original_prediction': {
            classes[int(label)]: count for label, count in Counter(guesses[(test_y == mel) & ~base & flagged]).items()
        },
        'development_target_confusions': errors,
    }
    for name, target in [('sensitivity', test_y == mel), ('false_flag_rate', test_y != mel)]:
        internal[f'{name}_interval'] = bootstrap_groups(
            flagged[target], np.array(data['test']['groups'])[target], lambda flags: float(flags.mean()))
    write_json(output / 'internal_replay.json', internal)
    print(json.dumps({'threshold': choice['threshold'], 'calibration': choice, 'internal': internal}, indent=2))


if __name__ == '__main__':
    main()
