"""Validation-only MRI threshold and false-component audit."""

import csv
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from data.datasets import create_dataloaders
from data.manifests import ROOT, digest, load_data, write_json
from data.mri_context import slice_key
from evaluation.validated_metrics import segmentation_metrics
from models.checkpoint import load_model

OUTPUT = ROOT / 'outputs/repair-v3-verification/mri_validation_audit'
THRESHOLDS = np.arange(1, 20) / 20


def save_visual_audit(probabilities, target, paths, table):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout='constrained')
    thresholds = [row['threshold'] for row in table]
    for ax, key, label in zip(axes, (
            'patient_dice', 'positive_slices_empty', 'mean_false_positive_pixels_per_scan'),
            ('Mean patient Dice', 'Positive slices with empty mask', 'Mean false-positive pixels per scan')):
        ax.plot(thresholds, [row[key] for row in table], marker='.')
        ax.axvline(.5, linestyle='--', color='gray')
        ax.set(xlabel='Mask threshold', ylabel=label)
        ax.grid(alpha=.2)
    fig.savefig(OUTPUT / 'threshold_tradeoff.png', dpi=160)
    plt.close(fig)
    predicted = probabilities >= .5
    missed = np.flatnonzero(target.any((1, 2)) & ~predicted.any((1, 2))).tolist()
    negative_marks = np.flatnonzero(~target.any((1, 2)) & predicted.any((1, 2))).tolist()
    negative_marks.sort(key=lambda i: (-predicted[i].sum(), i))
    selected = missed + negative_marks[:12]
    for start in range(0, len(selected), 12):
        page = selected[start:start+12]
        sheet = Image.new('RGB', (1024, 300*((len(page)+3)//4)), 'white')
        draw = ImageDraw.Draw(sheet)
        for cell, index in enumerate(page):
            with Image.open(paths[index]) as image:
                array = np.array(image.convert('RGB').resize((256, 256))).astype(float)
            # Green reference, red prediction. Both colors remain visible where masks overlap.
            array[target[index]] = .6*array[target[index]] + .4*np.array([0,255,0])
            array[predicted[index]] = .6*array[predicted[index]] + .4*np.array([255,0,0])
            x, y = (cell%4)*256, (cell//4)*300
            sheet.paste(Image.fromarray(array.clip(0,255).astype('uint8')), (x,y))
            draw.text((x+3,y+257), Path(paths[index]).stem[-32:], fill='black')
            draw.text((x+3,y+274), f"GT {target[index].sum()} px / pred {predicted[index].sum()} px", fill='black')
        sheet.save(OUTPUT / f'misses_and_false_foreground_{start//12+1}.jpg', quality=94)


@torch.inference_mode()
def collect_masks(model, loader, device):
    probabilities, targets = [], []
    for images, masks in loader:
        logits = model(images.to(device)).float()
        if not torch.isfinite(logits).all():
            raise ValueError('Nonfinite mask logits')
        probabilities.append(logits.sigmoid().cpu().numpy()[:, 0])
        targets.append(masks.numpy()[:, 0] > .5)
    return np.concatenate(probabilities), np.concatenate(targets)


def measure(probabilities, target, groups, scans, threshold):
    predicted = probabilities >= threshold
    counts = np.column_stack([
        (predicted & target).sum((1, 2)), predicted.sum((1, 2)),
        target.sum((1, 2)), np.full(len(target), target[0].size),
    ])
    scores = segmentation_metrics(counts, groups)
    fp = counts[:, 1] - counts[:, 0]
    negative = counts[:, 2] == 0
    per_scan = {}
    for scan, indexes in scans.items():
        group = groups[indexes[0]]
        per_scan[str(scan)] = {
            'participant': group, 'false_positive_pixels': int(fp[indexes].sum()),
            'negative_slice_false_positive_pixels': int(fp[indexes][negative[indexes]].sum()),
            'negative_slices_with_foreground': int((counts[indexes, 1][negative[indexes]] > 0).sum()),
            'positive_slices_with_empty_prediction': int(((counts[indexes, 2] > 0) & (counts[indexes, 1] == 0)).sum()),
            'positive_slices_without_target_overlap': int(((counts[indexes, 2] > 0) & (counts[indexes, 0] == 0)).sum()),
            'patient_dice': scores['patients'][group]['dice'],
        }
    return {
        'threshold': float(threshold), 'patient_dice': scores['patient_dice'],
        'positive_slices': scores['n_foreground_samples'],
        'positive_slices_empty': scores['positive_slices_empty_prediction'],
        'positive_slices_without_target_overlap': int(((counts[:, 2] > 0) & (counts[:, 0] == 0)).sum()),
        'negative_slices': scores['negative_slices'],
        'negative_slices_with_foreground': scores['negative_slices_with_false_positive'],
        'negative_pixel_false_positive_fraction': scores['negative_slice_false_positive_pixel_fraction'],
        'mean_false_positive_pixels_per_scan': float(np.mean([s['false_positive_pixels'] for s in per_scan.values()])),
        'scans': per_scan,
    }


def components_and_misses(probabilities, targets, scans, keys):
    predicted = probabilities >= .5
    connectivity_2d = np.ones((3, 3), dtype=np.uint8)
    connectivity_3d = np.ones((3, 3, 3), dtype=np.uint8)
    components, misses = [], []
    for scan, indexes in scans.items():
        numbers = [keys[i][1] for i in indexes]
        # A missing numeric index is a physical break in connectivity, represented by an empty plane.
        volume = np.zeros((numbers[-1] - numbers[0] + 1,) + predicted.shape[1:], dtype=bool)
        volume[np.asarray(numbers) - numbers[0]] = predicted[indexes]
        volume_labels, _ = ndimage.label(volume, structure=connectivity_3d)
        volumes = np.bincount(volume_labels.ravel())
        persistence = defaultdict(int)
        for plane in volume_labels:
            for component in np.unique(plane[plane > 0]):
                persistence[int(component)] += 1
        for i, number in zip(indexes, numbers):
            area = int(targets[i].sum())
            if area and not predicted[i].any():
                misses.append(dict(scan=str(scan), slice=number, target_pixels=area,
                                   relative_position=(number-numbers[0])/max(1,numbers[-1]-numbers[0]),
                                   peak_model_score=float(probabilities[i].max())))
            if area or not predicted[i].any():
                continue
            labels, n = ndimage.label(predicted[i], structure=connectivity_2d)
            for component in range(1, n + 1):
                region = labels == component
                connected = int(volume_labels[number-numbers[0]][region][0])
                components.append(dict(scan=str(scan), slice=number, pixels=int(region.sum()),
                                       connected_volume_pixels=int(volumes[connected]),
                                       connected_slices=persistence[connected]))
    return components, misses


def main():
    data = load_data('brain')
    validation = data['val']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(4)
    checkpoint = ROOT / 'models/saved/brain_unet_resnet34.pt'
    model, config = load_model('brain', checkpoint, device, require_published=True)
    loader = create_dataloaders('brain', {'val': validation}, batch_size=8, img_size=config['input_size'])['val']
    p, y = collect_masks(model, loader, device)
    groups = [row['participant_id'] for row in validation['rows']]
    keys = [slice_key(path) for path in validation['images']]
    scans = defaultdict(list)
    for index, (scan, _) in enumerate(keys):
        scans[scan.relative_to(ROOT).as_posix()].append(index)
    for indexes in scans.values():
        indexes.sort(key=lambda index: keys[index][1])
        if len({keys[i][1] for i in indexes}) != len(indexes):
            raise ValueError('Duplicate slice in validation scan')
    table = [measure(p, y, groups, scans, threshold) for threshold in THRESHOLDS]
    components, misses = components_and_misses(p, y, scans, keys)
    previously_empty = (y.any((1, 2))) & ~(p >= .5).any((1, 2))
    first_threshold = float(THRESHOLDS[0])
    recovered = previously_empty & (p >= first_threshold).any((1, 2))
    recovered_overlapping_target = recovered & ((p >= first_threshold) & y).any((1, 2))
    baseline = next(row for row in table if row['threshold'] == .5)
    positive_sizes = y.sum((1, 2))
    positions = np.zeros(len(y))
    for indexes in scans.values():
        first, last = keys[indexes[0]][1], keys[indexes[-1]][1]
        positions[indexes] = [(keys[i][1]-first)/max(1,last-first) for i in indexes]
    review = {
        'checkpoint_sha256': digest(checkpoint), 'manifest_sha256': data['manifest_sha256'],
        'split': 'validation', 'patients': len(set(groups)), 'scans': len(scans),
        'raster_pixel_units': 'Counts on the 256 x 256 mask grid. Physical area and volume are unavailable.',
        'baseline': baseline, 'thresholds': table, 'missed_slices_at_0_5': misses,
        'lower_threshold_recovery': {
            'threshold': first_threshold, 'previously_empty_now_nonempty': int(recovered.sum()),
            'previously_empty_with_reference_overlap': int(recovered_overlapping_target.sum()),
        },
        'miss_sizes': {label: {
            'positive_slices': int(((positive_sizes >= lo) & (positive_sizes < hi)).sum()),
            'empty_predictions': sum(lo <= item['target_pixels'] < hi for item in misses),
        } for label, lo, hi in [('1–99', 1, 100), ('100–499', 100, 500), ('500+', 500, np.inf)]},
        'miss_positions': {label: {
            'positive_slices': int(((positions >= lo) & (positions < hi) & (positive_sizes > 0)).sum()),
            'empty_predictions': sum(lo <= item['relative_position'] < hi for item in misses),
        } for label, lo, hi in [('first third', 0, 1/3), ('middle third', 1/3, 2/3), ('last third', 2/3, 1.01)]},
        'negative_slice_components_at_0_5': {
            'count': len(components), 'at_most_10_pixels': sum(item['pixels'] <= 10 for item in components),
            'connected_to_multiple_slices': sum(item['connected_slices'] > 1 for item in components),
            'largest_pixels': max((item['pixels'] for item in components), default=0),
            'total_pixels': sum(item['pixels'] for item in components),
            'pixels_in_components_at_most_10': sum(item['pixels'] for item in components if item['pixels'] <= 10),
        },
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    save_visual_audit(p, y, validation['images'], table)
    write_json(OUTPUT / 'threshold_audit.json', review)
    for path, rows in [('thresholds.csv', [{k: v for k, v in row.items() if k != 'scans'} for row in table]),
                       ('negative_components.csv', components), ('missed_slices.csv', misses)]:
        if rows:
            with (OUTPUT / path).open('w', encoding='utf-8', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    print(OUTPUT / 'threshold_audit.json')


if __name__ == '__main__':
    main()
