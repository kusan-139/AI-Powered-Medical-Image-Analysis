"""Prepare replacement chest X-ray and OCT manifests from the provider's split."""
from collections import Counter, defaultdict
from pathlib import Path
import re
from concurrent.futures import ThreadPoolExecutor

from sklearn.model_selection import train_test_split

from data.manifests import CLASSES, ROOT, VERSION, UnionFind, digest, inspect_image, manifest_directory, validate_rows, write_json

SOURCES = {'pneumonia': 'chest_xray_v2', 'oct': 'OCT'}
SUFFIXES = {'.jpg', '.jpeg', '.png'}
IMAGE_ID = re.compile(r'([A-Z]+)-([0-9]+)-([0-9]+)', re.ASCII)
PROVENANCE = 'https://data.mendeley.com/datasets/rscbjbr9sj/3'


def source_records(task):
    base = ROOT / 'data' / 'raw' / SOURCES[task]
    labels = {name.upper(): index for index, name in enumerate(CLASSES[task])}
    rows = []
    for split in ('train', 'test'):
        for name, label in labels.items():
            directory = base / split / name
            images = sorted(path for path in directory.iterdir() if path.suffix.lower() in SUFFIXES and not path.name.startswith('.'))
            if not images:
                raise ValueError(f'Empty source class: {directory}')
            for path in images:
                identifiers = IMAGE_ID.fullmatch(path.stem)
                if identifiers is None:
                    raise ValueError(f'Invalid source filename: {path}')
                prefix, patient, _ = identifiers.groups()
                allowed = {'BACTERIA', 'VIRUS', 'PNEUMONIA'} if task == 'pneumonia' and label == 1 else {name}
                if prefix not in allowed:
                    raise ValueError(f'Filename class disagrees with folder: {path}')
                rows.append(dict(image_path=path.relative_to(ROOT).as_posix(), image_id=path.stem,
                                 participant_id=str(int(patient)), original_split=split, split=split,
                                 label=label, **{'class': CLASSES[task][label]}, lesion_id=None,
                                 mask_path=None, mask_sha256=None, exclusion_reason=None))
    return sorted(rows, key=lambda row: row['image_path'])


def group_and_split(task, rows):
    # Group by numeric source patient ID regardless of disease prefix.
    # Union exact file/pixel matches before reserving any split.
    union = UnionFind([row['image_path'] for row in rows])
    for field in ('participant_id', 'sha256', 'pixel_sha256'):
        seen = {}
        for row in rows:
            key = row[field]
            union.join(row['image_path'], seen.setdefault(key, row['image_path']))
    by_group = defaultdict(list)
    for row in rows:
        group = union.find(row['image_path'])
        row.update(group_id=group, duplicate_group_id=group, group_type='source_filename_patient_and_exact_pixels')
        by_group[group].append(row)

    for members in by_group.values():
        by_pixels = defaultdict(list)
        for row in members:
            by_pixels[row['pixel_sha256']].append(row)
        has_test = any(row['original_split'] == 'test' for row in members)
        for identical in by_pixels.values():
            if len({row['label'] for row in identical}) > 1:
                for row in identical:
                    row.update(split='excluded', exclusion_reason='conflicting_labels_on_exact_pixels')
                continue
            eligible = [row for row in identical if not has_test or row['original_split'] == 'test']
            retained = eligible[0] if eligible else None
            for row in identical:
                if row not in eligible:
                    row.update(split='excluded', exclusion_reason='group_overlaps_source_test')
                elif row is not retained:
                    row.update(split='excluded', exclusion_reason='exact_pixel_duplicate',
                               retained_image=retained['image_path'])

    group_labels = {}
    for group, members in by_group.items():
        labels = Counter(row['label'] for row in members if row['split'] == 'train')
        if labels:
            group_labels[group] = min(labels, key=lambda label: (-labels[label], label))
    groups = sorted(group_labels)
    # Reserve both development splits within provider training only.
    train, reserve = train_test_split(groups, test_size=.24, random_state=314159,
                                    stratify=[group_labels[group] for group in groups])
    val, calibration = train_test_split(reserve, test_size=.5, random_state=314159,
                                        stratify=[group_labels[group] for group in reserve])
    assignment = {group: split for split, names in [('train', train), ('val', val), ('calibration', calibration)]
                  for group in names}
    for row in rows:
        if row['split'] == 'train':
            row['split'] = assignment[row['group_id']]
    validate_rows(rows, task)


def prepare_source(task):
    import json
    rows = source_records(task)
    print(f'{task}: inspecting {len(rows):,} source images', flush=True)
    def inspect(row):
        try:
            row.update(inspect_image(ROOT / row['image_path']))
        except (OSError, ValueError) as error:
            raise ValueError(f"Cannot read source image {row['image_path']}: {error}") from error
    with ThreadPoolExecutor(max_workers=4) as pool:
        for index, _ in enumerate(pool.map(inspect, rows), 1):
            if index % 10000 == 0:
                print(f'{task}: inspected {index:,} / {len(rows):,}', flush=True)
    group_and_split(task, rows)
    directory = manifest_directory(task)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'{task}.jsonl'
    content = ''.join(json.dumps(row, sort_keys=True, separators=(',', ':')) + '\n' for row in rows)
    if path.exists() and path.read_text(encoding='utf-8') != content:
        raise ValueError(f'{path.name} changed. Use a new manifest revision.')
    temp = path.with_suffix('.tmp')
    temp.write_text(content, encoding='utf-8', newline='\n')
    temp.replace(path)
    counts = {}
    for split in ('train', 'val', 'calibration', 'test', 'excluded'):
        subset = [row for row in rows if row['split'] == split]
        counts[split] = {'images': len(subset), 'groups': len({r['group_id'] for r in subset}),
                         'participants': len({r['participant_id'] for r in subset}),
                         'classes': dict(Counter(r['class'] for r in subset))}
    original = {name: {split: sum(r['class'] == name and r['original_split'] == split for r in rows)
                       for split in ('train', 'test')} for name in CLASSES[task]}
    report = {'version': VERSION, 'sha256': digest(path), 'classes': CLASSES[task], 'counts': counts,
              'source': PROVENANCE, 'source_folder': f'data/raw/{SOURCES[task]}', 'source_counts': original,
              'excluded': dict(Counter(r['exclusion_reason'] for r in rows if r['exclusion_reason'])),
              'patient_identity': 'source filename numeric identifier, diagnosis prefix ignored',
              'split_policy': 'Provider test reserved. Connected train groups touching provider test are excluded. Training groups split by patient and exact content into train, validation and calibration.',
              'test_previously_inspected': 'Source splitting and duplicate audit only. Prior chest source overlap may exist.'}
    write_json(directory / f'{task}_audit.json', report)
    print(task, counts, flush=True)
    return report

