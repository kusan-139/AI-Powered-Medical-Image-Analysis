"""Audit active cohorts and accept a curator-adjudicated external JSONL."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from data.manifests import ROOT, CLASSES, digest, inspect_image, load_manifest, write_json


def sources(task):
    rows, _ = load_manifest(task)
    if task == 'pneumonia':
        old = ROOT/'data/processed/repair-v3/pneumonia.jsonl'
        rows += [dict(json.loads(line), split='previous_' + json.loads(line)['split']) for line in old.open()]
    return rows


def hashes(rows):
    return np.array([int(r['dhash'], 16) for r in rows], dtype=np.uint64)


def compare(left, right):
    right_hashes = hashes(right)
    counts = Counter()
    examples = []
    for row, value in zip(left, hashes(left)):
        idx = np.flatnonzero(np.bitwise_count(right_hashes ^ value) <= 4)
        for j in idx:
            other = right[j]
            kind = ('same_file' if row['sha256'] == other['sha256'] else
                    'same_pixels' if row['pixel_sha256'] == other['pixel_sha256'] else 'possible_near_duplicate')
            counts[kind] += 1
            if len(examples) < 12:
                examples.append([row['image_path'], other['image_path'], kind])
    linkage = {}
    for field in ('participant_id','lesion_id','sha256','pixel_sha256'):
        linkage[field] = len({r.get(field) for r in left if r.get(field)} &
                             {r.get(field) for r in right if r.get(field)})
    return dict(pair_counts=counts, example_pairs=examples, shared_identifiers=linkage)


def audit(task):
    rows = sources(task)
    splits = sorted({r['split'] for r in rows if 'excluded' not in r['split']})
    pairs = {}
    for i, name in enumerate(splits):
        for other in splits[:i]:
            if name.startswith('previous_') and other.startswith('previous_'):
                continue
            pairs[f'{name}/{other}'] = compare([r for r in rows if r['split']==name],
                                              [r for r in rows if r['split']==other])
    if task == 'oct':
        from PIL import Image
        def thumbnail(row):
            with Image.open(ROOT/row['image_path']) as image:
                return np.asarray(image.convert('L').resize((128,128)),dtype=float)
        development = [r for r in rows if r['split'] in ('train','val','calibration')]
        values = hashes(development)
        screen = []
        for row in (r for r in rows if r['split']=='test'):
            distances = np.bitwise_count(values ^ np.uint64(int(row['dhash'],16)))
            for i in np.flatnonzero(distances <= 4):
                peer = development[i]
                a, b = thumbnail(row), thumbnail(peer)
                screen.append(dict(provider_test=row['image_path'], development=peer['image_path'],
                    dhash_distance=int(distances[i]), mean_absolute_gray_difference=float(abs(a-b).mean()),
                    thumbnail_correlation=float(np.corrcoef(a.ravel(),b.ravel())[0,1]) if a.std()*b.std() else None))
        write_json(ROOT/'outputs/research-v1/oct_test_similarity.json', screen)
    write_json(ROOT/'outputs/research-v1'/f'{task}_linkage.json', dict(
        manifest_sha256=load_manifest(task)[1]['sha256'], partitions=Counter(r['split'] for r in rows),
        exclusion_reasons=Counter(r.get('exclusion_reason') for r in rows if r.get('exclusion_reason')),
        missing_patient=sum(not r.get('participant_id') for r in rows), comparisons=pairs,
        method='Shared exact identifiers and 64-bit grayscale dHash Hamming distance <=4. Similarity requires adjudication.'))


def external_rows(task, manifest):
    rows = [json.loads(line) for line in manifest.read_text(encoding='utf8').splitlines()]
    required = ['image_id','image_path','participant_id','source','reference','linkage_review']
    required += {'skin':['lesion_id'], 'pneumonia':['age_years','frontal'],
                 'oct':['capture_id'], 'brain':['scan_id','mask_path','geometry_verified','slice_index']}[task]
    previous = sources(task)
    historical = {field: {r.get(field) for r in previous} for field in ('participant_id','lesion_id','sha256','pixel_sha256')}
    prior_hashes = hashes(previous)
    seen = set()
    study_hashes = []
    retained = []
    for r in rows:
        if r.get('exclusion_reason'):
            continue
        if any(r.get(key) in (None, '') for key in required) or r['linkage_review'] != 'verified_disjoint':
            raise ValueError('Document required provenance, reference and patient linkage')
        if task == 'pneumonia' and (not 0 <= r['age_years'] < 18 or r['frontal'] is not True):
            raise ValueError('Ineligible pediatric frontal image requires an exclusion reason')
        if task == 'brain' and r['geometry_verified'] is not True:
            raise ValueError('Unverified scan geometry')
        if task != 'brain':
            r['label'] = CLASSES[task].index(r['class'])
        if task == 'skin':
            r['group_id'] = r['lesion_id']
        r['image_path'] = str((manifest.parent / r['image_path']).resolve())
        if task == 'brain':
            r['mask_path'] = str((manifest.parent / r['mask_path']).resolve())
        r.update(inspect_image(r['image_path']))
        if (r['image_id'] in seen or any(r.get(field) and r[field] in values for field,values in historical.items())):
            raise ValueError(f'Historical linkage or exact duplicate: {r["image_id"]}')
        value = np.uint64(int(r['dhash'],16))
        near = np.flatnonzero(np.bitwise_count(prior_hashes ^ value) <= 4)
        candidates = {previous[i]['image_path'] for i in near}
        candidates.update(item for item,h in study_hashes if (int(h)^int(value)).bit_count() <= 4)
        if candidates - set(r.get('adjudicated_distinct_from', [])):
            raise ValueError(f'Unresolved similarity for {r["image_id"]}: {sorted(candidates)}')
        seen.add(r['image_id'])
        study_hashes.append((r['image_id'],value))
        for field in ('sha256','pixel_sha256'):
            historical[field].add(r[field])
        retained.append(r)
    if not retained:
        raise ValueError('Empty eligible cohort')
    if task == 'skin':
        lesions = {}
        for row in retained:
            identity = row['participant_id'], row['class']
            if lesions.setdefault(row['lesion_id'], identity) != identity:
                raise ValueError('Conflicting patient or reference diagnosis for lesion')
    if task == 'brain':
        scans = {}
        for row in retained:
            if type(row['slice_index']) is not int:
                raise ValueError('MRI slice index must be an integer')
            if scans.setdefault(row['scan_id'],row['participant_id']) != row['participant_id']:
                raise ValueError('Conflicting patient for scan')
    return retained


def exclusions(manifest):
    reasons = [json.loads(line).get('exclusion_reason') for line in manifest.read_text(encoding='utf8').splitlines()]
    return dict(submitted=len(reasons), excluded=sum(bool(r) for r in reasons),
                exclusion_reasons=dict(Counter(r for r in reasons if r)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=CLASSES)
    audit(parser.parse_args().task)
