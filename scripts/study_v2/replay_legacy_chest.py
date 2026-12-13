"""Score the original chest test folders and compare their pixels with the current test manifest."""
import argparse
import json
from pathlib import Path

import numpy as np

from common import ROOT, read
from data.manifests import inspect_image, load_manifest
from training_size_offline import ACTIVE, classify_offline, load_effective, operating


def replay(legacy_root):
    paths, labels = [], []
    for label, name in enumerate(('NORMAL', 'PNEUMONIA')):
        folder = legacy_root / 'test' / name
        images = sorted(p for p in folder.iterdir() if p.is_file() and not p.name.startswith('.')
                        and p.suffix.lower() in {'.jpg', '.jpeg', '.png'})
        if not images:
            raise ValueError(f'No test images found in {folder}')
        paths.extend(images)
        labels.extend([label] * len(images))

    old_hashes = {inspect_image(p)['pixel_sha256'] for p in paths}
    rows, _ = load_manifest('pneumonia')
    current = [r for r in rows if r['split'] == 'test']
    entry = read(ACTIVE)['tasks']['pneumonia']
    models, cfg, policy = load_effective('pneumonia', entry)
    part = dict(images=[str(p.resolve()) for p in paths], labels=labels)
    _, alerts = classify_offline('pneumonia', models, cfg, part, policy)
    scores = operating(np.asarray(labels), 1, alerts)
    return dict(evidence='historical replay of original test folder', legacy_test_images=len(paths),
                normal=labels.count(0), pneumonia=labels.count(1), current_test_images=len(current),
                current_test_images_with_exact_legacy_test_pixels=sum(r['pixel_sha256'] in old_hashes for r in current),
                checkpoint=entry['effective']['checkpoint'], sha256=entry['effective']['sha256'], policy=policy,
                operating={k:scores[k] for k in ('tp', 'fn', 'tn', 'fp', 'sensitivity', 'specificity')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--legacy-root', type=Path, default=ROOT/'data/legacy/chest_xray',
                        help='Original dataset directory containing test/NORMAL and test/PNEUMONIA')
    print(json.dumps(replay(parser.parse_args().legacy_root), indent=2))
