"""Run one isolated full-split DenseNet comparison with the B2 trainer."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import sys

import torch
from timm.models.densenet import _filter_torchvision_pretrained

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from data.manifests import ROOT, digest, load_manifest, write_json
from preprocessing.preprocess import decode, letterbox, transform
from training.trainer import Trainer

TASK = 'pneumonia'
OUT = ROOT / 'outputs/chest-densenet/20261213'
ARCHIVE = ROOT / 'models/runs/provider-v3/pneumonia'
BASE = ROOT / 'models/saved/pneumonia_efficientnet_b2.pt'
INIT = OUT / 'densenet121-a639ec97.pth'
INIT_URL = 'https://download.pytorch.org/models/' + INIT.name
POLICY = ROOT / 'outputs/research-v1/pneumonia_policy.json'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check_data():
    rows, audit = load_manifest(TASK)
    if (digest(BASE) != '45f4dd82b21c281e9994e97758f85bdcea1276b4bd4b3c611243cf728c788d92'
            or audit['sha256'] != '40911588d8fc34ff0c4264c7f84088b743fc6e4bea9af24f82a7be9e58567e34'
            or read(POLICY)['checkpoint_sha256'] != digest(BASE)):
        raise ValueError('Unexpected baseline or provider manifest')
    included = [r for r in rows if r['split'] != 'excluded']
    for key in ('group_id', 'participant_id', 'sha256', 'pixel_sha256'):
        membership = {}
        for row in included:
            if not row[key] or membership.setdefault(row[key], row['split']) != row['split']:
                raise ValueError(f'Split overlap or missing {key}')
    def verify(r):
        return digest(ROOT / r['image_path']) == r['sha256']
    with ThreadPoolExecutor(6) as pool:
        if not all(pool.map(verify, rows)):
            raise ValueError('Source image content mismatch')
    return audit


class CachedImages:
    """Keep the original sampler and augmentations. Re-letterboxing 224px is identity."""
    def __init__(self, dataset):
        self.dataset = dataset
        def resize(path):
            return letterbox(decode(path), dataset.img_size)[0]
        with ThreadPoolExecutor(6) as pool:
            self.boxes = list(pool.map(resize, dataset.image_paths))
        state = random.getstate()
        for idx in (0, len(self)-1):
            before = random.getstate()
            expected, label = dataset[idx]
            random.setstate(before)
            actual, other = self[idx]
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            if label != other:
                raise ValueError('Cache label mismatch')
        random.setstate(state)

    def __len__(self):
        return len(self.boxes)

    def __getitem__(self, i):
        ds = self.dataset
        return transform(self.boxes[i], TASK, ds.img_size, ds.is_training)['image'], ds.labels[i]


def train(smoke):
    cfg = read(ARCHIVE / 'environment.json')['config']
    cfg['tasks'][TASK].update(backbone='densenet121.tv_in1k', pretrained=False)
    cfg['training'].update(smoke=smoke, weights_only_best=True)
    out = OUT / ('smoke' if smoke else 'train')
    if (out / 'latest.pt').exists() and not smoke:
        cfg['training']['resume'] = str(out / 'latest.pt')
    trainer = Trainer(TASK, config=cfg, output_dir=out)
    # The trainer disables automatic network downloads. Load verified weights explicitly.
    if not cfg['training']['resume']:
        state = _filter_torchvision_pretrained(torch.load(INIT, weights_only=True, map_location='cpu'))
        del state['classifier.weight'], state['classifier.bias']
        trainer.model.backbone.load_state_dict(state, strict=True)
    print('Starting', out, trainer.training_contract(), flush=True)
    if not smoke:
        for split in ('train', 'val'):
            loader = trainer.loaders[split]
            trainer.loaders[split] = torch.utils.data.DataLoader(
                CachedImages(loader.dataset), batch_sampler=loader.batch_sampler,
                pin_memory=loader.pin_memory, generator=loader.generator)
            print('Cache verified', split, len(loader.dataset), flush=True)
    status = trainer.run()
    if status != ('smoke only' if smoke else 'validation early stopping'):
        raise RuntimeError(status)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    if not INIT.exists():
        torch.hub.download_url_to_file(INIT_URL, str(INIT), hash_prefix='a639ec97')
    if digest(INIT) != 'a639ec97d7c33b07ae66f0b5fb7d0192f95a3b11b7576c66c0126c2a727c4395':
        raise ValueError('ImageNet checkpoint mismatch')
    audit = check_data()
    run = dict(data=audit, baseline=digest(BASE), policy=digest(POLICY),
               protocol=digest(OUT/'PROTOCOL.md'), script=digest(__file__),
               initialization=dict(url=INIT_URL, sha256=digest(INIT), load='manual strict backbone'),
               recipe=digest(ARCHIVE/'environment.json'))
    lock = OUT / 'inputs.json'
    if lock.exists() and read(lock) != run:
        raise ValueError('Changed run inputs')
    write_json(lock, run)
    print('Data, policy and initialization verified', flush=True)
    if not (OUT/'train/latest.pt').exists():
        train(True)
    status = OUT / 'train/status.json'
    if not status.exists() or read(status)['status'] != 'validation early stopping':
        train(False)


if __name__ == '__main__':
    main()
