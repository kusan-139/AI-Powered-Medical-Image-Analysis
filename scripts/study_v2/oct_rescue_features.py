"""Complete the training set with group-diverse DME and NORMAL examples."""
import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import torch
from oct_pair_features import STUDY as PREVIOUS, context, extract
from common import ROOT, digest, read, token, write_json
from data.manifests import load_data
from lr_sweep_train import start

SOURCE = PREVIOUS/'study-01'
STUDY = ROOT/'outputs/oct-drusen-rescue'


def extra_rows(rows):
    pools = defaultdict(list)
    for r in rows:
        if r['label'] in (1,3):
            pools[r['label'],r['group_id']].append(r)
    selected = {r['image_path'] for pool in pools.values()
                for r in sorted(pool,key=lambda r:token('2026/'+r['image_path']))[:4]}
    return [r for r in rows if r['image_path'] in selected]


def prepare(out):
    ref = context()
    folder = out/'negative-cache'
    folder.mkdir(parents=True,exist_ok=True)
    data = load_data('oct')
    rows = extra_rows(data['train']['rows'])
    model,cfg,path = start('oct')
    assert digest(path)==read(SOURCE/'frozen.json')['checkpoint']
    extract(folder,model,cfg,'extra',rows,ref)
    write_json(out/'inputs.json',dict(prior=digest(SOURCE/'frozen.json'),backbone=digest(path),
               negative_cache=digest(folder/'extra-features.json'),protocol=digest(STUDY/'PROTOCOL.md'),
               code=digest(Path(__file__))))


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('run',type=Path)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    prepare(ap.parse_args().run)
