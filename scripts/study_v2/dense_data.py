"""Isolated input audit and disposable 224px letterbox cache for skin and OCT."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from common import ROOT, archive, csv_out, digest, manifest, read, token, write_json
from data.manifests import load_data
from preprocessing.preprocess import decode, letterbox

OUT = ROOT/'outputs/densenet-121/20261213'
INIT = ROOT/'outputs/chest-densenet/20261213/densenet121-a639ec97.pth'
DECISIONS = ROOT/'outputs/training-size/dynamic/decisions.json'
SPLITS = ('train', 'val', 'calibration', 'test')
EXPECTED = {'skin': (4906,760,669,1117), 'oct': (77259,11119,11796,975)}

from models.saved_paths import study_path


def study_data(task):
    data = load_data(task)
    seen = {}
    for split, n in zip(SPLITS, EXPECTED[task]):
        part = data[split]
        for r in part['rows']:
            if data['class_names'][r['label']] != r['class']:
                raise ValueError('Manifest label mismatch')
            for k in ('group_id', 'sha256', 'pixel_sha256', 'lesion_id' if task=='skin' else 'participant_id'):
                if not r[k] or seen.setdefault((k,r[k]),split) != split:
                    raise ValueError(f'Split overlap or missing {k}')
        if task == 'skin':
            first = {}
            for i in sorted(range(len(part['rows'])), key=lambda i: part['rows'][i]['image_id']):
                first.setdefault(part['groups'][i],i)
            for key in ('images','labels','rows','groups'):
                part[key] = [part[key][i] for i in first.values()]
        if len(part['rows']) != n:
            raise ValueError(f'Unexpected {split} membership')
    counts = np.bincount(data['train']['labels'])
    weights = np.sqrt(counts.sum()/(len(counts)*counts))
    data['class_weights'] = (weights/weights.mean()).tolist()
    return data


def inputs(task, data):
    entry = read(DECISIONS)['tasks'][task]['effective']
    policy = ROOT/entry['policy']['artifact']
    if (digest(study_path(ROOT, entry['checkpoint'])) != entry['sha256'] or digest(policy) != entry['policy']['sha256']
            or read(policy)['stamp']['manifest'] != data['manifest_sha256']
            or digest(INIT) != 'a639ec97d7c33b07ae66f0b5fb7d0192f95a3b11b7576c66c0126c2a727c4395'):
        raise ValueError('Checkpoint, policy or data mismatch')
    return dict(baseline=entry, manifest=digest(manifest(task)), initialization=digest(INIT),
                recipe=digest(archive(task)/'environment.json'), data_script=digest(__file__),
                protocol=digest(OUT/'PROTOCOL.md'), class_weights=data['class_weights'])


def prepare(task):
    cv2.setNumThreads(1)
    data = study_data(task)
    folder = OUT/task
    folder.mkdir(parents=True,exist_ok=True)
    lock = inputs(task, data)
    path = folder/'inputs.json'
    if path.exists() and read(path) != lock:
        raise ValueError('Study inputs changed')
    write_json(path,lock)
    print(task,'verified manifests, pretrained weights and control',flush=True)
    for split in SPLITS:
        rows = data[split]['rows']
        csv_out(folder/(split+'.csv'),(dict(id=token(r['image_path']),group=token(r['group_id']),
                                          label=r['label'],sha256=r['sha256']) for r in rows))
        if split not in ('train','val'):
            continue
        dest = folder/(split+'-boxes.npy')
        meta = dest.with_suffix('.json')
        if meta.exists() and dest.exists() and digest(dest)==read(meta)['sha256']:
            continue
        shape = (len(rows),224,224) + ((3,) if task=='skin' else ())
        boxes = np.lib.format.open_memmap(dest,mode='w+',dtype=np.uint8,shape=shape)
        def prepare_one(row):
            p = ROOT / row['image_path']
            if digest(p) != row['sha256']:
                raise ValueError('Unexpected source hash')
            box = letterbox(decode(p),(224,224))[0]
            if task == 'oct':
                if row['mode'] != 'L':
                    raise ValueError('Unexpected development color input')
                return box[:,:,0].copy()
            return box
        with ThreadPoolExecutor(6) as pool:
            for i, box in enumerate(pool.map(prepare_one,rows,buffersize=64)):
                boxes[i] = box
                if (i+1)%10000==0:
                    print(task,split,i+1,flush=True)
        boxes.flush()
        del boxes
        write_json(meta,dict(sha256=digest(dest),membership=digest(folder/(split+'.csv')),shape=shape))
        print(task,split,'ready',shape,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('tasks',nargs='+',choices=EXPECTED)
    for task in parser.parse_args().tasks:
        prepare(task)
