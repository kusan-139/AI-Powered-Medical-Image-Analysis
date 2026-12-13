"""Extract verified features from the retained OCT backbone in source manifest order."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import torch

from common import ROOT, digest, manifest, read, token, write_json
from balanced_eval import as_ids
from data.manifests import load_data
from finetune_networks import DEVICE
from lr_sweep_train import start
from preprocessing.preprocess import decode,transform
from training_size_policy import ACTIVE

STUDY = ROOT/'outputs/oct-pair-specialist'
OFFSET = ROOT/'outputs/targeted-followup/study-01/oct'
NAMES = ['CNV','DME','DRUSEN','NORMAL']


def context():
    ref = read(OFFSET/'frozen.json')
    source = ROOT/ref['baseline']['checkpoint']
    if (ref['decisions']!=digest(ACTIVE) or ref['manifest']!=digest(manifest('oct'))
            or ref['baseline']['sha256']!=digest(source) or read(ACTIVE)['tasks']['oct']['status']!='withheld'
            or read(OFFSET/'historical.json')['frozen']!=digest(OFFSET/'frozen.json')):
        raise ValueError('Unexpected baseline, offset, data manifest or availability')
    return ref


def members(data,split):
    rows = data[split]['rows']
    return [r for r in rows if r['label'] in (0,2)] if split=='train' else rows


@torch.inference_mode()
def extract(folder,model,cfg,split,rows,ref):
    path = folder/(split+'-features.npz')
    ids,groups = as_ids('oct',rows)
    labels = np.array([r['label'] for r in rows])
    stamp = dict(weights=ref['baseline']['sha256'],manifest=ref['manifest'],script=digest(Path(__file__)),
                 units=len(rows),groups=len(set(groups)),classes=np.bincount(labels,minlength=4).tolist())
    if path.with_suffix('.json').exists():
        meta = read(path.with_suffix('.json'))
        if meta['stamp']!=stamp or meta['file']!=digest(path):
            raise ValueError(f'Changed feature cache for {split}')
        with np.load(path) as cached:
            for key,value in [('id',ids),('group',groups),('y',labels)]:
                np.testing.assert_array_equal(cached[key],value)
        return
    def prepare(row):
        return transform(decode(ROOT/row['image_path']),'oct',cfg['input_size'])['image']
    features,logits = [],[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for first in range(0,len(rows),64):
            block = list(pool.map(prepare,rows[first:first+64]))
            for i in range(0,len(block),8):
                x = torch.stack(block[i:i+8]).to(DEVICE)
                f = model.backbone(x)
                z = model.classifier(f)
                if first==0 and i==0:
                    torch.testing.assert_close(z,model(x),rtol=0,atol=0)
                features.append(f.cpu().numpy())
                logits.append(z.cpu().numpy())
            if (first+64)%4096==0:
                print(split,first+64,'/',len(rows),flush=True)
    f,z = np.concatenate(features),np.concatenate(logits)
    if not np.isfinite(f).all() or not np.isfinite(z).all():
        raise ValueError('Nonfinite backbone features or logits')
    np.savez(path,features=f,z=z,id=ids,group=groups,y=labels)
    write_json(path.with_suffix('.json'),dict(stamp=stamp,file=digest(path)))
    print(split,'completed',len(ids),len(set(groups)),flush=True)


def develop(folder):
    folder.mkdir(exist_ok=True,parents=True)
    ref = context()
    data = load_data('oct')
    if data['class_names']!=NAMES:
        raise ValueError('Unexpected class order')
    for field in ('group_id','sha256','pixel_sha256'):
        roles = {k:{r[field] for r in data[k]['rows']} for k in ('train','val','calibration','test')}
        for a,b in combinations(roles,2):
            if roles[a]&roles[b]:
                raise ValueError(f'Cross-role {field} match between {a} and {b}')
    model,cfg,path = start('oct')
    assert digest(path)==ref['baseline']['sha256'] and cfg['class_names']==NAMES
    write_json(folder/'environment.json',dict(torch=str(torch.__version__),device=torch.cuda.get_device_name(),
               offset=digest(OFFSET/'frozen.json'),manifest=ref['manifest'],protocol=digest(STUDY/'PROTOCOL.md'),
               cross_role_group_file_pixel_matches=0))
    for split in ('train','val','calibration'):
        extract(folder,model.eval(),cfg,split,members(data,split),ref)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    args=parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    develop(args.run)
