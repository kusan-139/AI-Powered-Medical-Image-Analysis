"""Reproducible cohort checks and temporary pixel caches for the D201 study."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import hashlib
import numpy as np
from PIL import Image
import cv2
from common import ROOT, archive, csv_out, digest, manifest, read, token, write_json
from dense_data import DECISIONS, SPLITS, study_data, OUT as D121
from data.manifests import load_data
from preprocessing.preprocess import decode, letterbox

OUT=ROOT/'outputs/densenet-201/study-01'
INIT=OUT/'densenet201-c1103571.pth'
CHEST=ROOT/'outputs/chest-densenet/20261213'
TASKS=('pneumonia','skin','brain','oct')
ENCODERS=('densenet201','densenet121','efficientnet-b0')

from models.saved_paths import study_path


def cohort(task):
    data=study_data(task) if task in ('skin','oct') else load_data(task)
    if task in ('brain','pneumonia'):
        seen={}
        for split in SPLITS:
            for r in data[split]['rows']:
                for key in ('participant_id','group_id','sha256','pixel_sha256'):
                    if not r[key] or seen.setdefault((key,r[key]),split)!=split:
                        raise ValueError(f'Split mismatch {task} {key}')
                if data['class_names'][r['label']]!=r['class']:
                    raise ValueError('Label mismatch')
    return data


def controls(task):
    entry=read(DECISIONS)['tasks'][task]['effective']
    policy=ROOT/entry['policy']['artifact']
    if (digest(study_path(ROOT, entry['checkpoint']))!=entry['sha256'] or digest(policy)!=entry['policy']['sha256']
            or read(policy)['stamp']['manifest']!=digest(manifest(task))):
        raise ValueError('Wrong control')
    refs={'current':entry}
    if task=='pneumonia':
        refs['d121']=read(CHEST/'frozen.json')['policies']['D121']
    elif task!='brain':
        old=read(D121/task/'frozen.json')
        refs['d121']=dict(sha256=old['candidate'],checkpoint=(D121/task/'candidate.pt').relative_to(ROOT).as_posix(),
                          policies=old['policies'])
    if task!='brain':
        if digest(ROOT/refs['d121']['checkpoint'])!=refs['d121']['sha256']:
            raise ValueError('D121 digest mismatch')
        if digest(INIT)!='c1103571aad4f45d0b5b15556d92944db94c33bee68cd58babba3d76225a6401':
            raise ValueError('Unexpected ImageNet weights')
    return refs


def verified_bytes(row, mask=False):
    path=ROOT/row['mask_path' if mask else 'image_path']
    value=path.read_bytes()
    if hashlib.sha256(value).hexdigest()!=row['mask_sha256' if mask else 'sha256']:
        raise ValueError('Unexpected source hash')
    return BytesIO(value)


def raster(task,r):
    image=decode(verified_bytes(r))
    if task=='brain':
        with Image.open(verified_bytes(r,True)) as im:
            mask=np.array(im)
        if mask.shape!=(256,256) or image.shape!=(256,256,3) or not set(np.unique(mask))<={0,1,255}:
            raise ValueError('MRI raster contract')
        return np.dstack((image,mask.astype('uint8')))
    box=letterbox(image,(224,224))[0]
    if task=='oct':
        if r['mode']!='L':
            raise ValueError('Unexpected training color')
        return box[:,:,0].copy()
    return box


def prepare(task):
    cv2.setNumThreads(1)
    data=cohort(task)
    folder=OUT/task
    folder.mkdir(parents=True,exist_ok=True)
    lock=dict(controls=controls(task),manifest=data['manifest_sha256'],protocol=digest(OUT/'PROTOCOL.md'),
              script=digest(__file__),recipe=digest(archive(task)/'environment.json'),
              initialization=None if task=='brain' else digest(INIT),counts={})
    for split in SPLITS:
        rows=data[split]['rows']
        if not rows:
            continue
        member=folder/(split+'.csv')
        csv_out(member,(dict(id=token(r['image_path']),group=token(r['group_id']),label=r['label'],
                             sha256=r['sha256']) for r in rows))
        if task in ('skin','oct') and digest(member)!=digest(D121/task/member.name):
            raise ValueError('D121 membership changed')
        lock['counts'][split]=dict(n=len(rows),groups=len(set(data[split]['groups'])),membership=digest(member))
    path=folder/'inputs.json'
    if path.exists() and read(path)!=lock:
        raise ValueError('Changed experiment inputs')
    write_json(path,lock)
    print(task,lock['counts'],flush=True)
    for split in ('train','val'):
        rows=data[split]['rows']
        dest=folder/(split+'-boxes.npy')
        meta=dest.with_suffix('.json')
        if meta.exists() and dest.exists() and digest(dest)==read(meta)['sha256']:
            continue
        shape=(len(rows),)+((256,256,4) if task=='brain' else (224,224) if task=='oct' else (224,224,3))
        boxes=np.lib.format.open_memmap(dest,mode='w+',dtype=np.uint8,shape=shape)
        with ThreadPoolExecutor(6) as pool:
            for i,box in enumerate(pool.map(lambda r:raster(task,r),rows,buffersize=64)):
                boxes[i]=box
                if (i+1)%10000==0:
                    print(task,split,i+1,flush=True)
        boxes.flush()
        del boxes
        sha=digest(dest)
        if task in ('skin','oct') and sha!=read(D121/task/meta.name)['sha256']:
            raise ValueError('Cache differs from D121')
        write_json(meta,dict(sha256=sha,membership=lock['counts'][split]['membership'],shape=shape))
        print(task,split,'verified',shape,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('tasks',nargs='+',choices=TASKS)
    for task in parser.parse_args().tasks:
        prepare(task)
