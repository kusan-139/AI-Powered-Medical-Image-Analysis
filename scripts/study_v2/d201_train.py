"""Train isolated DenseNet-201 classifiers. Never update serving paths."""
import argparse
import csv
import os
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
import torch
from timm.models.densenet import _filter_torchvision_pretrained
from d201_data import OUT, INIT, archive, cohort, controls, digest, read, token, write_json
from dense_train import FastTrainer
from preprocessing.preprocess import transform


def check_inputs(task):
    root=OUT/task
    lock=read(root/'inputs.json')
    if (controls(task)!=lock['controls'] or lock['protocol']!=digest(OUT/'PROTOCOL.md')
            or digest(archive(task)/'environment.json')!=lock['recipe']):
        raise ValueError('Unexpected control or training inputs')
    for s in ('train','val'):
        path=root/(s+'-boxes.npy')
        meta=read(path.with_suffix('.json'))
        if (digest(path)!=meta['sha256'] or meta['membership']!=digest(root/(s+'.csv'))
                or meta['membership']!=lock['counts'][s]['membership']):
            raise ValueError('Unexpected pixel cache')


def cached(trainer,split):
    folder=OUT/trainer.task
    boxes=np.load(folder/(split+'-boxes.npy'),mmap_mode='r' if trainer.smoke else None)
    with (folder/(split+'.csv')).open() as f:
        order=[r['id'] for r in csv.DictReader(f)]
    ids=[token(r['image_path']) for r in trainer.data[split]['rows']]
    if trainer.smoke:
        idx={rid:i for i,rid in enumerate(order)}
        return boxes[[idx[rid] for rid in ids]]
    if ids!=order:
        raise ValueError('Unexpected image order')
    return boxes


def accelerator(trainer):
    if trainer.dtype!=torch.bfloat16 or not trainer.amp:
        raise ValueError('CUDA BF16 required')
    trainer.model.to(memory_format=torch.channels_last)
    trainer.graphs={}
    trainer.pool=ThreadPoolExecutor(4)
    for group in trainer.optimizer.param_groups:
        group.update(fused=True,capturable=True,foreach=False)
    trainer.rates=[torch.tensor(g['lr'],device='cuda') for g in trainer.optimizer.param_groups]
    trainer.boxes={s:cached(trainer,s) for s in ('train','val')}


class Chest(FastTrainer):
    def setup(self):
        accelerator(self)
        for s,boxes in self.boxes.items():
            state=random.getstate()
            for i in (0,len(boxes)//2,len(boxes)-1):
                before=random.getstate()
                ref,_=self.loaders[s].dataset[i]
                random.setstate(before)
                torch.testing.assert_close(ref,transform(boxes[i],self.task,(224,224),s=='train')['image'],
                                           rtol=0,atol=0)
            random.setstate(state)

    def normalize(self,x):
        return x.contiguous(memory_format=torch.channels_last)

    def batches(self,split):
        loader=self.loaders[split]
        for ids in iter(loader)._sampler_iter:
            x=[transform(self.boxes[split][i],self.task,(224,224),split=='train')['image'] for i in ids]
            yield torch.stack(x),torch.tensor([self.data[split]['labels'][i] for i in ids])


def sync_epoch(out):
    # Flush complete checkpoints before beginning another epoch.
    for name in ('latest.pt','best.pt','history.json'):
        p=out/name
        if p.is_file():
            with p.open('rb+') as f:
                os.fsync(f.fileno())


def run_one(task,trainer_type,name,smoke):
    root=OUT/task
    cfg=read(archive(task)/'environment.json')['config']
    cfg['tasks'][task].update(backbone=name,pretrained=False)
    cfg['training'].update(smoke=smoke,weights_only_best=True,max_minutes=None)
    out=root/('smoke' if smoke else 'train')
    if task=='brain':
        out=out/name
    if not smoke and (out/'latest.pt').is_file():
        cfg['training']['resume']=str(out/'latest.pt')
    trainer=trainer_type(task,config=cfg,output_dir=out,experiment_data=cohort(task))
    if task!='brain' and not cfg['training']['resume']:
        weights=_filter_torchvision_pretrained(torch.load(INIT,map_location='cpu',weights_only=True))
        del weights['classifier.weight'],weights['classifier.bias']
        trainer.model.backbone.load_state_dict(weights,strict=True)
    trainer.setup()
    print(task,name,'smoke' if smoke else 'full',trainer.training_contract(),flush=True)
    original=trainer.pass_loader
    def run_split(split,deadline=None):
        if split=='train' and trainer.epoch:
            sync_epoch(out)
        return original(split,deadline)
    trainer.pass_loader=run_split
    try:
        status=trainer.run()
        sync_epoch(out)
    finally:
        trainer.pool.shutdown()
        trainer.pass_loader=original
    if status!=('smoke only' if smoke else 'validation early stopping'):
        raise RuntimeError(status)


def fit(task,trainer_type,name):
    import gc,inspect
    root=OUT/task
    dest=root/'train'
    if task=='brain':
        dest=dest/name
    stamp=dict(inputs=digest(root/'inputs.json'),encoder=name,script=digest(__file__),
               trainer=digest(inspect.getfile(trainer_type)),fast=digest(inspect.getfile(FastTrainer)),
               manual_imagenet=task!='brain')
    lock=dest/'training-lock.json'
    if lock.exists() and read(lock)!=stamp:
        raise ValueError('Changed training provenance')
    if (dest/'status.json').exists() and read(dest/'status.json')['status']=='validation early stopping':
        if not lock.exists():
            raise ValueError('Missing provenance')
        return
    if not (dest/'latest.pt').exists():
        run_one(task,trainer_type,name,True)
        gc.collect()
        torch.cuda.empty_cache()
        write_json(lock,stamp)
    run_one(task,trainer_type,name,False)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('task',choices=['skin','pneumonia','oct'])
    task=parser.parse_args().task
    cv2.setNumThreads(1)
    check_inputs(task)
    fit(task,Chest if task=='pneumonia' else FastTrainer,'densenet201.tv_in1k')
