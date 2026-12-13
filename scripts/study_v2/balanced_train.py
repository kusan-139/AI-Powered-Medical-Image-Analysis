"""Train the prespecified lower-rate and balanced full-network arms."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import random

import cv2
import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch.nn import functional as F

from common import ROOT,V1,archive,checkpoint,csv_out,digest,group,manifest,read,token,write_json
from data.manifests import load_data
from features import records
from finetune_networks import DEVICE,SEED,LIMIT,loader,logits,partitions,subset,validation
from models.checkpoint import load_model
from training.trainer import atomic_save,seed_all,segmentation_loss

OUT=ROOT/'outputs/balanced-finetuning/20261211'
ARMS=('control','balanced')
LR=1e-5


def allocation(counts, mass, total):
    counts=np.asarray(counts)
    allotted=np.zeros(len(counts),dtype=int)
    for _ in range(total):
        priority=np.where(allotted<counts,mass/(allotted+1),-1.)
        allotted[priority.argmax()]+=1
    assert np.all(allotted<=counts) and allotted.sum()==total
    return allotted


def stratified(rows, strata, count):
    idx,_=next(StratifiedShuffleSplit(1,train_size=count,random_state=SEED).split(np.zeros(len(rows)),strata))
    return [rows[i] for i in idx]


def training_rows(rows,task):
    y=np.array([r['label'] for r in rows])
    patients=[group(task,r) for r in rows]
    ordinary=stratified(rows,patients if task=='brain' else y,LIMIT)
    rng=np.random.default_rng(SEED)
    selected=[]
    if task=='brain':
        groups,inverse,counts=np.unique(patients,return_inverse=True,return_counts=True)
        for j,n in enumerate(allocation(counts,np.ones(len(groups)),LIMIT)):
            pool=np.flatnonzero(inverse==j)
            vals,cc=np.unique(y[pool],return_counts=True)
            for k,take in zip(vals,allocation(cc,np.ones(len(vals)),n)):
                selected.extend(rng.choice(pool[y[pool]==k],take,replace=False))
    else:
        counts=np.bincount(y)
        quota=np.bincount([r['label'] for r in ordinary]) if task=='oct' else allocation(counts,np.sqrt(counts),LIMIT)
        for k,n in enumerate(quota):
            pool=rng.permutation(np.flatnonzero(y==k))
            if task=='oct':
                # Each represented group contributes one image before any contributes a second.
                groups=defaultdict(list)
                for i in pool:
                    groups[patients[i]].append(i)
                keys=rng.permutation(list(groups))
                pool=[i for level in range(max(map(len,groups.values()))) for g in keys if level<len(groups[g]) for i in [groups[g][level]]]
            selected.extend(pool[:n])
    balanced=[rows[i] for i in rng.permutation(selected)]
    assert len({r['image_path'] for r in balanced})==LIMIT
    return dict(control=ordinary,balanced=balanced)


def compute_loss(task,z,y,weights,pos):
    if task=='brain':
        return segmentation_loss(z,y)
    if task=='pneumonia':
        return F.binary_cross_entropy_with_logits(z.flatten(),y.float(),pos_weight=pos)
    return F.cross_entropy(z,y,weight=weights)


def update(task,model,opt,batches,weights,pos,smoke=False):
    total=0.
    for x,y in batches:
        x,y=x.to(DEVICE),y.to(DEVICE)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            loss=compute_loss(task,model(x).float(),y,weights,pos)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite loss')
        loss.backward()
        opt.step()
        total+=loss.item()*len(x)
        if smoke:
            break
    return total


def load_initial(task):
    ck=checkpoint(task)
    expected=read(V1/'baseline_integrity.json')[task]['served_sha256'] if task!='oct' else 'cdd08aec01fd0da854e932b332088f5291ea31bdf0cc2f190821bb15c68266b3'
    assert digest(ck)==expected
    if task=='oct':
        assert digest(archive(task)/'evaluation.json')=='cc75124fa7e5b368f749dabbd9fcb27dc6fdc994cc9ec79ac6685a0022f99dc4'
        assert digest(manifest(task))=='2b9caec2460b5ff889eec87a62221edb64ddb7b8e1a2669e3463fb32dc0f9448'
    model,cfg=load_model(task,ck,DEVICE)
    return model.eval().requires_grad_(True),cfg


def probe(task,model):
    trunk=model.model.encoder if task=='brain' else model.backbone
    return next(p for p in trunk.parameters() if p.ndim==4)


def train(task):
    folder=OUT/task
    if (folder/'training.json').exists():
        state=read(folder/'training.json')
        assert state['source']==digest(Path(__file__)) and state['protocol']==digest(OUT/'PROTOCOL.md')
        assert all(digest(folder/a/'weights.pt')==state[a]['weights'] for a in ARMS)
        return
    seed_all(SEED)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    data=load_data(task)
    rows=records(task,data,'train')
    arms=training_rows(rows,task)
    val,_=partitions(data,task)
    if task=='oct':
        val=subset(stratified(val['rows'],val['labels'],1536),task)
    counts=np.bincount([r['label'] for r in rows])
    weights=torch.tensor(data.get('class_weights',[]),device=DEVICE,dtype=torch.float32)
    pos=torch.tensor(float(np.sqrt(counts[0]/counts[1])),device=DEVICE)
    folder.mkdir(parents=True,exist_ok=True)
    model,cfg=load_initial(task)
    small=subset(arms['balanced'][:8],task)
    opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.0001)
    start=probe(task,model).detach().clone()
    update(task,model,opt,loader(task,small,cfg,'train'),weights,pos,True)
    assert (probe(task,model)-start).norm().item()>0
    smoke=folder/'smoke.pt'
    atomic_save(model.state_dict(),smoke)
    fresh,_=load_initial(task)
    fresh.load_state_dict(torch.load(smoke,map_location=DEVICE,weights_only=True))
    with torch.inference_mode():
        test_x=next(iter(loader(task,small,cfg)))[0].to(DEVICE)
        torch.testing.assert_close(fresh(test_x),model(test_x),rtol=0,atol=0)
    del model,opt,fresh
    seed_all(SEED)
    states={}
    evidence=dict(seed=SEED,learning_rate=LR,base=digest(checkpoint(task)),manifest=digest(manifest(task)),
        protocol=digest(OUT/'PROTOCOL.md'),source=digest(Path(__file__)),smoke=digest(smoke),device=torch.cuda.get_device_name(),
        train_available=len(rows),validation=len(val['labels']),class_weights=weights.tolist(),positive_weight=pos.item())
    csv_out(folder/'validation.csv',({'id':token(r['image_path']),'group':token(group(task,r)),'label':r['label']} for r in val['rows']))
    for arm in ARMS:
        part=arms[arm]
        csv_out(folder/arm/'train.csv',({'id':token(r['image_path']),'group':token(group(task,r)),'label':r['label']} for r in part))
        model,cfg=load_initial(task)
        states[arm]=dict(model=model,opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.0001),
            batches=loader(task,subset(part,task),cfg,'train'),initial=probe(task,model).detach().clone(),
            rng=random.Random(SEED).getstate(),history=[],best=-float('inf'),epoch=0)
        evidence[arm]=dict(class_counts=dict(Counter(int(r['label']) for r in part)),groups=len({group(task,r) for r in part}))
    stopped=False
    for epoch in range(1,(4 if task=='oct' else 2)+1):
        for arm,s in states.items():
            model=s['model']
            random.setstate(s['rng'])
            loss=update(task,model,s['opt'],s['batches'],weights,pos)/LIMIT
            s['rng']=random.getstate()
            score=(float(f1_score(val['labels'],logits(task,model,val,cfg)[:,0].argmax(1),average='macro')) if task=='oct'
                   else validation(task,model,val,cfg))
            delta=(probe(task,model).detach()-s['initial']).norm().item()
            assert delta>0 and np.isfinite(score)
            s['history'].append(dict(epoch=epoch,loss=loss,validation=score,encoder_l2_change=delta))
            if score>s['best']+(.002 if task=='oct' else 0):
                s['best'],s['epoch']=score,epoch
                atomic_save(model.state_dict(),folder/arm/'weights.pt')
            print(task,arm,epoch,round(score,6),flush=True)
        if task=='oct' and all(epoch>s['epoch'] for s in states.values()):
            stopped=True
            break
    for arm,s in states.items():
        h=digest(folder/arm/'weights.pt')
        evidence[arm].update(history=s['history'],selected=s['epoch'],weights=h)
        write_json(folder/arm/'training.json',dict(weights=h,base=evidence['base'],selected=s['epoch'],history=s['history']))
    evidence['validation_early_stopping']=stopped
    write_json(folder/'training.json',evidence)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('tasks',nargs='+',choices=['brain','skin','pneumonia','oct'])
    for task in parser.parse_args().tasks:
        train(task)
