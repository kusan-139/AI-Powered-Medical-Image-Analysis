"""Three constant learning rates, independent task selection and shared conventional batches."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import f1_score,roc_auc_score

from balanced_train import OUT as LAST,compute_loss,load_initial,probe,stratified
from balanced_eval import load_arm,served_skin,skin_scores
from common import ROOT,checkpoint,csv_out,digest,group,manifest,read,run,token,write_json
from audit_melanoma_review import choose_threshold
from data.manifests import load_data
from evaluate_networks import table
from evaluation.validated_metrics import probabilities
from features import records
from finetune_networks import DEVICE,SEED,loader,partitions,subset
from improve_melanoma_review import sweep
from mri_misses import scan_scores,summary
from operating_points import chest_threshold
from training.trainer import atomic_save,seed_all

OUT=ROOT/'outputs/conventional-lr-sweep/20261211'
RATES={'1e-6':1e-6,'3e-6':3e-6,'5e-6':5e-6}


def start(task):
    if task=='oct':
        path=LAST/task/'control/weights.pt'
        assert digest(path)==read(LAST/task/'control/policy.json')['weights']
        model,cfg=load_arm(task,'control')
        model.requires_grad_(True)
    else:
        model,cfg=load_initial(task)
        path=checkpoint(task)
    return model,cfg,path


def development(task,data):
    val,cal=partitions(data,task)
    if task=='oct':
        val=subset(stratified(val['rows'],val['labels'],1536),task)
    return val,cal


@torch.inference_mode()
def all_logits(task,models,part,cfg):
    chunks={k:[] for k in models}
    for x,_ in loader(task,part,cfg):
        x=x.to(DEVICE)
        for k,model in models.items():
            z=[model(x.rot90(i,(-2,-1)).contiguous()) for i in range(4 if task=='skin' else 1)]
            chunks[k].append(torch.stack(z,1).float().cpu().numpy())
    return {k:np.concatenate(v) for k,v in chunks.items()}


def validate(task,models,val,cfg,cap):
    out={}
    if task=='brain':
        for name,model in models.items():
            s=summary(scan_scores(model,cfg,val,DEVICE,[.5])[.5])
            limit=cap if cap is not None else 1.05*s['mean_fp_per_scan']
            s['rank']=[int(s['mean_fp_per_scan']<=limit),-s['missed'],-s['missed_small'],s['mean_patient_dice'],s['p10_patient_dice']]
            out[name]=s
        return out
    zz=all_logits(task,models,val,cfg)
    y=np.asarray(val['labels'])
    if task=='skin':
        ordinary=served_skin(val,'val')
        temp=read(run('skin')/'checkpoints/policy.json')['temperature']
    for name,z in zz.items():
        pred=probabilities(z[:,0]).argmax(1)
        s=dict(macro_f1=float(f1_score(y,pred,average='macro')),accuracy=float(np.mean(pred==y)))
        if task=='pneumonia':
            score=probabilities(z[:,0])[:,1]
            threshold=chest_threshold(y,score)
            s.update(specificity=float((score[y==0]<threshold).mean()),auc=roc_auc_score(y,score))
            s['rank']=[s['specificity'],s['auc']]
        elif task=='oct':
            s.update(recalls=[float(np.mean(pred[y==c]==c)) for c in range(4)])
            s['rank']=[s['macro_f1']]
        else:
            options=sweep(y,np.where(ordinary,4,pred),skin_scores(z,temp),4)
            feasible=any(r['false_flags_per_100_nonmelanoma']<=10 for r in options)
            if feasible:
                rule=choose_threshold(options,10)
                s.update(tp=rule['melanomas_flagged'],fp=rule['false_flags'])
            else:
                flag=ordinary|(pred==4)
                s.update(tp=int(sum(flag&(y==4))),fp=int(sum(flag&(y!=4))))
            s['rank']=[int(feasible),s['tp'],-s['fp'],s['macro_f1']]
        out[name]=s
    return out


def train(task):
    folder=OUT/task
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'selection.json').is_file():
        s=read(folder/'selection.json')
        assert s['script']==digest(Path(__file__)) and s['protocol']==digest(OUT/'PROTOCOL.md')
        assert all(digest(folder/k/'weights.pt')==s['trials'][k]['weights'] for k in RATES)
        return s
    seed_all(SEED)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    data=load_data(task)
    rows=records(task,data,'train')
    idx={token(r['image_path']):r for r in rows}
    previous=table(LAST/task/'control/train.csv')
    chosen=[idx[r['id']] for r in previous]
    assert len({r['image_path'] for r in chosen})==len(chosen)==1024
    for r,p in zip(chosen,previous):
        assert r['label']==int(p['label']) and token(group(task,r))==p['group']
    csv_out(folder/'train.csv',previous)
    val,_=development(task,data)
    csv_out(folder/'validation.csv',(dict(id=token(r['image_path']),group=token(group(task,r)),label=r['label']) for r in val['rows']))
    weights=torch.tensor(data.get('class_weights',[]),device=DEVICE,dtype=torch.float32)
    counts=np.bincount([r['label'] for r in rows])
    pos=torch.tensor(float(np.sqrt(counts[0]/counts[1])),device=DEVICE)
    base,cfg,source=start(task)
    start_score=validate(task,{'start':base},val,cfg,None)['start']
    cap=1.05*start_score['mean_fp_per_scan'] if task=='brain' else None
    # A disposable update verifies the actual optimizer, gradients and reload path.
    x,y=next(iter(loader(task,subset(chosen[:8],task),cfg)))
    x,y=x.to(DEVICE),y.to(DEVICE)
    opt=torch.optim.AdamW(base.parameters(),lr=min(RATES.values()),weight_decay=.0001)
    before=probe(task,base).detach().clone()
    loss=compute_loss(task,base(x).float(),y,weights,pos)
    loss.backward()
    opt.step()
    assert (probe(task,base).detach()-before).norm().item()>0
    atomic_save(base.state_dict(),folder/'smoke.pt')
    fresh,_,_=start(task)
    fresh.load_state_dict(torch.load(folder/'smoke.pt',map_location=DEVICE,weights_only=True))
    with torch.inference_mode():
        torch.testing.assert_close(fresh(x),base(x),rtol=0,atol=0)
    del opt,base,fresh,loss
    seed_all(SEED)
    models={k:start(task)[0] for k in RATES}
    initial=probe(task,next(iter(models.values()))).detach().clone()
    optimizers={k:torch.optim.AdamW(m.parameters(),lr=RATES[k],weight_decay=.0001) for k,m in models.items()}
    best={}
    trials={k:dict(history=[]) for k in RATES}
    batches=loader(task,subset(chosen,task),cfg,'train')
    stopped=False
    for epoch in range(1,4 if task=='oct' else 3):
        losses={k:0. for k in RATES}
        for x,y in batches:
            x,y=x.to(DEVICE),y.to(DEVICE)
            for k,model in models.items():
                opt=optimizers[k]
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    loss=compute_loss(task,model(x).float(),y,weights,pos)
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite training loss')
                loss.backward()
                opt.step()
                losses[k]+=loss.item()*len(x)
        scores=validate(task,models,val,cfg,cap)
        for k,s in scores.items():
            delta=float((probe(task,models[k]).detach()-initial).norm())
            assert delta>0
            trials[k]['history'].append(dict(epoch=epoch,loss=losses[k]/len(chosen),encoder_change=delta,validation=s))
            improved=(k not in best or (s['macro_f1']>best[k][0]+.002 if task=='oct' else s['rank']>best[k]))
            if improved:
                best[k]=s['rank']
                trials[k].update(selected_epoch=epoch,validation=s)
                atomic_save(models[k].state_dict(),folder/k/'weights.pt')
        print(task,'epoch',epoch,{k:v['rank'] for k,v in scores.items()},flush=True)
        if task=='oct' and all(trials[k]['selected_epoch']<epoch for k in RATES):
            stopped=True
            break
    winner=max(RATES,key=lambda k:(best[k],-RATES[k]))
    for k in RATES:
        trials[k]['weights']=digest(folder/k/'weights.pt')
    selection=dict(task=task,selected=winner,initial=str(source.relative_to(ROOT)),initial_sha256=digest(source),initial_validation=start_score,
                   validation_units=len(val['rows']),train_units=len(chosen),validation_early_stopping=stopped,seed=SEED,
                   script=digest(Path(__file__)),protocol=digest(OUT/'PROTOCOL.md'),manifest=digest(manifest(task)),trials=trials)
    write_json(folder/'selection.json',selection)
    return selection


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('tasks',nargs='+',choices=['brain','skin','pneumonia','oct'])
    for task in parser.parse_args().tasks:
        train(task)
