"""Post-freeze secondary comparisons with prior controls and the border stress test."""
import argparse

import cv2
import numpy as np
import torch

from lr_sweep_eval import LAST,OUT,as_ids,restore
from common import ROOT,csv_out,digest,read,write_json
from data.manifests import load_data
from evaluate_networks import aligned,draws,interval
from evaluation.validated_metrics import probabilities
from finetune_networks import DEVICE
from mri_misses import scan_scores,summary
from operating_points import edge_image
from preprocessing.preprocess import decode,transform


def compare(task):
    folder=OUT/task
    with np.load(folder/'historical.npz') as d:
        ids,groups,y,flag=(d[k] for k in ('id','cluster','y','tuned_flags'))
    old=aligned(LAST/task/'paired.csv',ids,y)
    use=y==(4 if task=='skin' else 1)
    sample=list(draws(groups))
    output={}
    names=('served','score','eight','four','logistic','control') if task=='skin' else ('served','logistic','control')
    for k in names:
        prior=np.array([int(r[k]) for r in old])
        delta=flag.astype(int)-prior
        gain=int(delta[use].sum())
        output[k]=dict(reference_tp=int(prior[use].sum()),reference_fp=int(prior[~use].sum()),
            recovered=int(sum(use&(delta==1))),lost=int(sum(use&(delta==-1))),new_false=int(sum(~use&(delta==1))),
            cleared_false=int(sum(~use&(delta==-1))),incremental_reviews_per_additional_detection=float(delta.sum()/gain) if gain>0 else None,
            sensitivity_difference_95=interval([delta[i][use[i]].mean() for i in sample]),
            specificity_difference_95=interval([-delta[i][~use[i]].mean() for i in sample]))
    write_json(folder/'prior-controls.json',output)


@torch.inference_mode()
def border():
    task='pneumonia'
    folder=OUT/task
    p=read(folder/'policy.json')
    assert digest(folder/'policy.json')==read(folder/'frozen.json')['policy_sha256']
    models,cfg=restore(task,read(folder/'selection.json'))
    rows=load_data(task)['test']['rows']
    with np.load(folder/'historical.npz') as d:
        y=d['y']
        ids=d['id']
        np.testing.assert_array_equal(ids,as_ids(task,rows)[0])
        a={k:d[k+'_p'][:,1] for k in models}
    chunks={k:[] for k in models}
    for j in range(0,len(rows),8):
        images=[edge_image(decode(ROOT/r['image_path']),cfg['input_size']) for r in rows[j:j+8]]
        x=torch.stack([transform(i,task,cfg['input_size'])['image'] for i in images]).to(DEVICE)
        for k,m in models.items():
            chunks[k].append(m(x).cpu().numpy())
    results={}
    case=[dict(id=i,label=int(t)) for i,t in zip(ids,y)]
    for k in models:
        b=probabilities(np.concatenate(chunks[k]),p[k]['temperature'])[:,1]
        results[k]={}
        for rule,t in [('ordinary',.5),('matched',p[k]['threshold'])]:
            original=a[k]>=t
            edge=b>=t
            results[k][rule]=dict(flips=int(sum(original!=edge)),recovered=int(sum((y==1)&~original&edge)),lost=int(sum((y==1)&original&~edge)),
                cleared_false=int(sum((y==0)&original&~edge)),new_false=int(sum((y==0)&~original&edge)))
        for j,r in enumerate(case):
            r[k+'_ordinary_score']=a[k][j]
            r[k+'_edge_score']=b[j]
    csv_out(folder/'border-pairs.csv',case)
    write_json(folder/'border.json',results)


def reliability():
    folder=OUT/'oct'
    with np.load(folder/'historical.npz') as d:
        y,groups,a,b=(d[k] for k in ('y','cluster','start_p','tuned_p'))
    def measures(x,p):
        conf=p.max(1)
        bins=np.minimum(9,np.searchsorted(np.linspace(0,1,11),conf,side='right')-1)
        error=np.bincount(bins,weights=conf-(p.argmax(1)==x),minlength=10)
        return np.array([abs(error).sum()/len(x),-np.log(np.clip(p[np.arange(len(x)),x],1e-12,1)).mean(),np.square(p-np.eye(4)[x]).sum(1).mean()])
    delta=measures(y,b)-measures(y,a)
    ci=np.stack([measures(y[i],b[i])-measures(y[i],a[i]) for i in draws(groups)])
    write_json(folder/'calibration-changes.json',{k:dict(difference=float(delta[j]),paired_95=interval(ci[:,j])) for j,k in enumerate(['ece','nll','brier'])})


def original_mask_threshold():
    folder=OUT/'brain'
    assert digest(folder/'policy.json')==read(folder/'frozen.json')['policy_sha256']
    models,cfg=restore('brain',read(folder/'selection.json'))
    cohort=load_data('brain')['test']
    results=scan_scores(models['tuned'],cfg,cohort,DEVICE,[.5])[.5]
    write_json(folder/'tuned-at-half.json',summary(results))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('task',choices=['brain','skin','pneumonia','oct'])
    task=parser.parse_args().task
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if task=='brain':
        original_mask_threshold()
    elif task=='oct':
        reliability()
    else:
        compare(task)
        if task=='pneumonia':
            border()
