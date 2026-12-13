"""Paired slice transitions, border perturbations and OCT calibration uncertainty."""
import argparse

import cv2
import numpy as np
import torch

from balanced_eval import as_ids,verified,aligned_oct_history
from balanced_train import OUT
from common import ROOT,csv_out,read,run,write_json
from data.manifests import load_data
from evaluate_networks import draws,interval,table
from evaluation.validated_metrics import probabilities
from finetune_networks import DEVICE
from operating_points import edge_image
from preprocessing.preprocess import decode,transform


def masks():
    folder=OUT/'brain'
    new=folder/'balanced/historical'
    def compare(path,key):
        before=table(path/key)
        after=table(new/key)
        def ident(row):
            return (row['patient'],row['scan'],row.get('id') or row['component'],row.get('target') or row.get('size'))
        a={ident(r):r for r in before}
        b={ident(r):r for r in after}
        assert a.keys()==b.keys() and len(a)==len(before)==len(after)
        if key=='components.csv':
            return dict(recovered=sum(int(a[k]['overlap'])==0<int(b[k]['overlap']) for k in a),
                        regressed=sum(int(b[k]['overlap'])==0<int(a[k]['overlap']) for k in a))
        keys=[k for k in a if int(a[k]['target'])>0]
        old=np.array([int(a[k]['pred']) for k in keys])
        current=np.array([int(b[k]['pred']) for k in keys])
        delta=(current==0).astype(int)-(old==0).astype(int)
        return dict(previously_empty_now_nonempty=int(sum(delta==-1)),newly_empty=int(sum(delta==1)),positive_slices=len(keys),
                    empty_rate_change_95=interval([delta[i].mean() for i in draws([k[0] for k in keys])]))
    summary={k:{file:compare(path,file) for file in ('slices.csv','components.csv')} for k,path in
             [('served',run('brain')/'served-replay'),('control',folder/'control/historical')]}
    write_json(folder/'transitions.json',summary)


@torch.inference_mode()
def border():
    folder=OUT/'pneumonia'
    data=load_data('pneumonia')
    rows=data['test']['rows']
    ids,groups=as_ids('pneumonia',rows)
    y=np.array([r['label'] for r in rows])
    frozen=read(folder/'frozen.json')
    result={}
    case=[dict(id=k,cluster=g,label=int(t)) for k,g,t in zip(ids,groups,y)]
    for arm in ('control','balanced'):
        model,cfg,p=verified('pneumonia',arm,frozen)
        with np.load(folder/arm/'historical.npz') as saved:
            np.testing.assert_array_equal(saved['id'],ids)
            a=saved['probabilities'][:,1]
        chunks=[]
        for start in range(0,len(rows),8):
            images=[edge_image(decode(ROOT/r['image_path']),cfg['input_size']) for r in rows[start:start+8]]
            x=torch.stack([transform(im,'pneumonia',cfg['input_size'])['image'] for im in images])
            chunks.append(model(x.to(DEVICE)).cpu().numpy())
        b=probabilities(np.concatenate(chunks),p['temperature'])[:,1]
        result[arm]={}
        for name,t in [('ordinary',.5),('matched',p['threshold'])]:
            aa,bb=a>=t,b>=t
            result[arm][name]=dict(threshold=t,flips=int(sum(aa!=bb)),cleared_false=int(sum((y==0)&aa&~bb)),
                added_false=int(sum((y==0)&~aa&bb)),lost=int(sum((y==1)&aa&~bb)),recovered=int(sum((y==1)&~aa&bb)))
        for j,r in enumerate(case):
            r[arm+'_ordinary_score']=a[j]
            r[arm+'_edge_score']=b[j]
    csv_out(folder/'border-pairs.csv',case)
    write_json(folder/'border.json',result)


def calibration_changes():
    folder=OUT/'oct'
    with np.load(folder/'balanced/historical.npz') as bundle:
        ids,groups,y,prob=(bundle[k] for k in ('id','cluster','y','probabilities'))
    rows=load_data('oct')['test']['rows']
    np.testing.assert_array_equal(as_ids('oct',rows)[0],ids)
    np.testing.assert_array_equal([r['label'] for r in rows],y)
    old=aligned_oct_history(run('oct')/'historical-candidate/predictions.csv',rows)
    names=['CNV','DME','DRUSEN','NORMAL']
    base=np.array([[float(r['archived_p_'+c]) for c in names] for r in old])
    sample=list(draws(groups))

    def metrics(y,p):
        confidence=p.max(1)
        # Match the repository's ten half-open bins, with the final bin closed.
        bins=np.minimum(9,np.searchsorted(np.arange(11)/10,confidence,side='right')-1)
        differences=np.bincount(bins,weights=confidence-(p.argmax(1)==y),minlength=10)
        return np.array([abs(differences).sum()/len(y),-np.log(np.clip(p[np.arange(len(y)),y],1e-12,1)).mean(),
                         np.square(p-np.eye(4)[y]).sum(1).mean()])
    changes=np.array([metrics(y[i],prob[i])-metrics(y[i],base[i]) for i in sample])
    delta=metrics(y,prob)-metrics(y,base)
    report={k:dict(delta=float(delta[j]),paired_95=interval(changes[:,j])) for j,k in enumerate(['ece','nll','brier'])}
    write_json(folder/'calibration-changes.json',report)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('tasks',nargs='+',choices=['brain','pneumonia','oct'])
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    for name in parser.parse_args().tasks:
        {'brain':masks,'pneumonia':border,'oct':calibration_changes}[name]()
