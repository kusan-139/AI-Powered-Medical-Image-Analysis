"""Paired inference for an explicitly pinned, already selected sweep bundle."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from lr_sweep_eval import OUT,all_logits,apply_rule,restore
from balanced_eval import operating
from common import csv_out,digest,manifest,read,token,write_json
from data.manifests import load_data
from evaluation.validated_metrics import bootstrap_groups,calibration_metrics,classifier_metrics,probabilities
from finetune_networks import DEVICE,subset
from mri import evaluate,volumes
from mri_misses import paired,summary
from operating_points import index_lesions
from research_manifest import exclusions,external_rows


def verified(task,expected):
    folder=OUT/task
    if digest(folder/'frozen.json')!=expected:
        raise ValueError('Unexpected frozen bundle digest')
    frozen=read(folder/'frozen.json')
    if digest(folder/'selection.json')!=frozen['selection'] or digest(folder/'policy.json')!=frozen['policy_sha256']:
        raise ValueError('Changed selection or calibration policy')
    p=read(folder/'policy.json')
    s=read(folder/'selection.json')
    if p['manifest']!=digest(manifest(task)) or p['evaluator']!=digest(Path(__file__).with_name('lr_sweep_eval.py')):
        raise ValueError('Changed manifest or evaluator')
    models,cfg=restore(task,s)
    assert s['trials'][s['selected']]['weights']==p['tuned_weights']==frozen['weights']
    return models,cfg,p


def score(task,expected,dest,source):
    models,cfg,p=verified(task,expected)
    if source is None:
        val=load_data(task)['val']['rows']
        rows=([r for r in val if r['participant_id']==val[0]['participant_id']] if task=='brain' else
              [r for k in sorted({r['label'] for r in val}) for r in [next(r for r in val if r['label']==k)]])
    else:
        rows=external_rows(task,source)
    dest.mkdir(parents=True,exist_ok=False)
    metrics={}
    if task=='brain':
        tables={}
        for arm,model in models.items():
            rules={arm:('ordinary',p[arm]['threshold'])}
            if arm=='start':
                rules['threshold_only']=('ordinary',p['threshold_only']['threshold'])
            tables.update(evaluate(volumes(model,cfg,rows,DEVICE),rules,dest/arm))
        for k,t in tables.items():
            negative=[r for r in t if not r['positive_scans']]
            metrics[k]=dict(**summary(t),negative_scans=len(negative),false_alarm_scans=sum(r['fp']>0 for r in negative) if negative else None)
        metrics['paired']=paired(tables['start'],tables['tuned'])
    else:
        eligible=index_lesions(rows) if task=='skin' else rows
        part=subset(eligible,task)
        ids=[token(r['image_id']) for r in eligible]
        groups=np.array([token(r.get('participant_id') or r['group_id']) for r in eligible])
        y=np.asarray(part['labels'])
        target={'skin':4,'pneumonia':1,'oct':2}[task]
        truth=y==target
        if not truth.any() or truth.all() or (task=='oct' and len(set(y))!=4):
            raise ValueError('Insufficient class support for the paired comparison')
        z=all_logits(task,models,part,cfg)
        flags={}
        for arm,v in z.items():
            prob,f=apply_rule(task,v,p[arm],z['start'][:,0].argmax(1)==4 if task=='skin' else None)
            flags[arm]=prob.argmax(1)==target if f is None else f
            assert np.array_equal(prob.argmax(1),probabilities(v[:,0]).argmax(1))
            metrics[arm]=dict(**classifier_metrics(y,prob,cfg['class_names']),raw=calibration_metrics(y,probabilities(v[:,0])),
                              operating=operating(y,target,flags[arm]))
            np.savez_compressed(dest/(arm+'.npz'),id=ids,cluster=groups,y=y,probabilities=prob,logits=v,flags=flags[arm])
        delta=flags['tuned'].astype(int)-flags['start']
        metrics['paired']=dict(recovered=int(sum(truth&(delta==1))),lost=int(sum(truth&(delta==-1))),
            cleared_false=int(sum(~truth&(delta==-1))),new_false=int(sum(~truth&(delta==1))),
            sensitivity_ci=bootstrap_groups(delta[truth],groups[truth],np.mean),specificity_ci=bootstrap_groups(-delta[~truth],groups[~truth],np.mean))
        csv_out(dest/'paired.csv',(dict(id=k,cluster=groups[i],label=int(y[i]),start=int(flags['start'][i]),tuned=int(flags['tuned'][i])) for i,k in enumerate(ids)))
    write_json(dest/'result.json',dict(task=task,role='independent intake' if source else 'development rehearsal',bundle=expected,
        input_sha256=digest(source) if source else None,exclusions=exclusions(source) if source else None,rows=len(rows),
        loaded_start=p['start_weights'],loaded_tuned=p['tuned_weights'],metrics=metrics))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('task',choices=['brain','skin','pneumonia','oct'])
    ap.add_argument('--bundle-sha256',required=True)
    ap.add_argument('--out',type=Path,required=True)
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--manifest',type=Path)
    mode.add_argument('--rehearse',action='store_true')
    args=ap.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    score(args.task,args.bundle_sha256,args.out,args.manifest)
