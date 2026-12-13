"""Score a specified frozen study bundle on a separate research manifest."""
import argparse
from pathlib import Path
import tempfile

import cv2
import joblib
import numpy as np
import torch

from balanced_eval import apply_rule,load_arm,operating
from balanced_train import ARMS,OUT
from common import ROOT,V1,checkpoint,csv_out,digest,read,run,token,write_json
from classification import skin_arms
from data.manifests import load_data
from evaluate_networks import PRIOR
from evaluation.validated_metrics import calibration_metrics,classifier_metrics,probabilities,bootstrap_groups
from features import extract
from finetune_networks import DEVICE,logits,subset
from mri import evaluate,volumes
from mri_misses import paired as paired_scans,summary
from operating_points import index_lesions
from research_manifest import external_rows,exclusions


def verified_policies(task,expected):
    folder=OUT/task
    bundle=folder/'frozen.json'
    if digest(bundle)!=expected:
        raise ValueError('Frozen bundle SHA-256 mismatch')
    policies={}
    for arm,policy_digest in read(bundle).items():
        path=folder/arm/'policy.json'
        if digest(path)!=policy_digest:
            raise ValueError('Frozen policy SHA-256 mismatch')
        p=read(path)
        weights=checkpoint(task) if arm=='served' else folder/arm/'weights.pt'
        if digest(weights)!=p['weights'] or digest(checkpoint(task))!=p['base']:
            raise ValueError('Frozen checkpoint SHA-256 mismatch')
        policies[arm]=p
    return policies


def classes(task,rows,policies,dest):
    rows=index_lesions(rows) if task=='skin' else rows
    part=subset(rows,task)
    y=np.array(part['labels'])
    target={'oct':2,'pneumonia':1,'skin':4}[task]
    if not (np.any(y==target) and np.any(y!=target)):
        raise ValueError('The comparison requires both target and non-target cases')
    if task=='oct' and len(set(y))!=4:
        raise ValueError('Every OCT reference class must have support')
    ids=[token(r['image_id']) for r in rows]
    groups=np.array([token(r.get('participant_id') or r['group_id']) for r in rows])
    base,cfg=load_arm(task,'served')
    archive=read(run(task)/'frozen.json')['sha256']
    flags={}
    with tempfile.TemporaryDirectory(dir=dest) as work:
        raw=Path(work)/'source.npz'
        extract(task,rows,base,cfg,DEVICE,8,raw)
        with np.load(raw) as d:
            z=d['z']
            p0=probabilities(z,cfg['calibration']['temperature'])
            ordinary=p0.argmax(1)==target
            if task=='skin':
                ppath=run(task)/'checkpoints/policy.json'
                assert digest(ppath)==archive[ppath.relative_to(ROOT).as_posix()]
                prior=read(ppath)
                flags['ordinary']=ordinary
                flags.update({k:ordinary|(s>=prior['thresholds'][k]) for k,s in skin_arms(d,prior['temperature']).items()})
            elif task=='pneumonia':
                ppath=V1/'pneumonia_policy.json'
                assert digest(ppath)==archive[ppath.relative_to(ROOT).as_posix()]
                prior=read(ppath)
                flags['served']=probabilities(z,prior['calibration']['temperature'])[:,1]>=prior['thresholds'][0]
                head_path=PRIOR/task/'head.joblib'
                logit_policy=read(PRIOR/task/'policy.json')
                assert digest(head_path)==logit_policy['head'] and logit_policy['base']==digest(checkpoint(task))
                flags['logistic']=joblib.load(head_path).predict_proba(d['features'])[:,1]>=logit_policy['threshold']
            else:
                flags['staged']=ordinary
    metrics={'original_classifier':classifier_metrics(y,p0,cfg['class_names'])}
    metrics['original_classifier']['raw']=calibration_metrics(y,probabilities(z))
    for arm in ARMS:
        model,cfg=load_arm(task,arm)
        z=logits(task,model,part,cfg,4 if task=='skin' else 1)
        p,flag=apply_rule(task,z,policies[arm],ordinary if task=='skin' else None)
        assert np.array_equal(probabilities(z[:,0]).argmax(1),p.argmax(1))
        flags[arm]=p.argmax(1)==target if flag is None else flag
        metrics[arm]=classifier_metrics(y,p,cfg['class_names'])
        metrics[arm]['raw']=calibration_metrics(y,probabilities(z[:,0]))
        np.savez_compressed(dest/(arm+'.npz'),id=ids,participant=groups,y=y,logits=z,probabilities=p,flags=flags[arm])
    truth=y==target
    paired={}
    for k,f in flags.items():
        delta=flags['balanced'].astype(int)-f.astype(int)
        paired[k]=dict(recovered=int(sum(truth&(delta==1))),lost=int(sum(truth&(delta==-1))),
                       new_false=int(sum(~truth&(delta==1))),cleared_false=int(sum(~truth&(delta==-1))),
                       sensitivity_ci=bootstrap_groups(delta[truth],groups[truth],np.mean),
                       specificity_ci=bootstrap_groups(-delta[~truth],groups[~truth],np.mean))
    csv_out(dest/'paired.csv',(dict(id=s,participant=groups[i],label=int(y[i]),**{k:int(v[i]) for k,v in flags.items()}) for i,s in enumerate(ids)))
    fields={'skin':['clinic','device','skin_tone','skin_tone_method'],'pneumonia':['site','protocol'],'oct':['site','device']}[task]
    strata={}
    for field in fields:
        values=np.array([str(r.get(field) or 'missing') for r in rows])
        strata[field]={}
        for value in np.unique(values):
            members=values==value
            pos=int(sum(truth&members))
            neg=int(sum(~truth&members))
            strata[field][value]=dict(eligible=int(sum(members)),positives=pos,negatives=neg,arms={
                k:dict(tp=int(sum(f&truth&members)),fp=int(sum(f&~truth&members)),flag_rate=float(f[members].mean())) for k,f in flags.items()})
    return dict(eligible=len(rows),classes=metrics,operating={k:operating(y,target,v) for k,v in flags.items()},balanced_vs=paired,strata=strata)


def scans(rows,policies,dest):
    results={}
    tables={}
    for arm in ('served',*ARMS):
        model,cfg=load_arm('brain',arm)
        thresholds={arm:('ordinary',policies[arm]['threshold'])}
        if arm=='served':
            thresholds={'served':('ordinary',.5),'threshold_only':thresholds[arm]}
        measured=evaluate(volumes(model,cfg,rows,DEVICE),thresholds,dest/arm)
        for k,items in measured.items():
            tables[k]=items
            negatives=[r for r in items if not r['positive_scans']]
            results[k]=dict(**summary(items),negative_scans=len(negatives),
                            false_positive_scans=sum(r['fp']>0 for r in negatives) if negatives else None)
    return dict(arms=results,paired={k:paired_scans(v,tables['balanced']) for k,v in tables.items() if k!='balanced'})


def score(task,expected,dest,manifest=None):
    policies=verified_policies(task,expected)
    if manifest:
        rows=external_rows(task,manifest)
        ledger=exclusions(manifest)
    else:
        val=load_data(task)['val']['rows']
        rows=([r for r in val if r['participant_id']==val[0]['participant_id']] if task=='brain' else
              [next(r for r in val if r['label']==k) for k in sorted({r['label'] for r in val})])
        ledger=dict(development_rehearsal=True)
    dest.mkdir(parents=True,exist_ok=False)
    result=scans(rows,policies,dest) if task=='brain' else classes(task,rows,policies,dest)
    write_json(dest/'result.json',dict(task=task,exposure=ledger,submitted_eligible_rows=len(rows),bundle=expected,input_sha256=digest(manifest) if manifest else None,
        source=digest(checkpoint(task)),loaded={k:p['weights'] for k,p in policies.items()},results=result))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('task',choices=['brain','skin','pneumonia','oct'])
    parser.add_argument('--bundle-sha256',required=True)
    parser.add_argument('--out',type=Path,required=True)
    inp=parser.add_mutually_exclusive_group(required=True)
    inp.add_argument('--manifest',type=Path)
    inp.add_argument('--rehearse',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    score(args.task,args.bundle_sha256,args.out,args.manifest)
