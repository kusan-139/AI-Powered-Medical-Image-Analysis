"""Calibrate the validation-selected rate and compare its frozen policy with its start."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from lr_sweep_train import LAST,OUT,all_logits,development,start
from balanced_eval import apply_rule,as_ids,operating,paired_class,served_skin,skin_scores
from common import V1,csv_out,digest,manifest,read,run,write_json
from audit_melanoma_review import choose_threshold
from data.manifests import load_data
from evaluate_networks import draws,interval
from evaluation.validated_metrics import calibration_metrics,classifier_metrics,fit_temperature,probabilities
from features import records
from finetune_networks import DEVICE,subset
from improve_melanoma_review import sweep
from mri import volumes,evaluate
from mri_misses import GRID,scan_scores,summary
from operating_points import chest_threshold


def restore(task,selection):
    folder=OUT/task
    m,cfg,path=start(task)
    tuned,_,_=start(task)
    key=selection['selected']
    weights=folder/key/'weights.pt'
    if digest(path)!=selection['initial_sha256'] or digest(weights)!=selection['trials'][key]['weights']:
        raise ValueError('Starting or tuned checkpoint SHA-256 mismatch')
    tuned.load_state_dict(torch.load(weights,map_location=DEVICE,weights_only=True))
    return dict(start=m.eval(),tuned=tuned.eval()),cfg


def mri_threshold(grid,base):
    choices=[(s['missed'],s['missed_small'],s['p10_patient_dice']<base['p10_patient_dice'],
              -s['mean_patient_dice'],s['mean_fp_per_scan'],-t)
             for t,s in grid.items() if s['mean_fp_per_scan']<=1.05*base['mean_fp_per_scan']]
    return -min(choices)[-1]


def source_policy(task):
    if task=='oct':
        path=LAST/'oct/control/policy.json'
        return {'temperature':read(path)['temperature'],'source':digest(path)}
    if task=='skin':
        path=run(task)/'checkpoints/policy.json'
        p=read(path)
        return dict(temperature=p['temperature'],threshold=p['thresholds']['four'],source=digest(path))
    path=V1/'pneumonia_policy.json'
    p=read(path)
    return dict(temperature=p['calibration']['temperature'],threshold=p['thresholds'][0],source=digest(path))


def fit_policy(task,selection,cal):
    folder=OUT/task
    models,cfg=restore(task,selection)
    s=dict(task=task,selected=selection['selected'],start_weights=selection['initial_sha256'],
           tuned_weights=selection['trials'][selection['selected']]['weights'],manifest=digest(manifest(task)),
           selection=digest(folder/'selection.json'),evaluator=digest(Path(__file__)),calibration_units=len(cal['rows']))
    ids,groups=as_ids(task,cal['rows'])
    csv_out(folder/'calibration.csv',(dict(id=i,cluster=g,label=y) for i,g,y in zip(ids,groups,cal['labels'])))
    if task=='brain':
        grids={k:{t:summary(r) for t,r in scan_scores(m,cfg,cal,DEVICE,GRID).items()} for k,m in models.items()}
        base=grids['start'][.5]
        s.update(start={'threshold':.5},threshold_only={'threshold':mri_threshold(grids['start'],base)},
                 tuned={'threshold':mri_threshold(grids['tuned'],base)},grids=grids)
    else:
        z=all_logits(task,{'tuned':models['tuned']},cal,cfg)['tuned']
        y=np.asarray(cal['labels'])
        temp=fit_temperature(z[:,0],y)
        new=dict(temperature=temp)
        if task=='pneumonia':
            new['threshold']=chest_threshold(y,probabilities(z[:,0],temp)[:,1])
        elif task=='skin':
            calls=np.where(served_skin(cal,'calibration'),4,z[:,0].argmax(1))
            options=sweep(y,calls,skin_scores(z,temp),4)
            feasible=any(r['false_flags_per_100_nonmelanoma']<=10 for r in options)
            new.update(threshold=choose_threshold(options,10)['threshold'] if feasible else None,feasible=feasible)
        s.update(start=source_policy(task),tuned=new)
    write_json(folder/'policy.json',s)
    h=digest(folder/'policy.json')
    write_json(folder/'frozen.json',dict(policy_sha256=h,selection=s['selection'],weights=s['tuned_weights']))
    return h


def classify(task,models,cfg,part,policy,path,split):
    zz=all_logits(task,models,part,cfg)
    groups=as_ids(task,part['rows'])[1]
    ids=as_ids(task,part['rows'])[0]
    y=np.array(part['labels'])
    flags,classes,metrics,arrays={},{},{},dict(id=ids,cluster=groups,y=y)
    target={'skin':4,'oct':2,'pneumonia':1}[task]
    ordinary=zz['start'][:,0].argmax(1)==4 if task=='skin' else None
    for arm,z in zz.items():
        p,flag=apply_rule(task,z,policy[arm],ordinary)
        cls=p.argmax(1)
        assert np.array_equal(cls,probabilities(z[:,0]).argmax(1))
        flag=cls==target if flag is None else flag
        flags[arm],classes[arm]=flag,cls
        metrics[arm]=classifier_metrics(y,p,cfg['class_names'])
        metrics[arm].update(operating=operating(y,target,flag),raw=calibration_metrics(y,probabilities(z[:,0])))
        arrays.update({arm+'_logits':z,arm+'_p':p,arm+'_flags':flag})
    # Reuse the archived paired implementation, whose intervention key is "balanced".
    result=paired_class(y,dict(start=classes['start'],balanced=classes['tuned']),dict(start=flags['start'],balanced=flags['tuned']),groups,target)['start']
    if task=='oct':
        result['per_class']={}
        for i,label in enumerate(cfg['class_names']):
            use=y==i
            diff=(classes['tuned'][use]==i).astype(int)-(classes['start'][use]==i).astype(int)
            result['per_class'][label]=dict(recovered=int(sum(diff==1)),lost=int(sum(diff==-1)),
                  recall_change_95=interval([diff[idx].mean() for idx in draws(np.array(groups)[use])]))
    np.savez_compressed(path/(split+'.npz'),**arrays)
    csv_out(path/(split+'-paired.csv'),(dict(id=ident,cluster=groups[j],label=int(y[j]),
              start_class=int(classes['start'][j]),tuned_class=int(classes['tuned'][j]),
              start_call=int(flags['start'][j]),tuned_call=int(flags['tuned'][j])) for j,ident in enumerate(ids)))
    return dict(arms=metrics,paired=result,units=len(ids),groups=len(set(groups)))


def segment(models,cfg,part,p,path):
    records={}
    for arm,m in models.items():
        rules={arm:('ordinary',p[arm]['threshold'])}
        if arm=='start':
            rules['threshold_only']=('ordinary',p['threshold_only']['threshold'])
        records.update(evaluate(volumes(m,cfg,part['rows'],DEVICE),rules,path/arm))
    paired={}
    new=records['tuned']
    groups=[r['patient'] for r in new]
    assert len(set(groups))==len(groups)
    for arm in ('start','threshold_only'):
        old=records[arm]
        assert [(r['patient'],r['scan'],r['lesions']) for r in new]==[(r['patient'],r['scan'],r['lesions']) for r in old]
        a,b=[np.array([2*r['intersection']/r['denominator'] for r in rr]) for rr in (old,new)]
        fp=np.array([r['fp']-s['fp'] for r,s in zip(new,old)])
        samples=list(draws(groups))
        paired[arm]=dict(improved=int(sum(b>a)),worsened=int(sum(b<a)),mean_dice_95=interval([(b[idx]-a[idx]).mean() for idx in samples]),
                  p10_dice_95=interval([np.quantile(b[idx],.1)-np.quantile(a[idx],.1) for idx in samples]),
                  fp_95=interval([fp[idx].mean() for idx in samples]))
    write_json(path/'scans.json',records)
    return dict(arms={arm:summary(r) for arm,r in records.items()},paired=paired,units=len(groups))


def run_evaluation(task):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    folder=OUT/task
    s=read(folder/'selection.json')
    data=load_data(task)
    val,cal=development(task,data)
    if not (folder/'frozen.json').exists():
        fit_policy(task,s,cal)
    p=read(folder/'policy.json')
    assert read(folder/'frozen.json')['policy_sha256']==digest(folder/'policy.json')
    assert p['selection']==digest(folder/'selection.json') and p['evaluator']==digest(Path(__file__))
    assert p['manifest']==digest(manifest(task))
    models,cfg=restore(task,s)
    for name,part in [('validation',val),('historical',subset(records(task,data,'test'),task))]:
        result=segment(models,cfg,part,p,folder/name) if task=='brain' else classify(task,models,cfg,part,p,folder,name)
        write_json(folder/(name+'.json'),result)
    print(task,'evaluated',s['selected'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('tasks',nargs='+',choices=['brain','skin','pneumonia','oct'])
    for task in parser.parse_args().tasks:
        run_evaluation(task)
