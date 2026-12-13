"""Freeze the lower-rate study on development data and run a paired historical replay."""
import argparse
from pathlib import Path
import shutil

import cv2
import numpy as np
import torch
from sklearn.metrics import confusion_matrix,f1_score

from balanced_train import ARMS,OUT,load_initial,stratified
from common import checkpoint,csv_out,digest,group,manifest,read,run,token,write_json
from audit_melanoma_review import choose_threshold
from data.manifests import load_data
from evaluate_networks import aligned,draws,interval,skin_scores
from evaluation.validated_metrics import calibration_metrics,classifier_metrics,fit_temperature,probabilities
from features import records
from finetune_networks import DEVICE,OUT as PREVIOUS,logits,partitions,subset
from heads import cached
from improve_melanoma_review import sweep
from mri import evaluate,volumes
from mri_misses import GRID,scan_scores,summary
from operating_points import chest_threshold


def load_arm(task,arm):
    model,cfg=load_initial(task)
    if arm!='served':
        folder=OUT/task
        training=read(folder/'training.json')
        assert training['base']==digest(checkpoint(task)) and training[arm]['weights']==digest(folder/arm/'weights.pt')
        model.load_state_dict(torch.load(folder/arm/'weights.pt',map_location=DEVICE,weights_only=True))
    return model.eval(),cfg


def as_ids(task,rows):
    return [token(r['image_path']) for r in rows],[token(group(task,r)) for r in rows]


def aligned_oct_history(path,rows):
    # The v2 confirmation writer hashes image_id. This study hashes image_path.
    labels=[r['label'] for r in rows]
    old=aligned(path,[token(r['image_id']) for r in rows],labels)
    np.testing.assert_array_equal([r['cluster'] for r in old],as_ids('oct',rows)[1])
    return old


def operating(y,target,flag):
    tn,fp,fn,tp=confusion_matrix(y==target,flag,labels=[False,True]).ravel().tolist()
    return dict(tp=tp,fn=fn,fp=fp,tn=tn,sensitivity=tp/(tp+fn),specificity=tn/(tn+fp),
                reviews=tp+fp,false_per_100_negative=100*fp/(tn+fp),reviews_per_100=100*(tp+fp)/len(y))


def apply_rule(task,z,policy,served_calls=None):
    p=probabilities(z[:,0],policy['temperature'])
    if task=='oct':
        return p,None
    if task=='pneumonia':
        return p,p[:,1]>=policy['threshold']
    flag=(p.argmax(1)==4)|served_calls
    if policy['threshold'] is not None:
        flag |= skin_scores(z,policy['temperature'])>=policy['threshold']
    return p,flag


def served_skin(part,split):
    d=cached('skin',split)
    np.testing.assert_array_equal(d['id'],as_ids('skin',part['rows'])[0])
    return d['z'].argmax(1)==4


def calibrate(task,arm,cal,val,baseline=None):
    folder=OUT/task/arm
    folder.mkdir(parents=True,exist_ok=True)
    model,cfg=load_arm(task,arm)
    training=read(OUT/task/'training.json')
    policy=dict(arm=arm,weights=training[arm]['weights'] if arm in ARMS else training['base'],base=training['base'],
        manifest=training['manifest'],protocol=training['protocol'],evaluation=digest(Path(__file__)),calibration_units=len(cal['rows']))
    if task=='brain':
        measurements={t:summary(r) for t,r in scan_scores(model,cfg,cal,DEVICE,GRID).items()}
        cap=baseline['mean_fp_per_scan']*1.05
        feasible=[(s['missed'],s['missed_small'],s['p10_patient_dice']<baseline['p10_patient_dice'],
                  -s['mean_patient_dice'],s['mean_fp_per_scan'],-t) for t,s in measurements.items() if s['mean_fp_per_scan']<=cap]
        threshold=-min(feasible)[-1]
        policy.update(threshold=threshold,fp_cap=cap,grid=measurements)
        policy['validation']=summary(scan_scores(model,cfg,val,DEVICE,[threshold])[threshold])
    else:
        rotations=4 if task=='skin' else 1
        z=logits(task,model,cal,cfg,rotations)
        y=np.array(cal['labels'])
        t=fit_temperature(z[:,0],y)
        policy['temperature']=t
        if task=='pneumonia':
            policy['threshold']=chest_threshold(y,probabilities(z[:,0],t)[:,1])
        elif task=='skin':
            calls=np.where(served_skin(cal,'calibration'),4,z[:,0].argmax(1))
            options=sweep(y,calls,skin_scores(z,t),4)
            feasible=any(r['false_flags_per_100_nonmelanoma']<=10 for r in options)
            policy.update(feasible=feasible,threshold=choose_threshold(options,10)['threshold'] if feasible else None)
        for name,part,zz in [('calibration',cal,z),('val',val,logits(task,model,val,cfg,rotations))]:
            labels=np.asarray(part['labels'])
            p,flags=apply_rule(task,zz,policy,served_skin(part,name) if task=='skin' else None)
            assert np.array_equal(p.argmax(1),probabilities(zz[:,0]).argmax(1))
            metrics=classifier_metrics(labels,p,cfg['class_names'])
            if flags is not None:
                metrics.update(operating(labels,4 if task=='skin' else 1,flags))
            else:
                metrics['raw_calibration']=calibration_metrics(labels,probabilities(zz[:,0]))
            if task=='pneumonia':
                metrics['matched_specificity']=float((p[labels==0,1]<chest_threshold(labels,p[:,1])).mean())
            policy[name]=metrics
    write_json(folder/'policy.json',policy)
    return digest(folder/'policy.json')


def verified(task,arm,frozen):
    folder=OUT/task/arm
    policy=read(folder/'policy.json')
    weights=checkpoint(task) if arm=='served' else folder/'weights.pt'
    assert digest(folder/'policy.json')==frozen[arm] and digest(weights)==policy['weights']
    assert policy['evaluation']==digest(Path(__file__)) and policy['manifest']==digest(manifest(task))
    model,cfg=load_arm(task,arm)
    return model,cfg,policy


def paired_class(y,classes,flags,groups,target):
    cand=classes['balanced']
    cf=flags['balanced']
    truth=y==target
    sample=list(draws(groups))
    result={}
    for arm,c in classes.items():
        if arm=='balanced':
            continue
        delta=cf.astype(int)-flags[arm].astype(int)
        change=(cand==y).astype(int)-(c==y).astype(int)
        result[arm]=dict(recovered=int(sum(truth&(delta==1))),lost=int(sum(truth&(delta==-1))),
            new_false=int(sum(~truth&(delta==1))),cleared_false=int(sum(~truth&(delta==-1))),
            sensitivity_change_95=interval([delta[i][truth[i]].mean() for i in sample]),
            specificity_change_95=interval([-delta[i][~truth[i]].mean() for i in sample]),
            accuracy_change_95=interval([change[i].mean() for i in sample]),
            f1_change_95=interval([f1_score(y[i],cand[i],average='macro')-f1_score(y[i],c[i],average='macro') for i in sample]))
    return result


def classify(task,data,frozen):
    rows=records(task,data,'test')
    ids,groups=as_ids(task,rows)
    part=subset(rows,task)
    y=np.array(part['labels'])
    classes,flags,metrics={},{},{}
    target={'skin':4,'pneumonia':1,'oct':2}[task]
    if task=='oct':
        prev=run(task)/'historical-candidate'
        old=aligned_oct_history(prev/'predictions.csv',rows)
        for k in ('archived','candidate'):
            name='staged' if k=='archived' else 'prior_group_head'
            classes[name]=np.array([int(r[k]) for r in old])
            flags[name]=classes[name]==target
            metrics[name]=read(prev/'result.json')['results'][k]
    else:
        old=aligned(PREVIOUS/task/'paired.csv',ids,y)
        prev=read(PREVIOUS/task/'results.json')['arms']
        for key in prev:
            name='prior_'+key if key in ('network','head') else key
            classes[name]=np.array([int(r[key+'_class']) for r in old])
            flags[name]=np.array([int(r[key]) for r in old],bool)
            metrics[name]=prev[key]
    for arm in ARMS:
        model,cfg,p=verified(task,arm,frozen)
        z=logits(task,model,part,cfg,4 if task=='skin' else 1)
        prob,flag=apply_rule(task,z,p,flags.get('served'))
        classes[arm]=prob.argmax(1)
        flags[arm]=classes[arm]==target if flag is None else flag
        assert np.array_equal(classes[arm],probabilities(z[:,0]).argmax(1))
        metrics[arm]=classifier_metrics(y,prob,cfg['class_names'])
        metrics[arm]['raw_calibration']=calibration_metrics(y,probabilities(z[:,0]))
        metrics[arm]['macro_f1']=metrics[arm]['f1']
        metrics[arm].update(operating(y,target,flags[arm]))
        np.savez_compressed(OUT/task/arm/'historical.npz',id=ids,cluster=groups,y=y,logits=z,probabilities=prob,flag=flags[arm])
    csv_out(OUT/task/'paired.csv',(dict(id=i,cluster=groups[j],label=int(y[j]),**{k:int(v[j]) for k,v in flags.items()},
                      **{k+'_class':int(v[j]) for k,v in classes.items()}) for j,i in enumerate(ids)))
    comparisons=paired_class(y,classes,flags,groups,target)
    if task=='oct':
        for name,c in classes.items():
            if name=='balanced':
                continue
            comparisons[name]['per_class']={}
            for k,label in enumerate(data['class_names']):
                pos=y==k
                diff=(classes['balanced'][pos]==k).astype(int)-(c[pos]==k).astype(int)
                comparisons[name]['per_class'][label]=dict(recovered=int(sum(diff==1)),lost=int(sum(diff==-1)),
                    recall_difference_95=interval([diff[i].mean() for i in draws(np.asarray(groups)[pos])]))
    return dict(arms=metrics,paired=comparisons,units=len(rows),groups=len(set(groups)),secondary_excluded=len(data['test']['rows'])-len(rows))


def mri_results(data,frozen):
    old=read(PREVIOUS/'brain/scans.json')
    arms={('prior_'+k if k in ('network','head','threshold_only') else k):v for k,v in old.items()}
    for arm in frozen:
        model,cfg,p=verified('brain',arm,frozen)
        name='threshold_only' if arm=='served' else arm
        dest=OUT/'brain'/arm/'historical'
        arms[name]=evaluate(volumes(model,cfg,data['test']['rows'],DEVICE),{name:('ordinary',p['threshold'])},dest)[name]
    arms={k:sorted(v,key=lambda r:(r['patient'],r['scan'])) for k,v in arms.items()}
    cand=arms['balanced']
    gs=[r['patient'] for r in cand]
    assert len(set(gs))==len(cand)
    sample=list(draws(gs))
    paired={}
    for k,v in arms.items():
        if k=='balanced':
            continue
        assert [(r['patient'],r['scan'],r['lesions']) for r in v]==[(r['patient'],r['scan'],r['lesions']) for r in cand]
        a,b=[np.array([2*r['intersection']/r['denominator'] for r in rr]) for rr in (v,cand)]
        fp=np.array([s['fp']-r['fp'] for r,s in zip(v,cand)])
        paired[k]=dict(dice_improved=int(sum(b>a)),dice_worse=int(sum(b<a)),mean_dice_change_95=interval([(b[i]-a[i]).mean() for i in sample]),
                p10_change_95=interval([np.quantile(b[i],.1)-np.quantile(a[i],.1) for i in sample]),
                fp_per_scan_change_95=interval([fp[i].mean() for i in sample]))
    write_json(OUT/'brain/scans.json',arms)
    return dict(arms={k:summary(v) for k,v in arms.items()},paired=paired,units=len(cand))


def main(task):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    folder=OUT/task
    training=read(folder/'training.json')
    assert training['protocol']==digest(OUT/'PROTOCOL.md')
    source=Path(__file__)
    snapshot=OUT/'evaluator-sources'/(digest(source)+'.py')
    if not snapshot.exists():
        snapshot.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,snapshot)
    assert digest(snapshot)==digest(source)
    data=load_data(task)
    val,cal=partitions(data,task)
    if task=='oct':
        val=subset(stratified(val['rows'],val['labels'],1536),task)
    ids,groups=as_ids(task,cal['rows'])
    csv_out(folder/'calibration-membership.csv',(dict(id=i,cluster=g,label=y) for i,g,y in zip(ids,groups,cal['labels'])))
    frozen_path=folder/'frozen.json'
    if frozen_path.exists():
        frozen=read(frozen_path)
    else:
        baseline=None
        if task=='brain':
            model,cfg=load_arm(task,'served')
            baseline=summary(scan_scores(model,cfg,cal,DEVICE,[.5])[.5])
        frozen={k:calibrate(task,k,cal,val,baseline) for k in (*ARMS,'served') if k!='served' or task=='brain'}
        write_json(frozen_path,frozen)
    result=mri_results(data,frozen) if task=='brain' else classify(task,data,frozen)
    write_json(folder/'results.json',result)
    print(task,'historical replay complete',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('tasks',nargs='+',choices=['brain','skin','pneumonia','oct'])
    for name in parser.parse_args().tasks:
        main(name)
