"""Freeze each arm on calibration, reload by digest, then score the historical cohort."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, roc_auc_score

from finetune_networks import DEVICE, OUT, logits, partitions, subset
from common import ROOT,V1,checkpoint,csv_out,digest,group,manifest,read,run,token,write_json
from audit_melanoma_review import choose_threshold
from data.manifests import load_data
from evaluation.validated_metrics import fit_temperature, probabilities
from features import records
from heads import cached
from improve_melanoma_review import sweep
from models.checkpoint import load_model
from mri import evaluate, volumes
from mri_misses import GRID,scan_scores,summary
from operating_points import chest_threshold

PRIOR = ROOT/'outputs/local-feature-training/20261211'


def table(path):
    with path.open(encoding='utf8',newline='') as handle:
        return list(csv.DictReader(handle))


def aligned(path, ids, labels):
    source = table(path)
    index = {r['id']:r for r in source}
    assert len(index)==len(source)==len(ids) and set(ids)==set(index)
    rows = [index[k] for k in ids]
    np.testing.assert_array_equal(labels,[int(r['label']) for r in rows])
    return rows


def weights(task, arm):
    model,cfg = load_model(task,checkpoint(task),DEVICE)
    if arm != 'served':
        folder = OUT/task/arm
        training = read(folder/'training.json')
        assert training['weights']==digest(folder/'weights.pt') and training['base']==digest(checkpoint(task))
        model.load_state_dict(torch.load(folder/'weights.pt',weights_only=True,map_location=DEVICE))
    return model,cfg


def skin_scores(z, temperature):
    return np.mean([probabilities(z[:,i],temperature)[:,4] for i in range(4)],axis=0)


def lock(task, arm, cal):
    out=OUT/task/arm
    out.mkdir(parents=True,exist_ok=True)
    model,cfg=weights(task,arm)
    y=np.array(cal['labels'])
    policy=dict(task=task,arm=arm,base=digest(checkpoint(task)),manifest=digest(manifest(task)),units=len(y),
                weights=digest(checkpoint(task) if arm=='served' else out/'weights.pt'),protocol=digest(OUT/'PROTOCOL.md'),
                evaluation_script=digest(Path(__file__)))
    if task=='brain':
        reference,rcfg=weights(task,'served')
        cap=1.05*summary(scan_scores(reference,rcfg,cal,DEVICE,[.5])[.5])['mean_fp_per_scan']
        grid={t:summary(r) for t,r in scan_scores(model,cfg,cal,DEVICE,GRID).items()}
        feasible=[(s['mean_patient_dice'],-s['mean_fp_per_scan'],t) for t,s in grid.items() if s['mean_fp_per_scan']<=cap]
        policy.update(threshold=max(feasible)[-1],fp_cap=cap,grid=grid)
    else:
        z=logits(task,model,cal,cfg,4 if task=='skin' else 1)
        temperature=fit_temperature(z[:,0],y)
        policy.update(temperature=temperature)
        if task=='skin':
            archive=cached(task,'calibration')
            np.testing.assert_array_equal(archive['id'],[token(r['image_path']) for r in cal['rows']])
            calls=np.where(archive['z'].argmax(1)==4,4,z[:,0].argmax(1))
            selected=choose_threshold(sweep(y,calls,skin_scores(z,temperature),4),10)
            policy.update(threshold=selected['threshold'],calibration_metrics=selected)
        else:
            p=probabilities(z[:,0],temperature)[:,1]
            threshold=chest_threshold(y,p)
            policy.update(threshold=threshold,calibration_metrics=dict(tp=int(sum((y==1)&(p>=threshold))),
                          tn=int(sum((y==0)&(p<threshold))),positives=int(sum(y==1)),negatives=int(sum(y==0))))
    csv_out(out/'calibration-membership.csv',[dict(id=token(r['image_path']),cluster=token(group(task,r))) for r in cal['rows']])
    write_json(out/'policy.json',policy)
    return digest(out/'policy.json')


def draws(groups):
    unique,inv=np.unique(groups,return_inverse=True)
    pos=[np.flatnonzero(inv==j) for j in range(len(unique))]
    rng=np.random.default_rng(2026)
    for _ in range(300):
        yield np.concatenate([pos[j] for j in rng.integers(len(pos),size=len(pos))])


def interval(values):
    return list(map(float,np.quantile(values,[.025,.975])))


def classification(task, data, frozen):
    target=4 if task=='skin' else 1
    rows=records(task,data,'test')
    part=subset(rows,task)
    ids=[token(r['image_path']) for r in rows]
    groups=[token(group(task,r)) for r in rows]
    y=np.array(part['labels'])
    truth=y==target
    prior=aligned(PRIOR/task/'paired.csv',ids,y)
    path=run(task)/('test-queues.csv' if task=='skin' else 'test-replay.csv')
    history=aligned(path,ids,y)
    flags={'served':np.array([int(r['baseline']) for r in prior],bool),
           'logistic':np.array([int(r['trained']) for r in prior],bool)}
    classes={k:np.array([int(r[key]) for r in prior]) for k,key in [('served','base_class'),('logistic','trained_class')]}
    target_scores={'logistic':np.array([float(r['score']) for r in prior])}
    archive=cached(task,'test')
    np.testing.assert_array_equal(ids,archive['id'])
    temp=read(V1/'skin_linked_policy.json')['calibration']['temperature'] if task=='skin' else 1.
    target_scores['served']=probabilities(archive['z'],temp)[:,target]
    if task=='skin':
        for key in ('score','eight','four'):
            flags[key]=np.array([int(r[key]) for r in history],bool)
            classes[key]=classes['served']
    for arm,expected in frozen.items():
        folder=OUT/task/arm
        p=read(folder/'policy.json')
        assert digest(folder/'policy.json')==expected and digest(folder/'weights.pt')==p['weights']
        model,cfg=weights(task,arm)
        z=logits(task,model,part,cfg,4 if task=='skin' else 1)
        prob=probabilities(z[:,0],p['temperature'])
        score=skin_scores(z,p['temperature']) if task=='skin' else prob[:,1]
        classes[arm]=prob.argmax(1)
        target_scores[arm]=prob[:,target]
        flags[arm]=score>=p['threshold']
        if task=='skin':
            flags[arm] |= (classes[arm]==4)|flags['served']
        np.savez_compressed(folder/'historical.npz',id=ids,logits=z,review_score=score,y=y)
    measurements={}
    comparisons={}
    sampled=list(draws(groups))
    for name,flag in flags.items():
        tn,fp,fn,tp=confusion_matrix(truth,flag,labels=[False,True]).ravel().tolist()
        c=classes[name]
        m=dict(tp=tp,fn=fn,fp=fp,tn=tn,sensitivity=tp/(tp+fn),specificity=tn/(tn+fp),
               reviews_per_100=100*float(flag.mean()),false_per_100_negatives=100*fp/(fp+tn),
               accuracy=accuracy_score(y,c),macro_f1=f1_score(y,c,average='macro'),confusion=confusion_matrix(y,c).tolist())
        if name in target_scores:
            m.update(ordinary_auc=roc_auc_score(truth,target_scores[name]),ordinary_ap=average_precision_score(truth,target_scores[name]))
        measurements[name]=m
        if name=='network':
            continue
        delta=flags['network'].astype(int)-flag
        changes=dict(recovered=int(sum(truth&(delta==1))),regressed=int(sum(truth&(delta==-1))),
                     cleared_false=int(sum(~truth&(delta==-1))),new_false=int(sum(~truth&(delta==1))))
        n=changes['recovered']-changes['regressed']
        changes['incremental_reviews_per_additional_detection']=float(delta.sum()/n) if n>0 else None
        changes['sensitivity_ci']=interval([delta[i][truth[i]].mean() for i in sampled])
        changes['specificity_ci']=interval([-delta[i][~truth[i]].mean() for i in sampled])
        changes['macro_f1_ci']=interval([f1_score(y[i],classes['network'][i],average='macro')-f1_score(y[i],c[i],average='macro') for i in sampled])
        changes['accuracy_ci']=interval([np.mean((classes['network'][i]==y[i]).astype(float)-(c[i]==y[i])) for i in sampled])
        comparisons[name]=changes
    csv_out(OUT/task/'paired.csv',[dict(id=ident,cluster=groups[j],label=int(y[j]),**{k:int(v[j]) for k,v in flags.items()},
        **{k+'_class':int(v[j]) for k,v in classes.items()}) for j,ident in enumerate(ids)])
    write_json(OUT/task/'results.json',dict(arms=measurements,network_vs=comparisons,eligible=len(y),excluded_secondary=len(data['test']['rows'])-len(y),
              prior_digests={str(p.relative_to(ROOT)):digest(p) for p in (path,PRIOR/task/'paired.csv')}))


def brain(data,frozen):
    archive=read(PRIOR/'brain/scans.json')
    arms={'served':archive['baseline'],'logistic':archive['trained'],
          'historical_head':read(run('brain')/'head-replay/results.json')['scans']['head']}
    for key,expected in frozen.items():
        folder=OUT/'brain'/key
        policy=read(folder/'policy.json')
        assert digest(folder/'policy.json')==expected and policy['weights']==digest(checkpoint('brain') if key=='served' else folder/'weights.pt')
        model,cfg=weights('brain',key)
        name='threshold_only' if key=='served' else key
        arms[name]=evaluate(volumes(model,cfg,data['test']['rows'],DEVICE),{name:('ordinary',policy['threshold'])},folder/'historical')[name]
    def order(r):
        return r['patient'],r['scan']
    arms={k:sorted(rows,key=order) for k,rows in arms.items()}
    network=arms['network']
    groups=[r['patient'] for r in network]
    assert len(set(groups))==len(groups)
    comparisons={}
    for key,rows in arms.items():
        assert list(map(order,rows))==list(map(order,network))
        assert [r['positive_slices'] for r in rows]==[r['positive_slices'] for r in network]
        if key=='network':
            continue
        a,b=([2*r['intersection']/r['denominator'] for r in x] for x in (rows,network))
        a,b=np.array(a),np.array(b)
        fp=np.array([s['fp']-r['fp'] for s,r in zip(network,rows)])
        draws_list=list(draws(groups))
        comparisons[key]=dict(improved_patients=int(sum(b>a)),worse_patients=int(sum(b<a)),
             mean_dice_ci=interval([(b[i]-a[i]).mean() for i in draws_list]),
             p10_dice_ci=interval([np.quantile(b[i],.1)-np.quantile(a[i],.1) for i in draws_list]),
             mean_fp_ci=interval([fp[i].mean() for i in draws_list]))
    write_json(OUT/'brain/scans.json',arms)
    write_json(OUT/'brain/results.json',dict(arms={k:summary(v) for k,v in arms.items()},network_vs=comparisons))


def main(task):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    data=load_data(task)
    _,cal=partitions(data,task)
    arms=['network','head']+(['served'] if task=='brain' else [])
    frozen={arm:lock(task,arm,cal) for arm in arms}
    write_json(OUT/task/'frozen.json',frozen)
    if task=='brain':
        brain(data,frozen)
    else:
        classification(task,data,frozen)
    print(task,'historical replay complete',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('tasks',nargs='+',choices=['pneumonia','skin','brain'])
    for task in parser.parse_args().tasks:
        main(task)
