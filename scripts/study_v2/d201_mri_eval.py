"""Fixed-cutoff MRI replay. Measure patient, lesion and slice errors separately."""
import csv
import cv2
import numpy as np
import torch
from d201_data import OUT, ROOT, ENCODERS, cohort, controls, digest, read, write_json, verified_bytes
from common import V1
from mri import evaluate, volumes, summary, paired
from evaluation.validated_metrics import bootstrap_groups, segmentation_metrics
from evaluation.oct_release import completed_status
from models.checkpoint import load_model

from models.saved_paths import study_path


def score(table,slices):
    counts=np.array([[int(r[k]) for k in ('overlap','pred','target')]+[256*256] for r in slices])
    result=segmentation_metrics(counts,[r['patient'] for r in slices])
    patients=result.pop('patients')
    result.update(summary(table))
    np.testing.assert_allclose(result['patient_dice'],result['mean_patient_dice'])
    result['patient_results']=patients
    result['negative_scans']=result['scans']-result['positive_scans']
    return result


def comparison(left,right):
    a,ma,sa,la=left
    b,mb,sb,lb=right
    result=paired(a,b)
    patients=sorted(ma['patient_results'])
    dice=np.array([[m['patient_results'][p]['dice'] for m in (ma,mb)] for p in patients])
    for key,fn in [('mean',np.mean),('p10',lambda x:np.quantile(x,.1))]:
        result[key+'_dice']=dict(value=fn(dice[:,1])-fn(dice[:,0]),
            **bootstrap_groups(dice,patients,lambda x:fn(x[:,1])-fn(x[:,0])))
    result['patients_improved']=int(sum(dice[:,1]>dice[:,0]))
    result['patients_worse']=int(sum(dice[:,1]<dice[:,0]))
    for label,xx,yy,fields,missed in [
        ('empty_positives',sa,sb,['patient','scan','index','id','target'],
         lambda r:int(r['target'])>0 and int(r['pred'])==0),
        ('lesions',la,lb,['patient','scan','component','size'],lambda r:int(r['overlap'])==0)]:
        if [[r[k] for k in fields] for r in xx]!=[[r[k] for k in fields] for r in yy]:
            raise ValueError('Different MRI reference sets')
        result[label]=dict(recovered=sum(missed(x) and not missed(y) for x,y in zip(xx,yy)),
                           newly_missed=sum(missed(y) and not missed(x) for x,y in zip(xx,yy)))
    return result


def main():
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    task='brain'
    folder=OUT/task
    refs=controls(task)
    data=cohort(task)
    base=read(folder/'inputs.json')
    if base['controls']!=refs or base['manifest']!=data['manifest_sha256']:
        raise ValueError('MRI inputs changed')
    models={'resnet34':dict(checkpoint=refs['current']['checkpoint'],sha256=refs['current']['sha256'])}
    for name in ENCODERS:
        run=folder/'train'/name
        status=completed_status(run)
        path=run/'best.pt'
        snapshot=torch.load(path,map_location='cpu',weights_only=True)
        if snapshot['epoch']!=status['best_epoch'] or snapshot['task_config']['backbone']!=name:
            raise ValueError('Wrong MRI checkpoint')
        models[name]=dict(checkpoint=path.relative_to(ROOT).as_posix(),sha256=digest(path),
                          status=digest(run/'status.json'),epoch=status['best_epoch'])
    lock=dict(models=models,threshold=.5,study=digest(folder/'inputs.json'),policy='inclusive sigmoid')
    frozen=folder/'frozen.json'
    if frozen.exists() and read(frozen)!=lock:
        raise ValueError('MRI freeze mismatch')
    write_json(frozen,lock)
    for row in data['test']['rows']:
        verified_bytes(row)
        verified_bytes(row,True)
    results={}
    for name,entry in models.items():
        path=study_path(ROOT, entry['checkpoint'])
        if digest(path)!=entry['sha256']:
            raise ValueError('MRI hash mismatch')
        model,cfg=load_model(task,path,'cuda',require_calibration=False)
        dest=folder/'replay'/name
        rows=evaluate(volumes(model,cfg,data['test']['rows'],'cuda'),{name:('ordinary',lock['threshold'])},dest)[name]
        with (dest/'slices.csv').open() as f:
            slices=list(csv.DictReader(f))
        with (dest/'components.csv').open() as f:
            lesions=list(csv.DictReader(f))
        metrics=score(rows,slices)
        if name=='resnet34':
            for key,value in read(V1/'mri/internal_replay.json')['baseline'].items():
                np.testing.assert_allclose(metrics[key],value,atol=1e-10,rtol=0)
        print(name,summary(rows),flush=True)
        results[name]=rows,metrics,slices,lesions
        del model
    pairs={k:comparison(v,results['densenet201']) for k,v in results.items() if k!='densenet201'}
    write_json(folder/'test.json',dict(frozen=digest(frozen),evaluator=digest(__file__),
        arms={k:v[1] for k,v in results.items()},paired=pairs,units=598,groups=17))


if __name__=='__main__':
    main()
