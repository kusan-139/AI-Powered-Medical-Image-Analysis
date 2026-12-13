"""Calibrate and freeze DenseNet on development data, then replay paired historical cases."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import torch

from dense_data import OUT, ROOT, EXPECTED, inputs, study_data, read, write_json, digest
from balanced_eval import apply_rule, operating, as_ids
from audit_melanoma_review import choose_threshold
from improve_melanoma_review import sweep
from evaluate_networks import skin_scores, draws
from lr_sweep_train import start
from evaluation.validated_metrics import (bootstrap_groups, calibration_metrics,
    classifier_metrics, fit_temperature, probabilities)
from evaluation.oct_release import completed_status, passes
from models.checkpoint import load_model
from preprocessing.preprocess import decode, transform
from training.trainer import atomic_save
from oct_pair_specialist import route, head_margins

SPECIAL = ROOT/'outputs/oct-pair-specialist/study-01'
ECE = 'ece_10_equal_width_top_label'


def fit_review(y, z, temperature, mandatory):
    pred = np.where(mandatory,4,z[:,0].argmax(1))
    choices = sweep(y,pred,skin_scores(z,temperature),4)
    feasible = any(c['false_flags_per_100_nonmelanoma']<=10 for c in choices)
    return dict(temperature=temperature, feasible=feasible,
                threshold=choose_threshold(choices,10)['threshold'] if feasible else None)


@torch.inference_mode()
def collect(task, models, part, specialist=False):
    rows=part['rows']
    val_cache=OUT/task/'val-boxes.npy'
    cached=None
    if rows[0]['split']=='val' and val_cache.exists():
        meta=read(val_cache.with_suffix('.json'))
        if digest(val_cache)!=meta['sha256'] or digest(OUT/task/'val.csv')!=meta['membership']:
            raise ValueError('Validation cache changed')
        cached=np.load(val_cache)
    def one(i):
        r=rows[i]
        if cached is not None:
            image=cached[i] if task=='skin' else np.repeat(cached[i,:,:,None],3,2)
            return transform(image,task,(224,224))['image']
        path = ROOT/r['image_path']
        if digest(path)!=r['sha256']:
            raise ValueError('Unexpected image content')
        return transform(decode(path),task,(224,224))['image']
    chunks={k:[] for k in models}
    features=[]
    with ThreadPoolExecutor(5) as pool:
        for first in range(0,len(rows),128):
            batch=list(pool.map(one,range(first,min(first+128,len(rows)))))
            for i in range(0,len(batch),8):
                x=torch.stack(batch[i:i+8]).cuda()
                for k,model in models.items():
                    if specialist and k=='start':
                        f=model.backbone(x)
                        features.append(f.cpu().numpy())
                        z=model.classifier(f)[:,None]
                    else:
                        z=torch.stack([model(x.rot90(j,(-2,-1)).contiguous())
                                       for j in range(4 if task=='skin' else 1)],1)
                    chunks[k].append(z.float().cpu().numpy())
            if first and first%2048==0:
                print(task,first,'of',len(rows),flush=True)
    logits={k:np.concatenate(v) for k,v in chunks.items()}
    if specialist:
        frozen=read(SPECIAL/'frozen.json')
        if digest(SPECIAL/'best.pt')!=frozen['weights']:
            raise ValueError('Changed specialist')
        adjusted=logits['start'][:,0].astype(float)
        adjusted[:,2]+=frozen['policies']['offset']['drusen_offset']
        margins=head_margins(SPECIAL,np.concatenate(features))
        logits['specialist']=route(adjusted,margins,frozen['policies']['specialist']['cutoff'])[:,None]
    if any(not np.isfinite(z).all() for z in logits.values()):
        raise ValueError('Nonfinite logits')
    return logits


def freeze(task,data,base,entry,status):
    folder=OUT/task
    path=folder/'frozen.json'
    best=folder/'train/best.pt'
    candidate=folder/'candidate.pt'
    stamp=dict(inputs=digest(folder/'inputs.json'),training=digest(folder/'training-lock.json'),
               best=digest(best),status=digest(folder/'train/status.json'),
               calibration=digest(folder/'calibration.csv'),protocol=digest(OUT/'PROTOCOL.md'))
    if task=='oct':
        stamp['specialist']=digest(SPECIAL/'frozen.json')
    if path.exists():
        lock=read(path)
        if lock['stamp']!=stamp or lock['candidate']!=digest(candidate):
            raise ValueError('Frozen model changed')
        return lock
    ck=torch.load(best,map_location='cpu',weights_only=True)
    if ck['epoch']!=status['best_epoch'] or ck['task_config']['backbone']!='densenet121.tv_in1k':
        raise ValueError('Unexpected selected model')
    model,_=load_model(task,best,'cuda',require_calibration=False)
    cal=data['calibration']
    y=np.asarray(cal['labels'])
    z=collect(task,dict(start=base,dense=model),cal)
    t=fit_temperature(z['dense'][:,0],y)
    pol={'start':entry['policy']['parameters'],'dense':dict(temperature=t)}
    if task=='skin':
        pol['dense']=fit_review(y,z['dense'],t,np.zeros(len(y),bool))
        pol['preserve_B1']=fit_review(y,z['dense'],t,z['start'][:,0].argmax(1)==4)
    else:
        pol['specialist']=dict(temperature=read(SPECIAL/'frozen.json')['policies']['specialist']['temperature'])
    ids,groups=as_ids(task,cal['rows'])
    np.savez_compressed(folder/'calibration.npz',id=ids,group=groups,y=y,**z)
    ck.update(source_checkpoint_sha256=digest(best),training_status=status,evaluation_status='offline_only')
    ck['task_config']['calibration']=dict(method='scalar temperature NLL',temperature=t,split='calibration',
        manifest_sha256=data['manifest_sha256'],source_checkpoint_sha256=digest(best),
        n_samples=len(y),groups=len(set(groups)))
    atomic_save(ck,candidate)
    lock=dict(stamp=stamp,candidate=digest(candidate),control=entry['sha256'],policies=pol,
              rotations=[0,90,180,270] if task=='skin' else [0],calibration=digest(folder/'calibration.npz'))
    write_json(path,lock)
    print(task,'frozen',pol,flush=True)
    return read(path)


def summarize(task, part, logits, policies, status, split):
    ids,groups=as_ids(task,part['rows'])
    y=np.asarray(part['labels'])
    target=4 if task=='skin' else 2
    names=['akiec','bcc','bkl','df','mel','nv','vasc'] if task=='skin' else ['CNV','DME','DRUSEN','NORMAL']
    arrays=dict(id=np.asarray(ids),group=np.asarray(groups),y=y)
    metrics={}
    for k,pol in policies.items():
        if k=='specialist' and k not in logits:
            continue
        z=logits['dense' if k=='preserve_B1' else k]
        mandatory=logits['start'][:,0].argmax(1)==4 if k=='preserve_B1' else np.zeros(len(y),bool)
        p,flags=apply_rule(task,z,pol,mandatory)
        raw=probabilities(z[:,0])
        pred=p.argmax(1)
        np.testing.assert_array_equal(pred,z[:,0].argmax(1))
        if flags is None:
            flags=pred==target
        if not flags[mandatory | (pred==target)].all():
            raise ValueError('Mandatory call dropped')
        metrics[k]=m=classifier_metrics(y,p,names)
        m.update(raw=dict(calibration=calibration_metrics(y,raw)),operating=operating(y,target,flags),
                 ordinary=operating(y,target,pred==target))
        if task=='skin':
            m['budget_met']=m['operating']['false_per_100_negative']<=10
            arrays[k+'_mean']=skin_scores(z,pol['temperature'])
        elif split=='test' and k=='dense':
            cm=np.asarray(m['confusion_matrix'])
            m['row_normalized_confusion_matrix']=(cm/cm.sum(1,keepdims=True)).tolist()
            m['training_status']=status
            for j,name in enumerate(names):
                use=y==j
                m['per_class'][name]['recall_interval']=bootstrap_groups(pred[use]==j,np.asarray(groups)[use],np.mean)
            m['historical_gates_met']=passes(m)
        arrays.update({k+'_p':p,k+'_flags':flags,k+'_logits':z})
    return metrics,arrays


def scalars(y,p,flags,n):
    pred=p.argmax(1)
    mat=np.bincount(n*y+pred,minlength=n*n).reshape(n,n)
    diag=mat.diagonal()
    target=4 if n==7 else 2
    positive=y==target
    result=dict(accuracy=float((pred==y).mean()),macro_f1=float((2*diag/(mat.sum(0)+mat.sum(1)).clip(min=1)).mean()),
                target_recall=float(flags[positive].mean()),false_rate=float(flags[~positive].mean()),
                alert_rate=float(flags.mean()),ece=calibration_metrics(y,p)[ECE])
    for j in range(n):
        result[f'recall_{j}']=float(diag[j]/max(1,mat[j].sum()))
    return result


def paired(arrays,a,b):
    y=arrays['y']
    pa,pb=arrays[a+'_p'],arrays[b+'_p']
    fa,fb=arrays[a+'_flags'],arrays[b+'_flags']
    n=pa.shape[1]
    positive=y==(4 if n==7 else 2)
    correct_a,correct_b=pa.argmax(1)==y,pb.argmax(1)==y
    counts=dict(ordinary_corrected=int((~correct_a&correct_b).sum()),ordinary_regressed=int((correct_a&~correct_b).sum()),
                recovered=int((positive&~fa&fb).sum()),new_misses=int((positive&fa&~fb).sum()),
                cleared_false=int((~positive&fa&~fb).sum()),new_false=int((~positive&~fa&fb).sum()))
    stats={}
    for idx in [np.arange(len(y)),*draws(arrays['group'])]:
        before=scalars(y[idx],pa[idx],fa[idx],n)
        after=scalars(y[idx],pb[idx],fb[idx],n)
        for k in before:
            stats.setdefault(k,[]).append(after[k]-before[k])
    return dict(counts=counts,delta={k:dict(value=v[0],ci95=np.quantile(v[1:],[.025,.975]).tolist())
                                     for k,v in stats.items()})


def check_replay(task, arrays,entry):
    prior=(ROOT/entry['policy']['artifact']).parent/'historical-cases.npz'
    with np.load(prior) as old:
        for k in ('id','group','y','start_flags'):
            np.testing.assert_array_equal(arrays[k],old[k])
        np.testing.assert_allclose(arrays['start_p'],old['start_p'],rtol=1e-6,atol=1e-6)
    if task=='oct':
        with np.load(SPECIAL/'test-scores.npz') as old:
            for k in ('id','group','y'):
                np.testing.assert_array_equal(arrays[k],old[k])
            np.testing.assert_allclose(arrays['specialist_p'],old['specialist_p'],rtol=1e-6,atol=1e-6)


def main(task):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    folder=OUT/task
    data=study_data(task)
    run=read(folder/'inputs.json')
    if inputs(task,data)!=run:
        raise ValueError('Control, policy or split changed')
    entry=run['baseline']
    status=completed_status(folder/'train')
    base,cfg,source=start(task)
    if digest(source)!=entry['sha256'] or cfg['class_names']!=data['class_names']:
        raise ValueError('Baseline mismatch')
    if task=='oct':
        prior=read(SPECIAL/'frozen.json')
        if prior['checkpoint']!=entry['sha256'] or prior['manifest']!=data['manifest_sha256']:
            raise ValueError('Specialist baseline or manifest mismatch')
    lock=freeze(task,data,base,entry,status)
    model,cfg2=load_model(task,folder/'candidate.pt','cuda')
    if cfg2['preprocessing']!=cfg['preprocessing'] or cfg2['calibration']['temperature']!=lock['policies']['dense']['temperature']:
        raise ValueError('Policy or preprocessing mismatch')
    for split in ('calibration','val','test'):
        if split=='calibration':
            if digest(folder/'calibration.npz')!=lock['calibration']:
                raise ValueError('Changed calibration data')
            with np.load(folder/'calibration.npz') as c:
                z={k:c[k] for k in ('start','dense')}
                np.testing.assert_array_equal(c['y'],data[split]['labels'])
        else:
            z=collect(task,dict(start=base,dense=model),data[split],task=='oct' and split=='test')
        metrics,arrays=summarize(task,data[split],z,lock['policies'],status,split)
        report=dict(arms=metrics,units=len(arrays['y']),groups=len(set(arrays['group'])),
                    frozen=digest(folder/'frozen.json'),evaluator=digest(__file__))
        if split=='test':
            check_replay(task,arrays,entry)
            report['paired']={'dense_minus_start':paired(arrays,'start','dense')}
            if task=='skin':
                report['paired']['preserve_minus_start']=paired(arrays,'start','preserve_B1')
            else:
                report['paired']['dense_minus_specialist']=paired(arrays,'specialist','dense')
            report['evidence']='Single-seed historical replay'
        np.savez_compressed(folder/(split+'-cases.npz'),**arrays)
        report['cases']=digest(folder/(split+'-cases.npz'))
        write_json(folder/(split+'.json'),report)
        print(task,split,{k:(m['accuracy'],m['f1'],m['operating']['tp'],m['operating']['fp'],
                             m['calibration'][ECE]) for k,m in metrics.items()},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('task',choices=EXPECTED)
    main(parser.parse_args().task)
