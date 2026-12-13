"""Freeze D201 after calibration and compare on matching historical classifier cases."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import torch
from d201_data import ROOT, OUT, CHEST, D121, cohort, controls, digest, read, write_json, verified_bytes
from dense_compare import as_ids,fit_review,paired,summarize
from compare_chest_densenet import chest_threshold,metrics,pseudonym,paired as chest_paired
from evaluation.oct_release import completed_status
from evaluation.validated_metrics import probabilities, classifier_metrics, fit_temperature, calibration_metrics
from models.checkpoint import load_model
from training.trainer import atomic_save
from preprocessing.preprocess import decode,transform


@torch.inference_mode()
def predict(task,models,data,split):
    rows=data[split]['rows']
    folder=OUT/task
    cache=folder/'val-boxes.npy'
    boxes=None
    if split=='val' and cache.exists():
        if digest(cache)!=read(cache.with_suffix('.json'))['sha256']:
            raise ValueError('Cache mismatch')
        boxes=np.load(cache)
    def one(i):
        if boxes is None:
            im=decode(verified_bytes(rows[i]))
        else:
            im=boxes[i] if task!='oct' else np.repeat(boxes[i,:,:,None],3,2)
        return transform(im,task,(224,224))['image']
    bs=16 if task=='pneumonia' and split=='test' else 8
    chunks={k:[] for k in models}
    with ThreadPoolExecutor(5) as pool:
        stream=pool.map(one,range(len(rows)),buffersize=64)
        for off in range(0,len(rows),bs):
            x=torch.stack([next(stream) for i in range(min(bs,len(rows)-off))]).cuda()
            for key,model in models.items():
                z=torch.stack([model(x.rot90(j,(-2,-1)).contiguous()) for j in range(4 if task=='skin' else 1)],1)
                chunks[key].append(z.float().cpu().numpy())
            if off and off%2048==0:
                print(task,split,off,flush=True)
    out={k:np.concatenate(v) for k,v in chunks.items()}
    if any(not np.isfinite(v).all() for v in out.values()):
        raise ValueError('Invalid scores')
    return out


def prior(task,split,part):
    folder=D121/task
    report=read(folder/(split+'.json'))
    cases=folder/(split+'-cases.npz')
    if digest(cases)!=report['cases'] or digest(folder/'frozen.json')!=report['frozen']:
        raise ValueError('Archived prediction mismatch')
    ids,groups=as_ids(task,part['rows'])
    with np.load(cases) as src:
        for key,value in [('id',ids),('group',groups),('y',part['labels'])]:
            np.testing.assert_array_equal(src[key],value)
        return dict(src)


def freeze(task,data,refs,models,status):
    folder=OUT/task
    best=folder/'train/best.pt'
    dest=folder/'candidate.pt'
    path=folder/'frozen.json'
    stamp=dict(source=digest(best),inputs=digest(folder/'inputs.json'),training=digest(folder/'train/training-lock.json'),
               status=digest(folder/'train/status.json'),protocol=digest(OUT/'PROTOCOL.md'))
    if path.exists():
        item=read(path)
        if item['stamp']!=stamp or digest(dest)!=item['candidate'] or digest(folder/'cal.npz')!=item['calibration']:
            raise ValueError('Frozen study changed')
        return item
    ck=torch.load(best,weights_only=True,map_location='cpu')
    if ck['epoch']!=status['best_epoch'] or ck['task_config']['backbone']!='densenet201.tv_in1k':
        raise ValueError('Unexpected D201 weights')
    model,_=load_model(task,best,'cuda',require_calibration=False)
    z=predict(task,dict(dense=model,**models),data,'calibration')
    part=data['calibration']
    y=np.asarray(part['labels'])
    t=fit_temperature(z['dense'][:,0],y)
    pol={'start':refs['current']['policy']['parameters'],'dense':dict(temperature=t)}
    if task=='pneumonia':
        pol['dense']['threshold']=chest_threshold(y,probabilities(z['dense'][:,0],t)[:,1])
        pol['d121']={k:refs['d121'][k] for k in ('temperature','threshold')}
    if task=='skin':
        a=prior(task,'calibration',part)
        pol['dense']=fit_review(y,z['dense'],t,np.zeros(len(y),bool))
        pol['preserve_B1']=fit_review(y,z['dense'],t,a['start_logits'][:,0].argmax(1)==4)
    ck.update(source_checkpoint_sha256=digest(best),training_status=status,evaluation_status='offline_only')
    ck['task_config']['calibration']=dict(temperature=t,split='calibration',manifest_sha256=data['manifest_sha256'],
        source_checkpoint_sha256=digest(best),n_samples=len(y),groups=len(set(part['groups'])),method='scalar temperature NLL')
    np.savez_compressed(folder/'cal.npz',**z)
    atomic_save(ck,dest)
    lock=dict(stamp=stamp,candidate=digest(dest),calibration=digest(folder/'cal.npz'),controls=refs,
              policies=pol,rotations=[0,90,180,270] if task=='skin' else [0])
    write_json(path,lock)
    print('Frozen',task,pol,flush=True)
    return read(path)


def chest(part,z,pol,split):
    y=np.array(part['labels'])
    ids,groups=as_ids('pneumonia',part['rows'])
    arrays=dict(id=ids,group=groups,y=y)
    arms={}
    for k,logits in z.items():
        p=probabilities(logits[:,0],pol[k]['temperature'])
        s=p[:,1]
        flags=s>=pol[k]['threshold']
        arrays.update({k+'_p':p,k+'_flags':flags,k+'_logits':logits})
        m=classifier_metrics(y,p,['Normal','Pneumonia'])
        m.update(operating=metrics(y,flags),ordinary=metrics(y,s>=.5),
                 raw=dict(calibration=calibration_metrics(y,probabilities(logits[:,0]))))
        if split=='val':
            m['validation_floor']=metrics(y,s>=chest_threshold(y,s))
        arms[k]=m
    pairs={}
    if split=='test':
        with (CHEST/'test.csv').open() as f:
            old=list(csv.DictReader(f))
        np.testing.assert_array_equal([r['image'] for r in old],[pseudonym(r['image_id']) for r in part['rows']])
        np.testing.assert_array_equal([int(r['label']) for r in old],y)
        for k,col in [('start','B2'),('d121','D121')]:
            np.testing.assert_allclose(arrays[k+'_p'][:,1],[float(r[col]) for r in old],atol=1e-5,rtol=0)
            for mode in ('at98','at50'):
                def flags(arm):
                    return arrays[arm+'_flags'] if mode=='at98' else arrays[arm+'_p'][:,1]>=.5
                np.testing.assert_array_equal(flags(k),[int(r[col+'_'+mode]) for r in old])
                counts=chest_paired(y,np.asarray(part['groups']),flags(k),flags('dense'))
                pairs[k+'_'+mode]=dict(delta=counts['D121_minus_B2'],intervals=counts['paired_intervals'],
                    counts={key:counts[key] for key in ('cleared_false_alerts','new_false_alerts',
                                                        'recovered_pneumonias','newly_missed_pneumonias')})
    return arms,arrays,pairs


def multiclass(task,part,z,pol,status,split):
    archived=prior(task,split,part)
    z['start']=archived['start_logits']
    arms,arrays=summarize(task,part,z,pol,status,split)
    for key in ('start_flags','start_p'):
        np.testing.assert_array_equal(arrays[key],archived[key])
    prior_arms=read(D121/task/(split+'.json'))['arms']
    pairs={}
    for old,new in [('dense','d121'),('preserve_B1','d121_preserve'),('specialist','specialist')]:
        if old in prior_arms:
            arms[new]=prior_arms[old]
            for suffix in ('_p','_flags','_logits','_mean'):
                if old+suffix in archived:
                    arrays[new+suffix]=archived[old+suffix]
    if split=='test':
        for arm in ('start','d121','specialist'):
            if arm in arms:
                pairs[arm]=paired(arrays,arm,'dense')
        if task=='skin':
            for arm in ('start','d121_preserve'):
                pairs['preserve_vs_'+arm]=paired(arrays,arm,'preserve_B1')
    return arms,arrays,pairs


def main(task):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    folder=OUT/task
    data=cohort(task)
    refs=controls(task)
    info=read(folder/'inputs.json')
    if refs!=info['controls'] or info['manifest']!=data['manifest_sha256']:
        raise ValueError('Inputs changed')
    status=completed_status(folder/'train')
    models={}
    if task=='pneumonia':
        for k,entry in refs.items():
            models['start' if k=='current' else k]=load_model(task,ROOT/entry['checkpoint'],'cuda')[0]
    lock=freeze(task,data,refs,models,status)
    model,cfg=load_model(task,folder/'candidate.pt','cuda')
    if digest(folder/'candidate.pt')!=lock['candidate'] or cfg['calibration']['temperature']!=lock['policies']['dense']['temperature']:
        raise ValueError('D201 checkpoint mismatch')
    for split in ('calibration','val','test'):
        part=data[split]
        if split=='calibration':
            with np.load(folder/'cal.npz') as f:
                z=dict(f)
        else:
            z=predict(task,dict(dense=model,**models),data,split)
        if task=='pneumonia':
            arms,arrays,pairs=chest(part,z,lock['policies'],split)
        else:
            arms,arrays,pairs=multiclass(task,part,z,lock['policies'],status,split)
        cases=folder/(split+'-cases.npz')
        np.savez_compressed(cases,**arrays)
        report=dict(arms=arms,paired=pairs,split=split,units=len(part['rows']),groups=len(set(part['groups'])),
                    cases=digest(cases),frozen=digest(folder/'frozen.json'),evaluator=digest(__file__))
        write_json(folder/(split+'.json'),report)
        print(task,split,{k:(round(m['accuracy'],5),round(m['f1'],5),m['operating']['tp'],m['operating']['fp'])
                          for k,m in arms.items()},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('task',choices=['skin','oct','pneumonia'])
    main(parser.parse_args().task)
