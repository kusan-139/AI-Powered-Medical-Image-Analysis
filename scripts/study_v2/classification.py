"""Reconcile classification replays and select a fixed four-view lesion policy."""
import argparse
from collections import Counter
import time
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score,balanced_accuracy_score
from common import *
from features import records
from heads import cached, oct_compare
from operating_points import describe, chest_threshold, index_lesions
from audit_melanoma_review import choose_threshold
from improve_melanoma_review import sweep
from evaluation.validated_metrics import probabilities, fit_temperature, classifier_metrics, bootstrap_groups, calibration_metrics
from data.manifests import load_data
from preprocessing.preprocess import decode,transform
from models.checkpoint import load_model


def exact_rows(task,data,split,d):
    rows=records(task,data,split)
    np.testing.assert_array_equal(d['id'],[token(r['image_path']) for r in rows])
    np.testing.assert_array_equal(d['y'],[r['label'] for r in rows])
    return rows,np.array([group(task,r) for r in rows])


def skin_arms(d,temperature):
    return {'score':probabilities(d['z'],temperature)[:,4],'eight':d['alt'].mean(1),
            'four':d['alt'][:,::2].mean(1)}


def pairs(truth,a,b,g):
    report=describe(truth,a,b,g)
    report.update(recovered=int(sum(truth&~a&b)),regressed=int(sum(truth&a&~b)),
        new_false=int(sum(~truth&~a&b)),cleared_false=int(sum(~truth&a&~b)))
    gain=int(sum(truth&b)-sum(truth&a))
    report['incremental_reviews_per_additional_melanoma']=float((b.sum()-a.sum())/gain) if gain>0 else None
    for k,f in [('reference',a),('policy',b)]:
        report[k]['false_reviews_per_100_nonmelanomas']=float(100*f[~truth].mean()) if (~truth).any() else None
    return report


def skin(data):
    out=run('skin')
    archive_policy=read(V1/'skin_linked_policy.json')
    temperature=archive_policy['calibration']['temperature']
    cal=cached('skin','calibration')
    exact_rows('skin',data,'calibration',cal)
    thresholds={k:choose_threshold(sweep(cal['y'],cal['z'].argmax(1),v,4),10)['threshold']
        for k,v in skin_arms(cal,temperature).items()}
    np.testing.assert_allclose([thresholds['score'],thresholds['eight']],archive_policy['thresholds'],atol=1e-10)
    policy=dict(task='skin',base_sha256=digest(checkpoint('skin')),thresholds=thresholds,temperature=temperature,
        views=[0,2,4,6],protocol_sha256=digest(out/'protocol.md'),calibration_sha256=digest(out/'calibration.npz'))
    write_json(out/'checkpoints/policy.json',policy)
    for split in ('val','test'):
        d=cached('skin',split)
        rows,g=exact_rows('skin',data,split,d)
        assert len(set(g))==len(rows)
        chosen=set(d['id'])
        csv_out(out/(split+'-secondary.csv'),(dict(id=token(r['image_path']),cluster=token(r['group_id']),
             reason='secondary verified group view') for r in data[split]['rows'] if token(r['image_path']) not in chosen))
        cls=d['z'].argmax(1)
        o=cls==4
        truth=d['y']==4
        scores=skin_arms(d,temperature)
        flags={'ordinary':o,**{k:o|(s>=thresholds[k]) for k,s in scores.items()}}
        assert all(np.all(f[o]) for f in flags.values())
        compares={k:pairs(truth,o,b,g) for k,b in flags.items()}
        compares['four_vs_eight']=pairs(truth,flags['eight'],flags['four'],g)
        compares['four_vs_score']=pairs(truth,flags['score'],flags['four'],g)
        compares['units']=len(rows)
        compares['melanomas']=int(truth.sum())
        compares['excluded_views']=len(data[split]['rows'])-len(rows)
        compares['by_ordinary_class']={name:{k:dict(recovered=int(sum(truth&(cls==i)&~o&f)),
            persistent=int(sum(truth&(cls==i)&~f)),new_false=int(sum(~truth&(cls==i)&~o&f))) for k,f in flags.items()}
            for i,name in enumerate(data['class_names'])}
        csv_out(out/(split+'-queues.csv'),(dict(id=d['id'][i],cluster=d['group'][i],label=int(d['y'][i]),ordinary_class=int(cls[i]),
            **{k:int(b[i]) for k,b in flags.items()},**{f'view_{j}':float(v) for j,v in enumerate(d['alt'][i])})
            for i in range(len(rows))))
        write_json(out/(split+'-metrics.json'),compares)
        if split=='test':
            assert [(compares[k]['policy']['tp'],compares[k]['policy']['fp']) for k in ('ordinary','score','eight')]==[(60,35),(67,71),(73,86)]


def chest(data):
    out=run('pneumonia')
    policy=read(V1/'pneumonia_policy.json')
    val,cal,d=[cached('pneumonia',k) for k in ('val','calibration','test')]
    temp=policy['calibration']['temperature']
    t=fit_temperature(cal['alt'],cal['y'])
    thresholds=[chest_threshold(cal['y'],probabilities(cal[k],v)[:,1]) for k,v in [('z',temp),('alt',t)]]
    np.testing.assert_allclose(thresholds,policy['thresholds'],atol=1e-7)
    for split,cache in [('val',val),('test',d)]:
        rows,g=exact_rows('pneumonia',data,split,cache)
        truth=cache['y']==1
        p,q=[probabilities(cache[k],temp)[:,1] for k in ('z','alt')]
        a,b=p>=.5,q>=.5
        aq=probabilities(cache['alt'],t)[:,1]
        matched=describe(truth,p>=thresholds[0],aq>=thresholds[1],g)
        stress=describe(truth,a,b,g)
        flips={label:dict(up=int(sum(m&~a&b)),down=int(sum(m&a&~b))) for label,m in [('normal',~truth),('pneumonia',truth)]}
        strata={}
        aspect=np.array([r['width']/r['height'] for r in rows])
        pad=1-np.round(224*np.minimum(aspect,1/aspect))/224
        for field,values in [('aspect',np.digitize(aspect,[1,1.25,1.5])),('pad_fraction',np.digitize(pad,[.1,.25,.4])),
                            ('mode',[r['mode'] for r in rows]),('exif',[r['has_exif'] for r in rows])]:
            strata[field]={}
            for k in np.unique(values):
                sub=np.asarray(values)==k
                strata[field][str(k)]=dict(n=int(sub.sum()),shift=float((q-p)[sub].mean()),abs_shift=float(abs(q-p)[sub].mean()))
        write_json(out/(split+'-replay.json'),dict(fixed_half=stress,matched=matched,flips=flips,thresholds=thresholds,
                    edge_temperature=t,strata=strata,site_missing=len(rows),protocol_missing=len(rows)))
        csv_out(out/(split+'-replay.csv'),(dict(id=cache['id'][i],cluster=cache['group'][i],label=int(truth[i]),
            pad_fraction=pad[i],aspect_ratio=aspect[i],baseline=p[i],edge_fixed=q[i],edge_calibrated=aq[i],
            ordinary_half=int(a[i]),edge_half=int(b[i]),ordinary_matched=int(p[i]>=thresholds[0]),edge_matched=int(aq[i]>=thresholds[1]))
            for i in range(len(rows))))
    feat=lambda r:[r['width'],r['height'],r['width']/r['height']]
    probe=RandomForestClassifier(n_estimators=100,max_depth=6,random_state=SEED,n_jobs=2)
    probe.fit([feat(r) for r in data['train']['rows']],data['train']['labels'])
    p=probe.predict_proba([feat(r) for r in data['val']['rows']])[:,1]
    write_json(out/'dimensions-probe.json',dict(features=['width','height','ratio'],split='val',n=len(p),
               auroc=roc_auc_score(val['y'],p),balanced_accuracy=balanced_accuracy_score(val['y'],p>=.5)))


def oct_replay(data):
    task='oct'
    out=run(task)
    report=read(archive(task)/'evaluation.json')
    temp=report['calibration_policy']['temperature']
    saved=np.load(archive(task)/'test_predictions.npz')
    rows=data['test']['rows']
    y=saved['labels']
    g=saved['groups']
    np.testing.assert_array_equal(y,data['test']['labels'])
    np.testing.assert_array_equal(g,data['test']['groups'])
    p=probabilities(saved['raw_logits'],temp)
    raw=probabilities(saved['raw_logits'])
    np.testing.assert_array_equal(p,saved['calibrated_probabilities'])
    np.testing.assert_array_equal(raw.argmax(1),p.argmax(1))
    metrics=classifier_metrics(y,p,data['class_names'])
    for i,name in enumerate(data['class_names']):
        s=y==i
        metrics['per_class'][name]['recall_interval']=bootstrap_groups(p[s].argmax(1)==i,g[s],np.mean)
    np.testing.assert_array_equal(metrics['confusion_matrix'],report['confusion_matrix'])
    for key in ('nll','brier_multiclass_sum','ece_10_equal_width_top_label'):
        np.testing.assert_allclose(metrics['calibration'][key],report['calibration'][key],atol=1e-12)
    d=cached(task,'test')
    exact_rows(task,data,'test',d)
    fresh=probabilities(d['z'],temp)
    metrics.update(raw=calibration_metrics(y,raw),fresh_argmax_disagreements=int(sum(p.argmax(1)!=fresh.argmax(1))),
                   archive_batch_max_abs=float(abs(p-fresh).max()),groups=len(np.unique(g)),temperature=temp,
                   row_normalized=(np.array(metrics['confusion_matrix'])/np.bincount(y)[:,None]).tolist())
    write_json(out/'historical.json',metrics)
    csv_out(out/'historical.csv',(dict(id=token(r['image_path']),cluster=token(g[i]),label=int(y[i]),
            archived_call=int(p[i].argmax()),fresh_call=int(fresh[i].argmax()),
            **{name:p[i,j] for j,name in enumerate(data['class_names'])}) for i,r in enumerate(rows)))
    cal=np.load(archive(task)/'calibration_predictions.npz')
    np.testing.assert_array_equal(cal['labels'],data['calibration']['labels'])
    c=cal['labels']==2
    write_json(out/'archived-calibration-drusen.json',dict(calls=np.bincount(cal['logits'][c].argmax(1),minlength=4).tolist()))


def oct_dev(data):
    task='oct'
    out=run(task)
    d=cached(task,'val')
    rows,g=exact_rows(task,data,'val',d)
    z,y=d['z'],d['y']
    c=z.argmax(1)
    groups=Counter(g)
    names=data['class_names']
    csv_out(out/'validation-inspection.csv',(dict(id=d['id'][i],group=d['group'][i],label=int(y[i]),prediction=int(c[i]),
        margin_drusen_cnv=float(z[i,2]-z[i,0]),margin_drusen_normal=float(z[i,2]-z[i,3]),width=r['width'],height=r['height'],
        effective_area=round(224*min(r['width']/r['height'],r['height']/r['width']))/224,group_images=groups[g[i]]) for i,r in enumerate(rows)))
    matched=[]
    correct=np.flatnonzero((y==2)&(c==2))
    for i in np.flatnonzero((y==2)&(c!=2)):
        def distance(j):
            return sum(abs(np.log(rows[i][s]/rows[j][s])) for s in ('width','height'))+abs(np.log(groups[g[i]]/groups[g[j]]))
        j=min(correct,key=distance)
        matched.append(dict(missed=d['id'][i],matched_correct=d['id'][j],distance=distance(j),
                            confusion=names[c[i]],miss_margin=float(z[i,2]-z[i,0]),correct_margin=float(z[j,2]-z[j,0])))
    csv_out(out/'matched-drusen.csv',matched)
    metrics=classifier_metrics(y,probabilities(z),names)
    metrics['row_normalized']=(np.array(metrics['confusion_matrix'])/np.bincount(y)[:,None]).tolist()
    write_json(out/'initial-validation.json',metrics)


@torch.inference_mode()
def latency(data):
    task='skin'
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(3)
    model,cfg=load_model(task,checkpoint(task),device)
    rows=records(task,data,'val')
    measures={k:[] for k in ('ordinary','eight','four')}
    for i in range(35):
        path=ROOT/rows[i]['image_path']
        for name in np.roll(list(measures),i%3):
            start=time.perf_counter()
            x=transform(decode(path),task,cfg['input_size'])['image'][None].to(device)
            scores=[]
            for j in ({'ordinary':[0],'eight':range(8),'four':range(0,8,2)}[name]):
                v=x.rot90(j//2,(-2,-1))
                z=model((v.flip(-1) if j%2 else v).contiguous()).cpu().numpy()
                scores.append(probabilities(z,cfg['calibration']['temperature'])[0,4])
            np.mean(scores)
            if i>=5:
                measures[name].append(1000*(time.perf_counter()-start))
    write_json(run(task)/'latency.json',dict(device=str(device),gpu=torch.cuda.get_device_name() if device.type=='cuda' else None,
         conditions='resident model, batch one, decode to synchronized score, 5 warmups, same 30 validation lesions, rotated arm order',
         statistics={k:dict(p50=float(np.median(v)),p95=float(np.quantile(v,.95)),samples=v) for k,v in measures.items()}))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['skin','pneumonia','oct','oct-dev','latency'])
    a=parser.parse_args().action
    torch.set_num_threads(2)
    fn={'skin':skin,'pneumonia':chest,'oct':oct_replay,'oct-dev':oct_dev,'latency':latency}[a]
    fn(load_data({'latency':'skin','oct-dev':'oct'}.get(a,a)))
