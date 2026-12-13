"""Matched final-linear-layer experiments on fixed features in original manifest order."""
import argparse
from collections import Counter
import numpy as np
import torch
from sklearn.metrics import f1_score
from common import *
from evaluation.validated_metrics import probabilities, fit_temperature, classifier_metrics, bootstrap_groups
from operating_points import chest_threshold, describe
from training.stopping import EarlyStopping
from training.trainer import atomic_save


def cached(task,split):
    path=run(task)/(split+'.npz')
    meta=read(path.with_suffix('.json'))
    if (meta['sha256'],meta['base'],meta['manifest'])!=(digest(path),digest(checkpoint(task)),digest(manifest(task))):
        raise ValueError('Feature provenance changed')
    with np.load(path) as d:
        return dict(d)


def linear(task):
    source=torch.load(checkpoint(task),weights_only=True,map_location='cpu')
    state=source['model_state_dict']
    w=state['classifier.5.weight']
    head=torch.nn.Linear(w.shape[1],w.shape[0])
    head.load_state_dict({k:state['classifier.5.'+k] for k in ('weight','bias')})
    return head


def draws(task,arm,data,epoch):
    y,g=data['y'],data['group']
    rng=np.random.default_rng(SEED+epoch)
    idx=rng.permutation(len(y))
    edge=rng.random(len(y))<.5
    if task=='oct':
        for label in np.unique(y):
            positions=np.flatnonzero(y[idx]==label)
            pool=np.flatnonzero(y==label)
            _,inv,count=np.unique(g[pool],return_inverse=True,return_counts=True)
            weights=np.ones(len(pool)) if arm=='control' else 1/count[inv]
            idx[positions]=rng.choice(pool,len(pool),p=weights/weights.sum())
    return idx,edge if arm=='candidate' and task=='pneumonia' else np.zeros(len(y),bool)


def step(head,optimizer,x,y,weights,binary):
    z=head(x)
    loss=(torch.nn.functional.binary_cross_entropy_with_logits(z.flatten(),y.float(),pos_weight=weights)
          if binary else torch.nn.functional.cross_entropy(z,y,weight=weights))
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite training loss')
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()


def smoke(task,data,weights):
    root=run(task)/'checkpoints/smoke'
    head=linear(task)
    initial=head.weight.detach().clone()
    opt=torch.optim.AdamW(head.parameters(),lr=.0001,weight_decay=.0001)
    idx=np.concatenate([np.flatnonzero(data['y']==i)[:4] for i in np.unique(data['y'])])
    x,y=torch.from_numpy(data['features'][idx]),torch.from_numpy(data['y'][idx])
    loss=step(head,opt,x,y,weights,task=='pneumonia')
    assert not torch.equal(head.weight,initial)
    atomic_save(dict(head=head.state_dict(),optimizer=opt.state_dict()),root/'latest.pt')
    restored=linear(task)
    opt2=torch.optim.AdamW(restored.parameters(),lr=.0001,weight_decay=.0001)
    ck=torch.load(root/'latest.pt',weights_only=True)
    restored.load_state_dict(ck['head'])
    opt2.load_state_dict(ck['optimizer'])
    assert torch.equal(head(x),restored(x))
    for model,optimizer in [(head,opt),(restored,opt2)]:
        step(model,optimizer,x,y,weights,task=='pneumonia')
    assert torch.equal(head(x),restored(x))
    write_json(root/'smoke.json',dict(rows=len(y),classes=sorted(set(y.tolist())),loss=loss,reload=True,
                                    resumed_update_equal=True,parameter_update=True,role='engineering only'))


def zvalues(head,d,key='features'):
    with torch.no_grad():
        return head(torch.from_numpy(d[key])).numpy()


def specificity(y,z):
    p=probabilities(z)[:,1]
    return float((p[y==0]<chest_threshold(y,p)).mean())


def fit(task,arm,train,val,weights):
    root=run(task)/'checkpoints'/arm
    head=linear(task)
    optimizer=torch.optim.AdamW(head.parameters(),lr=.0001,weight_decay=.0001)
    stop=EarlyStopping()
    history=[]
    counts=Counter()
    fingerprint=[digest(p) for p in (checkpoint(task),run(task)/'protocol.md',run(task)/'train.npz',run(task)/'val.npz',Path(__file__))]
    if (root/'latest.pt').exists():
        ck=torch.load(root/'latest.pt',weights_only=True)
        assert fingerprint==ck['fingerprint'] and ck['arm']==arm
        history,counts=ck['history'],Counter(ck['counts'])
        head.load_state_dict(ck['head'])
        optimizer.load_state_dict(ck['optimizer'])
        stop=EarlyStopping(**ck['stop'])
    for epoch in range(len(history)+1,49):
        if history and history[-1]['stopped']:
            break
        idx,edge=draws(task,arm,train,epoch)
        # Both arms receive identical class frequencies. Changing groups changes exposure within class.
        np.testing.assert_array_equal(np.bincount(train['y'][idx]),np.bincount(train['y']))
        counts.update(train['group'][idx].tolist())
        losses=[]
        for start in range(0,len(idx),128):
            batch=idx[start:start+128]
            x=train['features'][batch]
            mask=edge[start:start+128]
            if mask.any():
                x[mask]=train['edge_features'][batch[mask]]
            losses.append(step(head,optimizer,torch.from_numpy(x),torch.from_numpy(train['y'][batch]),weights,task=='pneumonia'))
        z=zvalues(head,val)
        metric=specificity(val['y'],z) if task=='pneumonia' else float(f1_score(val['y'],z.argmax(1),average='macro'))
        improved,stopped=stop.update(metric,epoch)
        history.append(dict(epoch=epoch,metric=metric,loss=float(np.mean(losses)),edge_draws=int(edge.sum()),
                            class_counts=np.bincount(train['y'][idx]).tolist(),stopped=stopped))
        if improved:
            atomic_save(head.state_dict(),root/'best.pt')
        atomic_save(dict(head=head.state_dict(),optimizer=optimizer.state_dict(),history=history,counts=dict(counts),
            stop=stop.state_dict(),arm=arm,fingerprint=fingerprint),root/'latest.pt')
    write_json(root/'history.json',dict(history=history,stop=stop.state_dict(),group_draws=counts,
        weights=weights.tolist(),status='validation early stopping' if history[-1]['stopped'] else 'epoch budget',
        sampling='same class slots and count per epoch',base=digest(checkpoint(task)),best=digest(root/'best.pt')))
    head.load_state_dict(torch.load(root/'best.pt',weights_only=True))
    return head,history[-1]['stopped']


def oct_compare(y,zs,groups):
    names=['CNV','DME','DRUSEN','NORMAL']
    result={k:classifier_metrics(y,probabilities(z),names) for k,z in zs.items()}
    base=zs['control'].argmax(1)
    cand=zs['candidate'].argmax(1)
    result['paired']={}
    for i,name in enumerate(names):
        use=y==i
        result['paired'][name]=dict(corrected=int(sum(use&(base!=i)&(cand==i))),
            regressed=int(sum(use&(base==i)&(cand!=i))),interval=bootstrap_groups((cand[use]==i).astype(int)-(base[use]==i),groups[use],np.mean))
    return result


def main(task):
    torch.set_num_threads(2)
    out=run(task)
    train,val=cached(task,'train'),cached(task,'val')
    c=np.bincount(train['y'])
    w=np.sqrt(c.sum()/(len(c)*c))
    weights=torch.tensor(np.sqrt(c[0]/c[1]) if task=='pneumonia' else w/w.mean(),dtype=torch.float32)
    smoke(task,train,weights)
    heads={}
    stopped={}
    for arm in ('control','candidate'):
        heads[arm],stopped[arm]=fit(task,arm,train,val,weights)
    zs={'archived':val['z'],**{k:zvalues(h,val) for k,h in heads.items()}}
    y=val['y']
    policy=dict(task=task,base=str(checkpoint(task).relative_to(ROOT)),base_sha256=digest(checkpoint(task)),
                weights={k:digest(out/'checkpoints'/k/'best.pt') for k in heads},protocol_sha256=digest(out/'protocol.md'))
    if task=='oct':
        result=oct_compare(y,zs,val['group'])
        metrics=result['candidate']['per_class']
        advance=(all(stopped.values()) and metrics['DRUSEN']['recall']>result['control']['per_class']['DRUSEN']['recall']
                 and all(v['recall']>=.8 for v in metrics.values()))
        csv_out(out/'validation-paired.csv',(dict(id=id,cluster=g,label=int(t),**{k:int(z[i].argmax()) for k,z in zs.items()})
            for i,(id,g,t) in enumerate(zip(val['id'],val['group'],y))))
        if advance:
            cal=cached(task,'calibration')
            z=zvalues(heads['candidate'],cal)
            t=fit_temperature(z,cal['y'])
            a,b=probabilities(z),probabilities(z,t)
            assert np.array_equal(a.argmax(1),b.argmax(1))
            from evaluation.validated_metrics import calibration_metrics
            raw,calibrated=[calibration_metrics(cal['y'],p) for p in (a,b)]
            result['calibration']=dict(raw=raw,calibrated=calibrated)
            advance=(calibrated['ece_10_equal_width_top_label']<=.05 and all(calibrated[k]<=raw[k] for k in ('nll','brier_multiclass_sum')))
            policy['temperature']=t
            np.savez(out/'calibration-candidate.npz',id=cal['id'],group=cal['group'],y=cal['y'],logits=z)
    else:
        cal=cached(task,'calibration')
        matched={k:specificity(y,z) for k,z in zs.items()}
        advance=all(stopped.values()) and matched['candidate']>max(matched['control'],matched['archived'])
        result=dict(matched_validation_specificity=matched)
        flags={}
        policy['thresholds']={}
        for k,z in zs.items():
            cz=cal['z'] if k=='archived' else zvalues(heads[k],cal)
            t=fit_temperature(cz,cal['y'])
            threshold=chest_threshold(cal['y'],probabilities(cz,t)[:,1])
            flags[k]=probabilities(z,t)[:,1]>=threshold
            alt=val['alt'] if k=='archived' else zvalues(heads[k],val,'edge_features')
            shift=probabilities(alt,t)[:,1]-probabilities(z,t)[:,1]
            policy['thresholds'][k]=dict(temperature=t,threshold=threshold)
            result.setdefault('stability',{})[k]=dict(mean_absolute=float(abs(shift).mean()),threshold_flips=int(sum(flags[k]!=(probabilities(alt,t)[:,1]>=threshold))))
        result['locked']={k:describe(y,flags['archived'],b,val['group']) for k,b in flags.items()}
        csv_out(out/'validation-paired.csv',(dict(id=id,cluster=g,label=int(t),**{k:int(b[i]) for k,b in flags.items()})
               for i,(id,g,t) in enumerate(zip(val['id'],val['group'],y))))
    policy['advanced']=bool(advance)
    write_json(out/'checkpoints/policy.json',policy)
    write_json(out/'development.json',dict(advanced=bool(advance),stopped=stopped,**result))
    print(task,'advanced',advance,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('task',choices=['oct','pneumonia'])
    main(parser.parse_args().task)
