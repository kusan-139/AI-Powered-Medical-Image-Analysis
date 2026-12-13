"""Train, calibrate and freeze a pairwise OCT head before paired historical replay."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import f1_score

from oct_pair_features import NAMES, OFFSET, STUDY, context, extract, members
from common import csv_out, digest, read, write_json
from data.manifests import load_data
from evaluation.validated_metrics import calibration_metrics, classifier_metrics, fit_temperature, probabilities
from finetune_networks import DEVICE
from lr_sweep_train import start
from training.stopping import EarlyStopping
from training.trainer import atomic_save, restore_rng, rng_state, seed_all

ARMS = ('start','offset','cutoff_only','specialist')


def load_features(folder,split):
    path = folder/(split+'-features.npz')
    meta = read(path.with_suffix('.json'))
    if meta['file']!=digest(path) or meta['stamp']['weights']!=context()['baseline']['sha256']:
        raise ValueError(f'Feature provenance mismatch: {split}')
    with np.load(path) as d:
        return dict(d)


def offset_logits(data):
    z = data['z'].astype(float)
    z[:,2] += read(OFFSET/'frozen.json')['parameters']['offset']
    return z


def route(z,score,cutoff):
    use = np.isin(z.argmax(1),[0,2])
    margin = np.asarray(score,dtype=float)[use]-cutoff
    peak = z[use].max(1)
    out = z.copy()
    out[use,0] = peak-np.maximum(margin,0)
    out[use,2] = peak+np.minimum(margin,0)
    expected = z.argmax(1)
    expected[use] = np.where(margin>0,2,0)
    if not np.array_equal(out.argmax(1),expected):
        raise ValueError('Pair routing or score precision changed a four-class decision')
    return out


def cutoff(z,score,y):
    # Only routed CNV labels can be correctly called CNV. The denominator includes every CNV label.
    truth = y==0
    can_clear = np.isin(z.argmax(1),[0,2]) & truth
    required = (9*int(truth.sum())+9)//10
    if required==0 or can_clear.sum()<required:
        raise ValueError('The fixed router cannot reach the calibration CNV floor')
    return float(np.sort(score[can_clear])[required-1])


def build(width):
    return torch.nn.Sequential(torch.nn.Linear(width,128),torch.nn.ReLU(),torch.nn.Dropout(.2),torch.nn.Linear(128,1)).to(DEVICE)


@torch.inference_mode()
def predict(head,x):
    head.eval()
    return torch.cat([head(v).flatten() for v in x.split(512)]).cpu().numpy()


def train(folder):
    tr,val = [load_features(folder,s) for s in ('train','val')]
    assert set(tr['y'])=={0,2} and not set(tr['group'])&set(val['group'])
    x = torch.from_numpy(tr['features']).to(DEVICE)
    mean,std = x.mean(0),x.std(0,unbiased=False).clamp_min(.001)
    x = (x-mean)/std
    xv = (torch.from_numpy(val['features']).to(DEVICE)-mean)/std
    y = torch.from_numpy((tr['y']==2).astype('float32')).to(DEVICE)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=((1-y).sum()/y.sum()))
    zv = offset_logits(val)
    seed_all(2026)
    smoke = build(x.shape[1])
    opt = torch.optim.AdamW(smoke.parameters(),lr=.0005,weight_decay=.0001)
    pick = np.r_[np.flatnonzero(tr['y']==0)[:4],np.flatnonzero(tr['y']==2)[:4]]
    before = smoke[0].weight.detach().clone()
    loss = loss_fn(smoke(x[pick]).flatten(),y[pick])
    loss.backward()
    opt.step()
    assert torch.isfinite(loss) and not torch.equal(before,smoke[0].weight)
    atomic_save(smoke.state_dict(),folder/'smoke.pt')
    restored = build(x.shape[1])
    restored.load_state_dict(torch.load(folder/'smoke.pt',weights_only=True,map_location=DEVICE))
    np.testing.assert_array_equal(predict(smoke,x[pick]),predict(restored,x[pick]))

    seed_all(2026)
    head = build(x.shape[1])
    opt = torch.optim.AdamW(head.parameters(),lr=.0005,weight_decay=.0001)
    stop = EarlyStopping()
    history = []
    signature = [digest(p) for p in (folder/'train-features.json',folder/'val-features.json',
                                      Path(__file__),STUDY/'PROTOCOL.md',OFFSET/'frozen.json')]
    if (folder/'last.pt').exists():
        last = torch.load(folder/'last.pt',weights_only=True,map_location='cpu')
        if signature!=last['signature']:
            raise ValueError('A different training run already occupies this folder')
        head.load_state_dict(last['head'])
        opt.load_state_dict(last['optimizer'])
        history,stop = last['history'],EarlyStopping(**last['stopping'])
        restore_rng(last['rng'])
    for epoch in range(len(history)+1,41):
        if history and history[-1]['stopped']:
            break
        head.train()
        total = 0.
        for idx in torch.randperm(len(x)).split(256):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(head(x[idx]).flatten(),y[idx])
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss')
            loss.backward()
            opt.step()
            total += loss.item()*len(idx)
        validation = route(zv,predict(head,xv),0.).argmax(1)
        metric = float(f1_score(val['y'],validation,average='macro'))
        improved,stopped = stop.update(metric,epoch)
        if improved:
            atomic_save(dict(head=head.state_dict(),mean=mean,std=std,epoch=epoch),folder/'best.pt')
        history.append(dict(epoch=epoch,loss=total/len(y),macro_f1=metric,
                            drusen_recall=float(np.mean(validation[val['y']==2]==2)),stopped=stopped))
        atomic_save(dict(head=head.state_dict(),optimizer=opt.state_dict(),rng=rng_state(),signature=signature,
                         stopping=stop.state_dict(),history=history),folder/'last.pt')
        print('epoch',epoch,'validation macro F1',round(metric,5),flush=True)
    write_json(folder/'training.json',dict(history=history,stopping=stop.state_dict(),early_stopped=history[-1]['stopped'],
               weights=digest(folder/'best.pt'),signature=signature,device=torch.cuda.get_device_name(),seed=2026,
               positive_weight=float(loss_fn.pos_weight.item()),smoke_verified=True))


def head_margins(folder,features):
    ck = torch.load(folder/'best.pt',map_location=DEVICE,weights_only=True)
    head = build(len(ck['mean']))
    head.load_state_dict(ck['head'])
    return predict(head,(torch.from_numpy(features).to(DEVICE)-ck['mean'])/ck['std'])


def calibrate(folder):
    training = read(folder/'training.json')
    assert training['weights']==digest(folder/'best.pt')
    cal = load_features(folder,'calibration')
    groups = np.unique(cal['group'])
    fit_cut = np.isin(cal['group'],groups[::2])
    for mask in (fit_cut,~fit_cut):
        assert set(cal['y'][mask])==set(range(4))
    z = offset_logits(cal)
    policy = {}
    for name,score in [('cutoff_only',z[:,2]-z[:,0]),('specialist',head_margins(folder,cal['features']))]:
        c = cutoff(z[fit_cut],score[fit_cut],cal['y'][fit_cut])
        raw = route(z,score,c)
        t = fit_temperature(raw[~fit_cut],cal['y'][~fit_cut])
        assert t>0 and np.array_equal(raw.argmax(1),probabilities(raw,t).argmax(1))
        for role,mask in [('cutoff',fit_cut),('temperature',~fit_cut)]:
            metrics = classifier_metrics(cal['y'][mask],probabilities(raw[mask],t),NAMES)
            write_json(folder/(name+'-'+role+'.json'),metrics)
        policy[name]=dict(cutoff=c,temperature=t)
    csv_out(folder/'calibration-roles.csv',(dict(id=i,group=g,label=int(label),role='cutoff' if flag else 'temperature')
            for i,g,label,flag in zip(cal['id'],cal['group'],cal['y'],fit_cut)))
    ref = context()
    policy['start']=dict(temperature=ref['baseline']['policy']['parameters']['temperature'])
    policy['offset']=dict(temperature=ref['parameters']['temperature'],drusen_offset=ref['parameters']['offset'])
    write_json(folder/'frozen.json',dict(policies=policy,weights=training['weights'],training=digest(folder/'training.json'),
               checkpoint=ref['baseline']['sha256'],offset_artifact=digest(OFFSET/'frozen.json'),manifest=ref['manifest'],
               code=digest(Path(__file__)),extractor=digest(Path(__file__).with_name('oct_pair_features.py')),
               protocol=digest(STUDY/'PROTOCOL.md'),feature_inputs={s:digest(folder/(s+'-features.json')) for s in ('train','val','calibration')},
               calibration_roles=digest(folder/'calibration-roles.csv'),class_order=NAMES))


def score(folder,split):
    bundle = read(folder/'frozen.json')
    assert bundle['weights']==digest(folder/'best.pt') and bundle['code']==digest(Path(__file__))
    assert bundle['offset_artifact']==digest(OFFSET/'frozen.json') and bundle['protocol']==digest(STUDY/'PROTOCOL.md')
    if split=='test':
        ref = context()
        model,cfg,source = start('oct')
        assert digest(source)==bundle['checkpoint']
        extract(folder,model.eval(),cfg,split,members(load_data('oct'),split),ref)
    data = load_features(folder,split)
    z = offset_logits(data)
    policies = bundle['policies']
    raw = dict(start=data['z'],offset=z,cutoff_only=route(z,z[:,2]-z[:,0],policies['cutoff_only']['cutoff']),
               specialist=route(z,head_margins(folder,data['features']),policies['specialist']['cutoff']))
    y = data['y']
    arrays = {k:data[k] for k in ('id','group','y')}
    results = {}
    for name in ARMS:
        p = probabilities(raw[name],policies[name]['temperature'])
        np.testing.assert_allclose(p.sum(1),1.,atol=1e-12,rtol=0)
        np.testing.assert_array_equal(p.argmax(1),raw[name].argmax(1))
        results[name] = classifier_metrics(y,p,NAMES)
        results[name]['raw'] = calibration_metrics(y,probabilities(raw[name]))
        arrays[name+'_p'],arrays[name+'_z'] = p,raw[name]
    if split=='test':
        with np.load(OFFSET/'historical-cases.npz') as old:
            for k in ('id','group','y'):
                np.testing.assert_array_equal(data[k],old[k])
            for name,prev in [('start','start_p'),('offset','candidate_p')]:
                np.testing.assert_allclose(arrays[name+'_p'],old[prev],rtol=1e-6,atol=1e-6)
                np.testing.assert_array_equal(arrays[name+'_p'].argmax(1),old[prev].argmax(1))
    np.savez_compressed(folder/(split+'-scores.npz'),**arrays)
    write_json(folder/(split+'-metrics.json'),dict(arms=results,bundle=digest(folder/'frozen.json'),
               groups=len(set(data['group'])),images=len(y)))


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('run',type=Path)
    args=ap.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if not (args.run/'frozen.json').exists():
        train(args.run)
        calibrate(args.run)
    score(args.run,'val')
    score(args.run,'test')
