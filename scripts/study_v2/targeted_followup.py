"""Independent research challengers to the four retained operating policies."""
import argparse
import csv
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import normalize
from sklearn.svm import SVC

from common import ROOT, csv_out, digest, manifest, read, write_json
from audit_melanoma_review import choose_threshold
from balanced_eval import apply_rule, as_ids, operating
from data.manifests import load_data
from evaluate_networks import draws, interval, skin_scores
from evaluation.validated_metrics import calibration_metrics, classifier_metrics, fit_temperature, probabilities
from features import records
from finetune_networks import DEVICE, subset
from heads import cached
from improve_melanoma_review import sweep
from lr_sweep_eval import mri_threshold
from lr_sweep_train import all_logits, development, start
from mri import evaluate, volumes
from mri_misses import GRID, scan_scores, summary
from operating_points import chest_threshold
from training_size_policy import ACTIVE

STUDY = ROOT/'outputs/targeted-followup'

from models.saved_paths import study_path


def save_cases(folder, name, task, rows, start_p, candidate_p, start_flag, candidate_flag, cfg):
    ids, groups = as_ids(task,rows)
    y = np.array([r['label'] for r in rows])
    truth = y=={'pneumonia':1,'skin':4,'oct':2}[task]
    metrics = {}
    arrays = dict(id=ids,group=groups,y=y)
    for arm,p,flags in [('start',start_p,start_flag),('candidate',candidate_p,candidate_flag)]:
        metrics[arm] = classifier_metrics(y,p,cfg['class_names'])
        metrics[arm]['operating'] = operating(y,int(y[truth][0]),flags)
        arrays.update({arm+'_p':p,arm+'_flags':flags})
    np.savez_compressed(folder/(name+'-cases.npz'),**arrays)
    a,b = start_p.argmax(1),candidate_p.argmax(1)
    diff = candidate_flag.astype(int)-start_flag.astype(int)
    pairs = dict(recovered=int(sum(truth&(diff==1))),lost=int(sum(truth&(diff==-1))),
                 new_false=int(sum(~truth&(diff==1))),cleared_false=int(sum(~truth&(diff==-1))),
                 ordinary_corrected=int(sum((a!=y)&(b==y))),ordinary_regressed=int(sum((a==y)&(b!=y))))
    samples = list(draws(groups))
    correct = (b==y).astype(int)-(a==y).astype(int)
    changes = {}
    for key,fn in [('sensitivity',lambda i:diff[i][truth[i]].mean()),('specificity',lambda i:-diff[i][~truth[i]].mean()),
                   ('accuracy',lambda i:correct[i].mean())]:
        changes[key] = dict(delta=fn(np.arange(len(y))),paired95=interval([fn(i) for i in samples]))
    return dict(arms=metrics,case_changes=pairs,changes=changes,units=len(y),groups=len(set(groups)))


def freeze(folder, provenance, params):
    path = folder/'frozen.json'
    write_json(path,dict(**provenance,parameters=params))
    return digest(path)


def pct_recall(y, pred, c):
    return float(np.mean(pred[y==c]==c))


def oct_study(folder,data,model,cfg,policy,parts,provenance):
    def raw(part):
        return all_logits('oct',{'start':model},part,cfg)['start'][:,0].astype(float)

    def adjusted(z,offset):
        v = z.copy()
        v[:,2] += offset
        return v

    val,cal = parts
    y = np.asarray(val['labels'])
    zval = raw(val)
    initial_f1 = f1_score(y,zval.argmax(1),average='macro')
    scores = []
    for offset in (.5,1.,2.,3.,4.):
        pred = adjusted(zval,offset).argmax(1)
        f1 = f1_score(y,pred,average='macro')
        recall = [pct_recall(y,pred,c) for c in range(4)]
        feasible = min(recall[c] for c in (0,1,3))>=.8 and f1>=initial_f1-.005
        scores.append(dict(offset=offset,macro_f1=f1,recall=recall,feasible=bool(feasible)))
    winner = max(scores,key=lambda s:(s['feasible'],s['recall'][2] if s['feasible'] else s['macro_f1'],s['macro_f1'],-s['offset']))
    offset = winner['offset']
    calz = adjusted(raw(cal),offset)
    temp = fit_temperature(calz,cal['labels'])
    lock = freeze(folder,provenance,dict(offset=offset,temperature=temp,validation=scores,
                                        baseline_validation_f1=initial_f1,development_safeguard=winner['feasible']))
    for name,part,z in [('validation',val,zval),('historical',subset(records('oct',data,'test'),'oct'),None)]:
        if z is None:
            z = raw(part)
        a = probabilities(z,policy['temperature'])
        zz = adjusted(z,offset)
        b = probabilities(zz,temp)
        np.testing.assert_array_equal(b.argmax(1),zz.argmax(1))
        result = save_cases(folder,name,'oct',part['rows'],a,b,a.argmax(1)==2,b.argmax(1)==2,cfg)
        result.update(frozen=lock,candidate_raw=calibration_metrics(part['labels'],probabilities(zz)))
        write_json(folder/(name+'.json'),result)


def chest_study(folder,data,model,cfg,policy,parts,provenance):
    def aligned(split):
        d = cached('pneumonia',split)
        ids,groups = as_ids('pneumonia',records('pneumonia',data,split))
        np.testing.assert_array_equal(d['id'],ids)
        np.testing.assert_array_equal(d['group'],groups)
        np.testing.assert_array_equal(d['y'],data[split]['labels'])
        return d

    tr,val,cal = [aligned(s) for s in ('train','val','calibration')]
    train_x = normalize(tr['features'])
    scale = np.sqrt(np.mean(np.square(tr['z'].astype(float))))
    def scores(d,head,svm_scale):
        return (.5*(d['z'].ravel()/scale + head.decision_function(normalize(d['features']))/svm_scale))[:,None]
    def matched(y,z):
        s = z.ravel()
        return float((s[y==0]<chest_threshold(y,s)).mean())
    trials = []
    best = None
    for c in (.1,1.,10.):
        head = SVC(C=c,gamma='scale',class_weight='balanced').fit(train_x,tr['y'])
        rms = np.sqrt(np.mean(head.decision_function(train_x)**2))
        zv = scores(val,head,rms)
        key = (matched(val['y'],zv),roc_auc_score(val['y'],zv.ravel()),-c)
        trials.append(dict(C=c,specificity=key[0],auc=key[1]))
        if best is None or key>best[0]:
            best = key,head,rms
    key,head,rms = best
    head_path = folder/'rbf.joblib'
    joblib.dump(head,head_path)
    z = scores(cal,head,rms)
    temp = fit_temperature(z,cal['y'])
    t = chest_threshold(cal['y'],probabilities(z,temp)[:,1])
    lock = freeze(folder,provenance,dict(C=head.C,head=digest(head_path),svm_rms=rms,logit_rms=scale,
          threshold=t,temperature=temp,validation=trials,baseline_matched=matched(val['y'],val['z']),
          train_units=len(tr['y']),train_groups=len(set(tr['group']))))
    head = joblib.load(head_path)
    for name,split,d in [('validation','val',val),('historical','test',None)]:
        if d is None:
            d = aligned(split)
        a = probabilities(d['z'],policy['temperature'])
        b = probabilities(scores(d,head,rms),temp)
        result = save_cases(folder,name,'pneumonia',records('pneumonia',data,split),a,b,
                            a[:,1]>=policy['threshold'],b[:,1]>=t,cfg)
        write_json(folder/(name+'.json'),dict(result,frozen=lock))


def skin_study(folder,data,model,cfg,policy,parts,provenance):
    path = ROOT/'data/raw/skin_lesion/HAM10000_metadata.csv'
    with path.open(encoding='utf-8-sig',newline='') as f:
        meta = {r['image_id']:r for r in csv.DictReader(f)}
    train = records('skin',data,'train')
    ages = [float(meta[r['image_id']]['age']) for r in train if meta[r['image_id']]['age']]
    median = float(np.median(ages))
    sites = sorted({meta[r['image_id']]['localization'] for r in train}-{'','unknown'})
    def x(rows):
        values = []
        missing_age = missing_site = 0
        for row in rows:
            m = meta[row['image_id']]
            age,site = m['age'],m['localization']
            missing_age += int(not age)
            missing_site += int(site not in sites)
            values.append([(float(age) if age else median)/10,int(not age),*[int(site==s) for s in sites]])
        return np.array(values),dict(missing_age=missing_age,unknown_site=missing_site)
    tx,missing = x(train)
    head = LogisticRegression(C=1.,max_iter=1000).fit(tx,[r['label']==4 for r in train])
    center = float(head.decision_function(tx).mean())
    def prepare(part):
        z = all_logits('skin',{'start':model},part,cfg)['start']
        p,flag = apply_rule('skin',z,policy,z[:,0].argmax(1)==4)
        base_score = logit(np.clip(skin_scores(z,policy['temperature']),1e-12,1-1e-12))
        features,nmissing = x(part['rows'])
        return p,flag,base_score,head.decision_function(features)-center,nmissing
    def fit_rule(part,v,weight):
        p,_,base,risk,_ = v
        return choose_threshold(sweep(np.array(part['labels']),p.argmax(1),base+weight*risk,4),10)
    val,cal = parts
    vv = prepare(val)
    choices = [(w,fit_rule(val,vv,w)) for w in (.25,.5,1.)]
    w,_ = max(choices,key=lambda pair:(pair[1]['melanomas_flagged'],-pair[1]['false_flags'],-pair[0]))
    rule = fit_rule(cal,prepare(cal),w)
    t = rule['threshold']
    lock = freeze(folder,provenance,dict(weight=w,threshold=t,rotation_degrees=[0,90,180,270],
          validation=choices,age_median=median,sites=sites,coef=head.coef_.tolist(),intercept=head.intercept_.tolist(),
          center=center,metadata_sha256=digest(path),train_missing=missing,train_lesions=len(train),calibration_rule=rule))
    for name,part,v in [('validation',val,vv),('historical',subset(records('skin',data,'test'),'skin'),None)]:
        p,flag,base,risk,missing = v if v is not None else prepare(part)
        candidate = (p.argmax(1)==4)|(base+w*risk>=t)
        result = save_cases(folder,name,'skin',part['rows'],p,p,flag,candidate,cfg)
        assert result['groups']==result['units'] and np.all(candidate[p.argmax(1)==4])
        write_json(folder/(name+'.json'),dict(result,frozen=lock,metadata_missing=missing))


class MirrorAverage(torch.nn.Module):
    def __init__(self,model):
        super().__init__()
        self.model = model

    def forward(self,x):
        return .5*(self.model(x)+self.model(x.flip([-1])).flip([-1]))


def brain_study(folder,data,model,cfg,policy,parts,provenance):
    val,cal = parts
    mirror = MirrorAverage(model).eval()
    grids = {arm:{t:summary(rows) for t,rows in scan_scores(m,cfg,cal,DEVICE,GRID).items()}
             for arm,m in [('start',model),('candidate',mirror)]}
    base = grids['start'][.5]
    thresholds = {arm:mri_threshold(grid,base) for arm,grid in grids.items()}
    # The intervention itself has no tuning parameter. Document fixed-threshold validation before replay.
    fixed = {k:summary(scan_scores(m,cfg,val,DEVICE,[.5])[.5]) for k,m in [('start',model),('candidate',mirror)]}
    lock = freeze(folder,provenance,dict(transform='horizontal flip, invert output, equal logit average',
                  thresholds=thresholds,grids=grids,validation_at_half=fixed))
    for name,part in [('validation',val),('historical',data['test'])]:
        scans = {}
        for arm,m in [('start',model),('candidate',mirror)]:
            rules = ({'start':('ordinary',policy['threshold']),'threshold_only':('ordinary',thresholds['start'])}
                     if arm=='start' else {'candidate':('ordinary',thresholds[arm]),'mirror_at_half':('ordinary',.5)})
            scans.update(evaluate(volumes(m,cfg,part['rows'],DEVICE),rules,folder/name/arm))
        a,b = scans['start'],scans['candidate']
        assert [(r['patient'],r['scan']) for r in a]==[(r['patient'],r['scan']) for r in b]
        ids = [r['patient'] for r in a]
        assert len(ids)==len(set(ids))
        da,db = [np.array([2*r['intersection']/r['denominator'] for r in rr]) for rr in (a,b)]
        change = {}
        samples = list(draws(ids))
        for metric,fn in [('mean_Dice',lambda i:(db-da)[i].mean()),
                          ('p10_Dice',lambda i:np.quantile(db[i],.1)-np.quantile(da[i],.1))]:
            change[metric] = dict(delta=fn(np.arange(len(ids))),paired95=interval([fn(i) for i in samples]))
        write_json(folder/(name+'.json'),dict(arms={k:summary(r) for k,r in scans.items()},changes=change,frozen=lock,
                   improved_patients=int(sum(db>da)),worsened_patients=int(sum(db<da))))


def run_task(task,dest):
    folder = dest/task
    folder.mkdir(parents=True,exist_ok=False)
    entry = read(ACTIVE)['tasks'][task]
    ck = entry['effective']
    model,cfg,source = start(task)
    if source!=study_path(ROOT, ck['checkpoint']) or digest(source)!=ck['sha256'] or ck['arm']!='start':
        raise ValueError('The active baseline changed. Version the protocol before comparing.')
    pol = ck['policy']
    if digest(ROOT/pol['artifact'])!=pol['sha256']:
        raise ValueError('Changed starting policy')
    data = load_data(task)
    val,cal = development(task,data)
    for split,rows in [('train',records(task,data,'train')),('validation',val['rows']),('calibration',cal['rows'])]:
        ids,groups = as_ids(task,rows)
        csv_out(folder/(split+'-membership.csv'),(dict(id=i,group=g,label=r['label']) for i,g,r in zip(ids,groups,rows)))
    provenance = dict(script=digest(Path(__file__)),protocol=digest(STUDY/'PROTOCOL.md'),baseline=ck,
                      decisions=digest(ACTIVE),manifest=digest(manifest(task)),seed=2026,
                      memberships={k:digest(folder/(k+'-membership.csv')) for k in ('train','validation','calibration')})
    experiment = dict(brain=brain_study,skin=skin_study,pneumonia=chest_study,oct=oct_study)[task]
    experiment(folder,data,model,cfg,pol['parameters'],(val,cal),provenance)
    print(task,'finished',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('tasks',nargs='+',choices=['brain','skin','pneumonia','oct'])
    parser.add_argument('--run',type=Path,required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    for task in args.tasks:
        run_task(task,args.run)
