"""Freeze or score an explicitly identified offline bundle. Rehearsals use development images only."""
import argparse
import tempfile
import numpy as np
import torch
from common import *
from data.manifests import load_data
from research_manifest import external_rows, exclusions
from models.checkpoint import load_model
from features import extract, records
from classification import skin_arms, pairs
from evaluation.validated_metrics import classifier_metrics, calibration_metrics, probabilities, bootstrap_groups
from mri import volumes,evaluate,restore
from mri_misses import summary
from operating_points import index_lesions, describe


def rel(path):
    return path.relative_to(ROOT).as_posix()


def freeze(task):
    out=run(task)
    policy=out/'checkpoints/policy.json'
    source=ROOT/read(policy)['base'] if task=='brain' else checkpoint(task)
    assets=[source,checkpoint(task),policy,out/'protocol.md',manifest(task),ROOT/'docs/OPERATING_POINTS_V1.md']
    assets += [Path(__file__).with_name(name+'.py') for name in ('confirm','common','features','classification','mri','heads')]
    assets+=[p for p in (ROOT/'src').rglob('*.py')]
    assets += [ROOT/'scripts'/f'{name}.py' for name in ('operating_points','research_manifest','mri_misses',
               'compare_brain_context','audit_brain_thresholds','audit_melanoma_review','improve_melanoma_review','audit_melanoma_orientation')]
    if task in ('oct','pneumonia'):
        assets += [out/'checkpoints'/arm/'best.pt' for arm in ['candidate','control']]
        assets += [out/'checkpoints'/arm/'history.json' for arm in ['candidate','control']]
        assets += [out/'calibration.npz',out/'development.json']
        advanced=read(out/'development.json')['advanced']
    elif task=='brain':
        advanced=False if read(out/'development/results.json')['summaries']['ordinary']['missed']==0 else (
            read(out/'development/results.json')['summaries']['candidate']['missed']<
            read(out/'development/results.json')['summaries']['ordinary']['missed'])
        # Require each remaining endpoint too.
        m=read(out/'development/results.json')['summaries']
        advanced=advanced and m['candidate']['missed_small']<=m['ordinary']['missed_small'] and (
            m['candidate']['mean_fp_per_scan']<=1.05*m['ordinary']['mean_fp_per_scan'] and
            m['candidate']['p10_patient_dice']>=m['ordinary']['p10_patient_dice'] and m['ordinary']['small']>0)
    else:
        assets+=[ROOT/'docs/LESION_LINKAGE_AMENDMENT_V1_1.md',out/'calibration.npz']
        val=read(out/'val-metrics.json')
        t=read(out/'latency.json')['statistics']
        advanced=(val['four']['recovered']>0 and val['four']['recovered']>=.8*val['eight']['recovered']
                  and val['four']['policy']['false_reviews_per_100_nonmelanomas']<=10 and
                  all(t['four'][k]<t['eight'][k] for k in ('p50','p95')))
    assets.append(V1/({'pneumonia':'pneumonia_policy.json','skin':'skin_linked_policy.json',
                        'brain':'mri/fold_1_policy.json','oct':'OCT_REVIEW.md'}[task]))
    value=dict(task=task,source=rel(source),policy=rel(policy),advanced=bool(advanced),sha256={rel(p):digest(p) for p in assets})
    dest=out/'frozen.json'
    if dest.exists() and read(dest)!=value:
        raise ValueError('Different frozen bundle. Start a new study version.')
    write_json(dest,value)
    print(digest(dest),rel(dest),flush=True)


def verify(bundle,expected):
    if digest(bundle)!=expected:
        raise ValueError('Bundle digest mismatch')
    spec=read(bundle)
    for filename,h in spec['sha256'].items():
        if digest(ROOT/filename)!=h:
            raise ValueError('Frozen dependency changed: '+filename)
    return spec


def read_head(out,arm,wanted):
    path=out/'checkpoints'/arm/'best.pt'
    if digest(path)!=wanted:
        raise ValueError('Classifier digest mismatch')
    return torch.load(path,map_location='cpu',weights_only=True)


def segmentation(rows,spec,policy,device,dest):
    source=ROOT/spec['source']
    assert digest(source)==policy['sha256']
    model,cfg=restore(source,device)
    grid=evaluate(volumes(model,cfg,rows,device),policy['arms'],dest/'paired')
    model,cfg=load_model('brain',checkpoint('brain'),device,require_published=True)
    served=evaluate(volumes(model,cfg,rows,device),{'served':('ordinary',.5)},dest/'served')['served']
    from mri_misses import paired
    results={}
    for k,table in dict(served=served,**grid).items():
        negative=[r for r in table if not r['positive_scans']]
        results[k]=dict(**summary(table),negative_scans=len(negative),
            false_positive_scans=sum(r['fp']>0 for r in negative) if negative else None)
    results['paired_to_served']=paired(served,grid['candidate'])
    return results


def classification(task,rows,spec,policy,device,dest,*,historical=False):
    base=ROOT/spec['source']
    assert digest(base)==policy['base_sha256']
    model,cfg=load_model(task,base,device)
    full=len(rows)
    if task=='skin':
        rows=index_lesions(rows)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        path=Path(tmp)/'scores.npz'
        extract(task,rows,model,cfg,device,16 if task=='oct' else 8,path)
        with np.load(path) as raw:
            d=dict(raw)
    groups=np.array([group(task,r) if historical else r.get('participant_id') or r['group_id'] for r in rows])
    y=d['y']
    result=dict(eligible=len(rows),secondary_views=full-len(rows))
    pred={}
    extra={}
    if task=='skin':
        ordinary=d['z'].argmax(1)==4
        pred=dict(ordinary=ordinary,**{k:ordinary|(v>=policy['thresholds'][k]) for k,v in skin_arms(d,policy['temperature']).items()})
        result['arms']={k:pairs(y==4,ordinary,f,groups) for k,f in pred.items()}
        result['four_vs_eight']=pairs(y==4,pred['eight'],pred['four'],groups)
        result['four_vs_score']=pairs(y==4,pred['score'],pred['four'],groups)
        for field in ('clinic','device','skin_tone','skin_tone_method'):
            values=np.array([r.get(field) or 'missing' for r in rows])
            result[field]={v:pairs((y==4)[values==v],ordinary[values==v],pred['four'][values==v],groups[values==v]) for v in np.unique(values)}
        result['gates']=dict(recoveries=bool(sum((y==4)&pred['four'])>sum((y==4)&ordinary)) if (y==4).any() else None,
             workload=bool(pred['four'][y!=4].mean()<=.1) if (y!=4).any() else None)
    else:
        zs={'archived':d['z']}
        for arm in ['control','candidate']:
            head=read_head(run(task),arm,policy['weights'][arm])
            zs[arm]=torch.nn.functional.linear(torch.from_numpy(d['features']),head['weight'],head['bias']).numpy()
        if task=='pneumonia':
            thresholds=policy['thresholds'].copy()
            prior=read(V1/'pneumonia_policy.json')
            thresholds['archived']=dict(temperature=prior['calibration']['temperature'],threshold=prior['thresholds'][0])
            for k,z in zs.items():
                p=probabilities(z,thresholds[k]['temperature'])[:,1]
                pred[k]=p>=thresholds[k]['threshold']
                extra[k+'_score']=p
            result['arms']={k:describe(y,pred['archived'],f,groups) for k,f in pred.items()}
            site=np.array([r.get('site') or 'missing' for r in rows])
            result['by_site']={s:describe(y[site==s],pred['archived'][site==s],pred['candidate'][site==s],groups[site==s]) for s in np.unique(site)}
        else:
            for k,z in zs.items():
                raw=probabilities(z)
                t=(cfg['calibration']['temperature'] if k=='archived' else policy.get('temperature',1.) if k=='candidate' else 1.)
                p=probabilities(z,t)
                assert np.array_equal(raw.argmax(1),p.argmax(1))
                pred[k]=p.argmax(1)
                names=cfg['class_names']
                metrics=classifier_metrics(y,p,names)
                metrics['raw']=calibration_metrics(y,raw)
                metrics['row_normalized']=(np.array(metrics['confusion_matrix'])/np.maximum(np.bincount(y,minlength=4),1)[:,None]).tolist()
                for i,name in enumerate(names):
                    use=y==i
                    metrics['per_class'][name]['recall_interval']=bootstrap_groups(pred[k][use]==i,groups[use],np.mean) if use.any() else None
                    extra[k+'_p_'+name]=p[:,i]
                    extra[k+'_logit_'+name]=z[:,i]
                result[k]=metrics
            result['candidate_temperature_fitted']='temperature' in policy
            result['paired']={k:pairs(y==i,pred['archived']==i,pred['candidate']==i,groups) for i,k in enumerate(cfg['class_names'])}
            result['paired_to_control']={k:pairs(y==i,pred['control']==i,pred['candidate']==i,groups) for i,k in enumerate(cfg['class_names'])}
            m=result['candidate']
            result['gates']=dict(early_stopping=read(run(task)/'checkpoints/candidate/history.json')['status']=='validation early stopping',
                all_classes_supported=bool(np.all(np.bincount(y,minlength=4)>0)),
                recall={k:v['recall']>=.8 for k,v in m['per_class'].items()},ece=m['calibration']['ece_10_equal_width_top_label']<=.05,
                nll=m['calibration']['nll']<=m['raw']['nll'],brier=m['calibration']['brier_multiclass_sum']<=m['raw']['brier_multiclass_sum'])
    csv_out(dest/'predictions.csv',(dict(id=token(r['image_id']),cluster=token(groups[i]),label=int(y[i]),
        **{k:int(v[i]) for k,v in pred.items()},**{k:float(v[i]) for k,v in extra.items()}) for i,r in enumerate(rows)))
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('task',choices=TASKS)
    parser.add_argument('--freeze',action='store_true')
    parser.add_argument('--sha256')
    parser.add_argument('--manifest',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--rehearse',action='store_true')
    parser.add_argument('--historical',action='store_true')
    a=parser.parse_args()
    if a.freeze:
        return freeze(a.task)
    if not a.sha256 or not a.out or sum((a.manifest is not None,a.rehearse,a.historical))!=1:
        parser.error('Supply --sha256, --out and one of --manifest, --historical or --rehearse')
    bundle=run(a.task)/'frozen.json'
    spec=verify(bundle,a.sha256)
    policy=read(ROOT/spec['policy'])
    if not a.rehearse and not spec['advanced']:
        raise ValueError('Candidate failed development criteria. Confirmation closed for this version.')
    if a.rehearse:
        rows=load_data(a.task)['val']['rows']
        if a.task=='brain':
            rows=[r for r in rows if r['participant_id']==rows[0]['participant_id']]
        else:
            rows=[next(r for r in rows if r['label']==i) for i in sorted({r['label'] for r in rows})]
    elif a.historical:
        rows=load_data(a.task)['test']['rows']
    else:
        rows=external_rows(a.task,a.manifest)
        for r in rows:
            fields={'pneumonia':('site','protocol'),'skin':('clinic','device','skin_tone','skin_tone_method'),
                    'oct':('site','device','capture_id'),'brain':('scan_id','geometry_verified')}[a.task]
            if any(k not in r for k in fields):
                raise ValueError('Record missing intake fields explicitly')
            if a.task=='oct' and len({r['label'] for r in rows})!=4:
                raise ValueError('OCT confirmation requires all four reference classes')
    a.out.mkdir(parents=True,exist_ok=False)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(2)
    result=(segmentation(rows,spec,policy,device,a.out) if a.task=='brain' else classification(a.task,rows,spec,policy,device,a.out,historical=a.historical))
    verify(bundle,a.sha256)
    write_json(a.out/'result.json',dict(role='engineering rehearsal' if a.rehearse else 'historical replay' if a.historical else 'independent confirmation',
        bundle_sha256=a.sha256,policy_sha256=digest(ROOT/spec['policy']),loaded_source_sha256=digest(ROOT/spec['source']),
        loaded_head_sha256=policy.get('weights'),screening=exclusions(a.manifest) if a.manifest else None,
        cohort_sha256=digest(a.manifest) if a.manifest else digest(manifest(a.task)),results=result))

if __name__=='__main__':
    main()
