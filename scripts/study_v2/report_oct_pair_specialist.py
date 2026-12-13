"""Report absolute gates and paired changes for the frozen OCT specialist."""
import argparse
from pathlib import Path

import numpy as np
from oct_pair_specialist import ARMS, NAMES, OFFSET, STUDY
from common import csv_out, digest, read, write_json
from evaluate_networks import draws, interval, table
from training_size_policy import ACTIVE


def measures(y,p):
    cls = p.argmax(1)
    matrix = np.bincount(4*y+cls,minlength=16).reshape(4,4)
    hit = np.diag(matrix)
    recall = hit/matrix.sum(1)
    precision = np.divide(hit,matrix.sum(0),out=np.zeros(4),where=matrix.sum(0)>0)
    conf = p.max(1)
    bins = np.searchsorted(np.arange(1,10)/10,conf,side='right')
    err = np.bincount(bins,weights=conf-(cls==y))
    metrics = dict(accuracy=float((cls==y).mean()),macro_F1=float(np.mean(2*hit/(matrix.sum(0)+matrix.sum(1)))),
                   ECE=abs(err).sum()/len(y),NLL=-np.log(np.clip(p[np.arange(len(y)),y],1e-12,1)).mean(),
                   Brier=np.square(p-np.eye(4)[y]).sum(1).mean())
    for c,name in enumerate(NAMES):
        metrics[name+'_recall'],metrics[name+'_precision'] = recall[c],precision[c]
    return metrics


def report(folder):
    bundle = read(folder/'frozen.json')
    test = read(folder/'test-metrics.json')
    training = read(folder/'training.json')
    assert test['bundle']==digest(folder/'frozen.json') and bundle['training']==digest(folder/'training.json')
    assert bundle['weights']==digest(folder/'best.pt') and bundle['protocol']==digest(STUDY/'PROTOCOL.md')
    assert digest(ACTIVE)==read(OFFSET/'frozen.json')['decisions']
    with np.load(folder/'test-scores.npz') as d:
        y,g = d['y'],d['group']
        probs = {k:d[k+'_p'] for k in ARMS}
    samples = list(draws(g))
    values = {k:measures(y,p) for k,p in probs.items()}
    bootstrap = {k:[measures(y[i],p[i]) for i in samples] for k,p in probs.items()}
    absolute = []
    for k in ARMS:
        saved = test['arms'][k]
        for key,other in [('ECE',saved['calibration']['ece_10_equal_width_top_label']),('macro_F1',saved['f1']),
                          ('Brier',saved['calibration']['brier_multiclass_sum']),('DRUSEN_recall',saved['per_class']['DRUSEN']['recall'])]:
            np.testing.assert_allclose(values[k][key],other,atol=1e-12,rtol=0)
        for name,v in values[k].items():
            lo,hi = interval([r[name] for r in bootstrap[k]])
            absolute.append(dict(arm=k,metric=name,value=v,lower95=lo,upper95=hi))
    csv_out(folder/'absolute-metrics.csv',absolute)
    paired, transitions = [],[]
    b = probs['specialist'].argmax(1)
    for ref in ('start','offset','cutoff_only'):
        a = probs[ref].argmax(1)
        for key,value in values['specialist'].items():
            lo,hi = interval([n[key]-o[key] for o,n in zip(bootstrap[ref],bootstrap['specialist'])])
            paired.append(dict(reference=ref,metric=key,delta=value-values[ref][key],lower95=lo,upper95=hi))
        for c,name in enumerate(NAMES):
            pos = y==c
            transitions.append(dict(reference=ref,reference_class=name,support=int(pos.sum()),
                recovered=int(sum(pos&(a!=c)&(b==c))),lost=int(sum(pos&(a==c)&(b!=c))),
                false_calls_cleared=int(sum(~pos&(a==c)&(b!=c))),new_false_calls=int(sum(~pos&(a!=c)&(b==c)))))
    csv_out(folder/'paired-differences.csv',paired)
    csv_out(folder/'paired-cases-counts.csv',transitions)
    v = values['specialist']
    s = test['arms']['specialist']
    raw = s['raw']
    gates = {k:dict(DRUSEN_at_least_80=bool(m['DRUSEN_recall']>=.8),ECE_under_5=bool(m['ECE']<.05),
                    joint_pass=bool(m['DRUSEN_recall']>=.8 and m['ECE']<.05)) for k,m in values.items()}
    extra = dict(all_four_recalls_at_least_80=bool(all(v[c+'_recall']>=.8 for c in NAMES)),
                 validation_early_stopping=training['early_stopped'],NLL_no_worse_than_raw=bool(v['NLL']<=raw['nll']),
                 Brier_no_worse_than_raw=bool(v['Brier']<=raw['brier_multiclass_sum']),independent_confirmation=False)
    write_json(folder/'decision.json',dict(cohort='single-seed historical replay',images=len(y),proxy_groups=len(set(g)),
               gates=gates,specialist_additional_checks=extra,status='withheld',bundle=digest(folder/'frozen.json')))
    lines = ['# OCT pairwise specialist','',
        f"Historical replay used {len(y)} images in {len(set(g))} filename-derived groups. The trained specialist "
        +('met' if gates['specialist']['joint_pass'] else 'missed')+' the joint point-estimate target. OCT remains withheld.','',
        '| Historical metric | Starting model | Offset rule | Cutoff only | Trained specialist |',
        '|---|---:|---:|---:|---:|']
    for key in values['specialist']:
        def fmt(k):
            x = values[k][key]
            return f'{x:.4f}' if key in ('Brier','NLL') else f'{100*x:.2f}%'
        lines.append('| '+' | '.join([key,*[fmt(k) for k in ARMS]])+' |')
    lines += ['','| Confusion count | Starting model | Offset rule | Cutoff only | Trained specialist |','|---|---:|---:|---:|---:|']
    for i,j in ((2,2),(2,0),(0,2),(2,3),(3,2),(0,0)):
        lines.append('| '+' | '.join([NAMES[i]+' → '+NAMES[j],*[str(test['arms'][k]['confusion_matrix'][i][j]) for k in ARMS]])+' |')
    lines += ['','| Role | Images | Filename groups | CNV | DME | DRUSEN | NORMAL |','|---|---:|---:|---:|---:|---:|---:|']
    for role in ('train','val','cutoff','temperature','test'):
        if role in ('cutoff','temperature'):
            rows = [r for r in table(folder/'calibration-roles.csv') if r['role']==role]
            n,ng = len(rows),len({r['group'] for r in rows})
            classes = np.bincount([int(r['label']) for r in rows],minlength=4)
        else:
            meta = read(folder/(role+'-features.json'))['stamp']
            n,ng,classes = meta['units'],meta['groups'],meta['classes']
        lines.append('| '+' | '.join(map(str,[role,n,ng,*classes]))+' |')
    lines += ['',f"The head was selected at epoch {training['stopping']['best_epoch']} of {len(training['history'])}. "
              f"The candidate's own temperature fit changed ECE from {100*raw['ece_10_equal_width_top_label']:.2f}% to {100*v['ECE']:.2f}%, "
              f"NLL from {raw['nll']:.4f} to {v['NLL']:.4f} and summed Brier from {raw['brier_multiclass_sum']:.4f} to {v['Brier']:.4f}.",
              '', 'The cutoff-only control uses the same calibration groups and CNV recall constraint as the trained head. The starting model and offset rule keep their frozen policies. Historical outcomes informed the hypothesis. The 50 previously flagged cross-split similarity pairs remain unresolved.','',
              '[Absolute intervals](absolute-metrics.csv) · [Paired differences](paired-differences.csv) · [Corrections and regressions](paired-cases-counts.csv) · [Reliability bins and confusion matrices](test-metrics.json)','',
              '## Reproduction','','Run from the repository root with a new study directory.','',
              '```powershell','python scripts/study_v2/oct_pair_features.py outputs/oct-pair-specialist/reproduction-01',
              'python scripts/study_v2/oct_pair_specialist.py outputs/oct-pair-specialist/reproduction-01',
              'python scripts/study_v2/report_oct_pair_specialist.py outputs/oct-pair-specialist/reproduction-01','```','']
    (folder/'RESULTS.md').write_text('\n'.join(lines),encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    report(parser.parse_args().run)
