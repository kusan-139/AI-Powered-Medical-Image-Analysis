"""Compare frozen follow-up policies on paired cases and verify the starting replay."""
import argparse
from pathlib import Path

import numpy as np

from common import ROOT, csv_out, digest, read, write_json
from evaluate_networks import table, draws, interval
from training_size_policy import ACTIVE


def metrics(task,v):
    if task=='brain':
        return {k:v[k] for k in ('mean_patient_dice','p10_patient_dice','missed','missed_small','empty_positive',
                                  'nonempty_no_overlap','negative_fp','mean_fp_per_scan')}
    op = v['operating']
    out = {k:op[k] for k in ('tp','fn','tn','fp','sensitivity','specificity','false_per_100_negative')}
    out['reviews_per_100' if task=='skin' else 'positive_calls_per_100'] = op['reviews_per_100']
    out.update(accuracy=v['accuracy'],macro_f1=v['f1'],auroc=v['auc_roc'])
    out.update({k:v['calibration'][k] for k in ('ece_10_equal_width_top_label','nll','brier_multiclass_sum')})
    if task=='oct':
        out.update({name+'_recall':values['recall'] for name,values in v['per_class'].items()})
        out.update(DRUSEN_to_CNV=v['confusion_matrix'][2][0],CNV_to_DRUSEN=v['confusion_matrix'][0][2],
                   DRUSEN_to_NORMAL=v['confusion_matrix'][2][3],DRUSEN_precision=v['per_class']['DRUSEN']['precision'])
    return out


def gate(task,params,val,h):
    a,b = h['arms']['start'],h['arms']['candidate']
    va,vb = val['arms']['start'],val['arms']['candidate']
    if task=='brain':
        return dict(reduce_component_misses=b['missed']<a['missed'] if a['missed'] else None,
                    preserve_all_detected_components=b['missed']<=a['missed'],
                    no_extra_small_misses=b['missed_small']<=a['missed_small'],
                    lower_tail_safeguard=b['p10_patient_dice']>=a['p10_patient_dice'],
                    mean_FP_cap=b['mean_fp_per_scan']<=1.05*a['mean_fp_per_scan'])
    if task=='skin':
        return dict(development_recovery=vb['operating']['tp']>va['operating']['tp'],
                    development_budget=vb['operating']['false_per_100_negative']<=10,
                    replay_recovery=b['operating']['tp']>a['operating']['tp'],
                    replay_budget=b['operating']['false_per_100_negative']<=10)
    if task=='pneumonia':
        selected = next(r for r in params['validation'] if r['C']==params['C'])
        return dict(matched_development_specificity=selected['specificity']>params['baseline_matched'],
                    replay_sensitivity=b['operating']['sensitivity']>=.98,
                    replay_specificity=b['operating']['specificity']>a['operating']['specificity'])
    return dict(development_safeguard=params['development_safeguard'],
                improved_DRUSEN=b['operating']['tp']>a['operating']['tp'],
                **{k+'_recall':r['support']>0 and r['recall']>=.8 for k,r in b['per_class'].items()},
                ECE=b['calibration']['ece_10_equal_width_top_label']<=.05,
                **{k:b['calibration'][k]<=h['candidate_raw'][k] for k in ('nll','brier_multiclass_sum')},
                documented_validation_early_stopping=False)


def report(folder):
    prior = ROOT/read(ACTIVE)['run']
    rows,decisions = [],{}
    lines = ['# Four targeted follow-up experiments','',
             'Single-seed historical replay. Validation selected each rule independently. Separate calibration groups set its operating policy. Positive paired differences below mean the candidate measured higher.','']
    for task in ('brain','skin','pneumonia','oct'):
        p = folder/task
        frozen,val,hist = (read(p/(k+'.json')) for k in ('frozen','validation','historical'))
        assert hist['frozen']==val['frozen']==digest(p/'frozen.json')
        assert frozen['decisions']==digest(ACTIVE) and digest(ROOT/frozen['baseline']['checkpoint'])==frozen['baseline']['sha256']
        assert frozen['script']==digest(Path(__file__).with_name('targeted_followup.py'))
        baseline = read(prior/task/'historical.json')['arms']['start']
        for k,v in metrics(task,baseline).items():
            np.testing.assert_allclose(metrics(task,hist['arms']['start'])[k],v,atol=1e-6,rtol=0)
        if task=='brain':
            def indexed(path,arm):
                return {r['id']:r for r in table(path/'slices.csv') if r['arm']==arm}
            old = indexed(prior/task/'historical/start','start')
            a = indexed(p/'historical/start','start')
            b = indexed(p/'historical/candidate','candidate')
            assert old.keys()==a.keys()==b.keys()
            assert all(all(a[i][k]==old[i][k] for k in ('patient','scan','index','target','pred','overlap','fp')) for i in a)
            recovered = sum(int(r['target'])>0 and int(r['pred'])==0 and int(b[i]['pred'])>0 for i,r in a.items())
            lost = sum(int(r['target'])>0 and int(r['pred'])>0 and int(b[i]['pred'])==0 for i,r in a.items())
            movement = dict(patients_improved=hist['improved_patients'],patients_worsened=hist['worsened_patients'],
                            empty_slices_recovered=recovered,new_empty_slices=lost)
            scans = {k:read(p/'historical'/k/'results.json')['scans'][k] for k in ('start','candidate')}
            groups = [r['patient'] for r in scans['start']]
            assert groups==[r['patient'] for r in scans['candidate']]
            fp = np.array([b['fp']-a['fp'] for a,b in zip(scans['start'],scans['candidate'])])
            fp_ci = interval([fp[i].mean() for i in draws(groups)])
        else:
            with np.load(p/'historical-cases.npz') as new,np.load(prior/task/'historical-cases.npz') as old:
                for k in ('id','group','y','start_flags'):
                    np.testing.assert_array_equal(new[k],old[k])
                np.testing.assert_allclose(new['start_p'],old['start_p'],atol=1e-6,rtol=1e-6)
            movement = hist['case_changes']
            if task=='oct':
                with np.load(p/'historical-cases.npz') as z:
                    y,g,a,b = (z[k] for k in ('y','group','start_p','candidate_p'))
                def calibration_error(p,y):
                    confidence = p.max(1)
                    bins = np.searchsorted(np.arange(1,10)/10,confidence,side='right')
                    return np.abs(np.bincount(bins,weights=confidence-(p.argmax(1)==y))).sum()/len(y)
                delta = calibration_error(b,y)-calibration_error(a,y)
                hist['changes']['ECE'] = dict(delta=delta,paired95=interval([
                    calibration_error(b[i],y[i])-calibration_error(a[i],y[i]) for i in draws(g)]))
        checks = gate(task,frozen['parameters'],val,hist)
        decisions[task] = dict(checks=checks,paired_changes=hist['changes'],case_changes=movement,checkpoint_verified=True,
                               cohort='historical replay',independent_confirmation=False)
        if task=='brain':
            decisions[task]['FP_pixels_per_scan_change'] = dict(delta=float(fp.mean()),paired95=fp_ci)
        title = dict(brain='Brain MRI — aligned mirror ensemble',skin='HAM10000 — age and site in four-rotation review',
                     pneumonia='Chest X-rays — RBF SVM and original logit',oct='Retinal OCT — DRUSEN offset and temperature')
        lines += ['## '+title[task],'','| Historical metric | Starting policy | Candidate | Difference |','|---|---:|---:|---:|']
        for split,results in [('validation',val),('historical',hist)]:
            a,b = [metrics(task,results['arms'][arm]) for arm in ('start','candidate')]
            for k,v in a.items():
                rows.append(dict(task=task,split=split,metric=k,start=v,candidate=b[k],difference=b[k]-v))
                if split=='historical':
                    lines.append(f'| {k} | {v:.5g} | {b[k]:.5g} | {b[k]-v:+.5g} |')
        lines += ['', 'Paired changes with 95% cluster bootstrap intervals','']
        for key,item in hist['changes'].items():
            lo,hi = item['paired95']
            lines.append(f"- {key}: {item['delta']*100:+.2f} percentage points ({lo*100:+.2f} to {hi*100:+.2f})")
        lines += ['','Criteria and case counts','']
        lines.extend(f"- {k}: {v}" for k,v in movement.items())
        lines.extend(f"- {k}: "+('unmeasurable (zero baseline misses)' if v is None else 'passed' if v else 'failed') for k,v in checks.items())
        lines += ['']
        if task=='oct':
            lines += ['| Candidate calibration metric | Before temperature | After temperature |','|---|---:|---:|']
            for k in ('ece_10_equal_width_top_label','nll','brier_multiclass_sum'):
                lines.append(f"| {k} | {hist['candidate_raw'][k]:.5f} | {hist['arms']['candidate']['calibration'][k]:.5f} |")
            lines += ['']
    lines += ['## Reproduction','','Run from the project root with a new output directory.','',
              '```powershell','python scripts/study_v2/targeted_followup.py brain skin pneumonia oct --run outputs/targeted-followup/reproduction-01',
              'python scripts/study_v2/report_targeted_followup.py outputs/targeted-followup/reproduction-01','```','']
    csv_out(folder/'metrics.csv',rows)
    write_json(folder/'decisions.json',decisions)
    (folder/'RESULTS.md').write_text('\n'.join(lines),encoding='utf8')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    report(parser.parse_args().run)
