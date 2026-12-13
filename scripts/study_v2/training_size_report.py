"""Paired replay measurements for the training-size intervention."""
import numpy as np
from training_size import ARMS, OUT, PRIOR, TASKS
from common import ROOT, csv_out, digest, read
from evaluate_networks import draws, interval, table

NAMES = dict(brain='Brain MRI',skin='Skin lesions',pneumonia='Chest X-rays',oct='Retinal OCT')
LABEL = dict(start='Starting model',n1024='1,024',r70='70/30',r80='80/20')


def show_table(header, rows):
    return ['| '+' | '.join(map(str,r))+' |' for r in [header,['---']*len(header),*rows]]+['']


def pct(value):
    return f'{value*100:.2f}%'


def pair_statistics(task, folder, reference, candidate):
    if task=='brain':
        def scans(arm):
            return sorted(read(folder/'historical'/arm/'results.json')['scans'][arm],key=lambda r:r['patient'])
        a,b = scans(reference),scans(candidate)
        groups = [r['patient'] for r in a]
        assert len(set(groups))==len(groups) and groups==[r['patient'] for r in b]
        da,db = [np.array([2*r['intersection']/r['denominator'] for r in rr]) for rr in (a,b)]
        fp = np.array([y['fp']-x['fp'] for x,y in zip(a,b)])
        def metrics(i):
            return dict(mean_Dice_pp=100*(db-da)[i].mean(),
                        p10_Dice_pp=100*(np.quantile(db[i],.1)-np.quantile(da[i],.1)),FP_pixels_per_scan=fp[i].mean())
        ca, cb = [table(folder/'historical'/arm/'components.csv') for arm in (reference,candidate)]
        assert [(r['scan'],r['component']) for r in ca]==[(r['scan'],r['component']) for r in cb]
        old,new = [np.array([int(r['overlap'])>0 for r in rows]) for rows in (ca,cb)]
        changes = dict(patients_improved=int(sum(db>da)),patients_worsened=int(sum(db<da)),
                       components_recovered=int(sum(~old&new)),components_lost=int(sum(old&~new)))
    else:
        with np.load(folder/'historical-cases.npz') as z:
            y,groups = z['y'],z['group']
            a,b = [z[arm+'_p'] for arm in (reference,candidate)]
            old,new = [z[arm+'_flags'] for arm in (reference,candidate)]
        ca,cb = a.argmax(1),b.argmax(1)
        positive = y==dict(oct=2,skin=4,pneumonia=1)[task]
        flag = new.astype(int)-old.astype(int)
        correct = (cb==y).astype(int)-(ca==y).astype(int)
        def ece(p,idx):
            q = p[idx]
            score = q.max(1)
            bins = np.searchsorted(np.arange(1,10)/10,score,side='right')
            return abs(np.bincount(bins,weights=score-(q.argmax(1)==y[idx]))).sum()/len(idx)
        def metrics(i):
            pos = positive[i]
            return dict(sensitivity_pp=100*flag[i][pos].mean(),specificity_pp=-100*flag[i][~pos].mean(),
                        accuracy_pp=100*correct[i].mean(),ECE_pp=100*(ece(b,i)-ece(a,i)))
        changes = dict(positives_recovered=int(sum(positive&(flag==1))),positives_lost=int(sum(positive&(flag==-1))),
                       false_calls_cleared=int(sum(~positive&(flag==-1))),new_false_calls=int(sum(~positive&(flag==1))),
                       ordinary_corrected=int(sum(correct==1)),ordinary_regressed=int(sum(correct==-1)))
    point = metrics(np.arange(len(groups)))
    resamples = [metrics(i) for i in draws(groups)]
    records = []
    for name,value in point.items():
        lo,hi = interval([r[name] for r in resamples])
        records.append(dict(task=task,reference=reference,candidate=candidate,metric=name,difference=value,
                            lower95=lo,upper95=hi,clusters=len(set(groups))))
    return records,dict(task=task,reference=reference,candidate=candidate,**changes)


def performance(task, v):
    if task=='brain':
        return ['Mean Dice','P10 Dice','Missed components','Empty positive slices','FP px/scan'],[
            pct(v['mean_patient_dice']),pct(v['p10_patient_dice']),v['missed'],v['empty_positive'],f"{v['mean_fp_per_scan']:.1f}"]
    if task=='oct':
        return ['Accuracy','Macro F1','CNV recall','DME recall','DRUSEN recall','NORMAL recall','ECE','NLL','Brier'],[
            pct(v['accuracy']),pct(v['f1']),*[pct(v['per_class'][c]['recall']) for c in v['class_names']],
            pct(v['calibration']['ece_10_equal_width_top_label']),f"{v['calibration']['nll']:.4f}",f"{v['calibration']['brier_multiclass_sum']:.4f}"]
    op = v['operating']
    return ['TP','FN','TN','FP','Sensitivity','Specificity','All flags/100','False flags/100 negatives','Ordinary accuracy','Ordinary macro F1'],[
        *[op[k] for k in ('tp','fn','tn','fp')],pct(op['sensitivity']),pct(op['specificity']),
        f"{op['reviews_per_100']:.2f}",f"{op['false_per_100_negative']:.2f}",pct(v['accuracy']),pct(v['f1'])]


def decisions(task, arm, selection, hist):
    start, new = hist['start'], hist[arm]
    items = []

    def add(name, baseline, candidate, rule, passed, reason, source='historical.json'):
        items.append(dict(task=task,arm=arm,criterion=name,reference=baseline,candidate=candidate,required=rule,
                          outcome='unmeasurable' if passed is None else 'passed' if passed else 'failed',
                          reason=reason if not passed else '',artifact=f'{task}/{source}'))
    if task=='brain':
        for key in ('missed','missed_small'):
            add(key,start[key],new[key],'no increase',new[key]<=start[key],'additional complete miss')
        add('strict miss reduction',start['missed'],new['missed'],'fewer',
            new['missed']<start['missed'] if start['missed'] else None,'zero starting misses')
        for key in ('mean_patient_dice','p10_patient_dice'):
            add(key,start[key],new[key],'at least starting value',new[key]>=start[key],'lower patient Dice')
        cap = 1.05*start['mean_fp_per_scan']
        add('mean FP pixels per scan',start['mean_fp_per_scan'],new['mean_fp_per_scan'],cap,new['mean_fp_per_scan']<=cap,'exceeds cap')
    elif task=='skin':
        a,b = start['operating'],new['operating']
        add('melanomas reviewed',a['tp'],b['tp'],'strictly more',b['tp']>a['tp'],'no additional net recovery')
        key = 'false_per_100_negative'
        add('false reviews per 100 non-melanomas',a[key],b[key],'at most 10',b[key]<=10,'budget exceeded')
    elif task=='pneumonia':
        a,b = start['operating'],new['operating']
        old = selection['validation_start']['specificity']
        cand = selection['trials'][arm]['validation']['specificity']
        add('matched validation specificity',old,cand,'strictly higher',cand>old,'no validation improvement','selection.json')
        add('sensitivity',a['sensitivity'],b['sensitivity'],'at least 0.98',b['sensitivity']>=.98,'below sensitivity floor')
        add('specificity',a['specificity'],b['specificity'],'strictly higher',b['specificity']>a['specificity'],'no specificity improvement')
    else:
        for c in new['class_names']:
            v = new['per_class'][c]
            add(c+' recall',start['per_class'][c]['recall'],v['recall'],'support and at least 0.80',v['support']>0 and v['recall']>=.8,'recall below floor')
        key = 'ece_10_equal_width_top_label'
        add('top-label ECE',start['calibration'][key],new['calibration'][key],'at most 0.05',new['calibration'][key]<=.05,'above ceiling')
        for key in ('nll','brier_multiclass_sum'):
            add(key,new['raw'][key],new['calibration'][key],'at most own raw',new['calibration'][key]<=new['raw'][key],'regression vs own raw')
        add('validation early stopping','','fixed budget','validation early stopping',False,'prespecified fixed-update design','selection.json')
    add('independent confirmation','','','new independent cohort',None,'historical replay only','frozen.json')
    return items


def report():
    text = ['# Does more fine-tuning data help?','',
            'The ratios count distinct fine-tuning and historical test units. The same test cases served both ratios. Separate validation and calibration cases were excluded from the ratio. Each task used one seed and a fixed number of updates. The networks had previously trained on development data, so the comparison measures diversity during continuation. Test outcomes are historical replay.','']
    pairs, changes, criteria = [], [], []
    for task in TASKS:
        folder = OUT/task
        s = read(folder/'selection.json')
        frozen = read(folder/'frozen.json')
        hist = read(folder/'historical.json')
        assert hist['bundle']==digest(folder/'frozen.json') and frozen['stamp']['selection']==digest(folder/'selection.json')
        assert s['weights']==digest(ROOT/s['source'])
        for arm in ARMS:
            assert digest(folder/arm/'weights.pt')==s['trials'][arm]['weights']
        counts = s['counts']
        best_ratio = max(('r70','r80'),key=lambda k:s['trials'][k]['validation']['rank'])
        text += ['## '+NAMES[task],'',f"Starting checkpoint `{s['source']}`. Rate {s['trials']['r80']['signature']['rate']:g}. "
                 f"Each continuation used {s['trials']['r80']['updates']} updates and {counts['r80']['units']:,} sample presentations. "
                 f"Validation ranked **{LABEL[s['selected']]}** first among all three sizes. The higher-ranked expanded arm was **{LABEL[best_ratio]}**.",'']
        rows = [[k,counts[k]['units'],counts[k]['groups']] for k in ['pool',*ARMS,'validation','calibration','historical']]
        text += show_table(['Membership','Images or slices','Patients, lesions or proxy groups'],rows)
        vals = {k:s['trials'][k]['validation'] for k in ARMS}
        vals['start'] = s['validation_start']
        title = {'brain':'Mean Dice at 0.50','skin':'Melanomas / false flags at validation budget',
                 'pneumonia':'Specificity at 98% sensitivity','oct':'Macro F1'}[task]
        def val_value(v):
            if task=='skin':
                return f"{v['tp']} / {v['fp']}"
            return pct(v[{'brain':'mean_patient_dice','pneumonia':'specificity','oct':'macro_f1'}[task]])
        text += show_table(['Validation model',title],[[LABEL[k],val_value(vals[k])] for k in ('start',*ARMS)])
        rows = []
        for k in ('start',*ARMS):
            labels, values = performance(task,hist['arms'][k])
            rows.append([LABEL[k],*values])
            if k!='start':
                criteria.extend(decisions(task,k,s,hist['arms']))
        text += show_table(['Historical replay',*labels],rows)
        prior = read(PRIOR/task/'historical.json')['arms']['tuned']
        text += ['For context, the earlier learning-rate sweep used different training durations. Its validation-selected 1,024-example model scored as follows.','']
        text += show_table(['Earlier study',*labels],[['Prior 1,024',*performance(task,prior)[1]]])
        for ref,cand in [('start','n1024'),('start','r70'),('start','r80'),('n1024','r70'),('n1024','r80'),('r70','r80')]:
            measurements, movement = pair_statistics(task,folder,ref,cand)
            pairs.extend(measurements)
            changes.append(movement)
        primary = dict(brain='mean_Dice_pp',skin='sensitivity_pp',pneumonia='specificity_pp',oct='sensitivity_pp')[task]
        rr = [r for r in pairs if r['task']==task and r['metric']==primary and r['reference']=='n1024']
        text += show_table(['Compared with 1,024','Primary change (pp)','Paired 95% interval (pp)'],
                           [[LABEL[r['candidate']],f"{r['difference']:+.2f}",f"{r['lower95']:+.2f} to {r['upper95']:+.2f}"] for r in rr])
        if task=='brain':
            text += ['All three arms cover the same 76 training patients. Extra slices increase within-patient coverage. The primary change above is mean patient Dice. Component counts determine whether complete misses improved.','']
        elif task=='skin':
            text += ['Sensitivity above is the proportion of 92 melanomas sent to review. The queue includes every ordinary melanoma call. The historical denominator excludes 375 secondary views.','']
            for arm in ARMS:
                if not frozen['arms'][arm]['feasible']:
                    text += [f"{LABEL[arm]} exceeded the false-review budget on calibration with mandatory ordinary calls alone. Its replay therefore counts the union of the starting and tuned ordinary melanoma calls, with no additional rotation-score referrals.",'']
        elif task=='pneumonia':
            text += ['Specificity above uses each separately calibrated threshold. Of the 621 historical test images, 554 have a decoded hash matching an earlier historical test.','']
        else:
            text += ['Sensitivity above is DRUSEN recall on 231 images. The previous audit left 50 development/test similarity pairs unresolved for capture identity. The candidate calibration and raw metrics, reliability bins and four-class confusion matrices are in oct/historical.json.','']
    csv_out(OUT/'paired-intervals.csv',pairs)
    csv_out(OUT/'criteria.csv',criteria)
    for task in TASKS:
        csv_out(OUT/task/'corrections-regressions.csv',[r for r in changes if r['task']==task])
    text += ['The paired intervals use 300 cluster bootstrap draws with seed 2026. MRI uses patients, skin uses lesion groups, and chest and OCT use filename proxies. Intervals cover evaluation sampling only. MRI includes 17 tumor-positive scans and 19 reference components. A reduction in complete misses requires informative baseline misses. Independent participants are needed for confirmation. OCT used fixed-budget stopping and remains withheld.','']
    (OUT/'RESULTS.md').write_text('\n'.join(text),encoding='utf8')


if __name__=='__main__':
    report()
