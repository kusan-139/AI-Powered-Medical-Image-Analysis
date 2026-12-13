"""Render the prespecified validation comparison and paired historical outcomes."""
from lr_sweep_train import LAST,OUT,RATES
from common import csv_out,digest,read
from evaluate_networks import table
from balanced_report import grid,pct


def report():
    text=['# Conventional learning-rate sweep','',
          'Each task started from its retained research checkpoint. Three full-network AdamW continuations received the same 1,024 conventional training examples and identical augmented minibatches. Rate and epoch selection used development data. Only the selected positive rate was evaluated on the historical cohort. The unchanged starting policy provides the paired reference.','']
    decisions=[]
    for task in ('brain','skin','pneumonia','oct'):
        folder=OUT/task
        s=read(folder/'selection.json')
        result=read(folder/'historical.json')
        validation=read(folder/'validation.json')
        p=read(folder/'policy.json')
        a,b=result['arms']['start'],result['arms']['tuned']
        va,vb=validation['arms']['start'],validation['arms']['tuned']
        display={'brain':'Brain MRI','skin':'Skin lesions','pneumonia':'Chest X-rays','oct':'Retinal OCT'}[task]
        text+=['## '+display,'',f"Training started from `{s['initial']}`. Validation selected **{s['selected']}** at epoch {s['trials'][s['selected']]['selected_epoch']} on {s['validation_units']:,} units.",'']
        vals=[('unchanged','—',s['initial_validation'])]+[(k,s['trials'][k]['selected_epoch'],s['trials'][k]['validation']) for k in RATES]
        if task=='brain':
            text+=grid(['Validation rate','Epoch','Mean patient Dice','P10 Dice','Missed components','Empty positives','FP pixels/scan'],
                [[k,e,pct(v['mean_patient_dice']),pct(v['p10_patient_dice']),v['missed'],v['empty_positive'],f"{v['mean_fp_per_scan']:.1f}"] for k,e,v in vals])
        elif task=='pneumonia':
            text+=grid(['Validation rate','Epoch','Specificity at 98% sensitivity','AUROC','Ordinary accuracy'],
                [[k,e,pct(v['specificity']),f"{v['auc']:.4f}",pct(v['accuracy'])] for k,e,v in vals])
        elif task=='skin':
            text+=grid(['Validation rate','Epoch','Melanomas detected / 63','False reviews / 697','Ordinary macro F1'],
                [[k,e,v['tp'],v['fp'],pct(v['macro_f1'])] for k,e,v in vals])
            text+=['Validation queue counts use a provisional threshold fitted on validation. Historical queue counts use a threshold fitted on separate calibration lesions.','']
        else:
            labels=['CNV','DME','DRUSEN','NORMAL']
            text+=grid(['Validation rate','Epoch','Macro F1',*labels],[[k,e,pct(v['macro_f1']),*map(pct,v['recalls'])] for k,e,v in vals])
        rows=[]

        def criterion(name,baseline,tuned,rule,ok,reason='',ci='',cohort='historical replay'):
            state='unmeasurable' if ok is None else ('passed' if ok else 'failed')
            rows.append(dict(task=task,criterion=name,cohort=cohort,baseline=baseline,candidate=tuned,
                             difference=tuned-baseline if isinstance(tuned,(float,int)) and isinstance(baseline,(float,int)) else '',
                             interval_95=ci,required=rule,outcome=state,reason=reason if state!='passed' else '',
                             artifact=f'{task}/'+('validation.json' if cohort=='validation' else 'historical.json')))
        if task=='brain':
            pair=result['paired']['start']
            text+=grid(['Historical policy','Mean Dice','P10 Dice','Missed / 19','Empty / 192','Negative slices marked / 406','FP pixels/scan'],
                [[k,pct(v['mean_patient_dice']),pct(v['p10_patient_dice']),v['missed'],v['empty_positive'],v['negative_fp'],f"{v['mean_fp_per_scan']:.1f}"] for k,v in result['arms'].items()])
            for name,ci,direction in [('mean_patient_dice','mean_dice_95','higher'),('p10_patient_dice','p10_dice_95','at least starting value'),
                                      ('mean_fp_per_scan','fp_95','at most 105% of starting value')]:
                ok=b[name]>a[name] if direction=='higher' else (b[name]>=a[name] if name=='p10_patient_dice' else b[name]<=1.05*a[name])
                criterion(name,a[name],b[name],direction,ok,'observed target missed',pair[ci])
            criterion('wholly missed components',a['missed'],b['missed'],'fewer',None if a['missed']==0 else b['missed']<a['missed'],'starting model missed zero components')
            for key in ('missed','missed_small','empty_positive'):
                criterion(key,a[key],b[key],'no increase',b[key]<=a[key],'more misses')
            data={k:{r['id']:r for r in table(folder/'historical'/k/'slices.csv') if r['arm']==k and int(r['target'])>0} for k in ('start','tuned')}
            assert data['start'].keys()==data['tuned'].keys()
            delta=[int(int(data['tuned'][i]['pred'])==0)-int(int(v['pred'])==0) for i,v in data['start'].items()]
            text+=[f"Across 17 patients, Dice improved for {pair['improved']} and fell for {pair['worsened']}. On positive slices, {delta.count(-1)} previously empty predictions gained foreground and {delta.count(1)} became empty. Start threshold {p['start']['threshold']:.2f}, threshold-only {p['threshold_only']['threshold']:.2f}, tuned {p['tuned']['threshold']:.2f}. All scans were tumor-positive.",'']
            fixed=read(folder/'tuned-at-half.json')
            text+=[f"With the original 0.50 threshold, the selected network missed {fixed['missed']} components, left {fixed['empty_positive']} positive slices empty, and gave mean Dice {pct(fixed['mean_patient_dice'])} with {fixed['mean_fp_per_scan']:.1f} false-positive pixels per scan.",'']
        elif task in ('skin','pneumonia'):
            pair=result['paired']
            text+=grid(['Historical policy','TP','FN','TN','FP','Sensitivity','Specificity','All flags / 100','Accuracy','Macro F1'],
                [[k,*[v['operating'][m] for m in ('tp','fn','tn','fp')],pct(v['operating']['sensitivity']),pct(v['operating']['specificity']),
                  f"{v['operating']['reviews_per_100']:.2f}",pct(v['accuracy']),pct(v['f1'])] for k,v in result['arms'].items()])
            text+=[f"The tuned policy recovered {pair['recovered']} positives, lost {pair['lost']}, cleared {pair['cleared_false']} false flags and introduced {pair['new_false']} new false flags. Accuracy and macro F1 use ordinary predictions.",'']
            old,new=a['operating'],b['operating']
            if task=='skin':
                criterion('melanomas detected',old['tp'],new['tp'],'higher within budget',new['tp']>old['tp'],'no additional net melanoma recovery')
                criterion('false reviews per 100 non-melanomas',old['false_per_100_negative'],new['false_per_100_negative'],'at most 10',new['false_per_100_negative']<=10,'review budget exceeded')
                criterion('ordinary macro F1',a['f1'],b['f1'],'at least start',b['f1']>=a['f1'],'ordinary macro F1 declined',pair['f1_change_95'])
                criterion('locked validation review yield',va['operating']['tp'],vb['operating']['tp'],'more melanomas within false-review budget',
                          vb['operating']['tp']>va['operating']['tp'] and vb['operating']['false_per_100_negative']<=10,'no validation gain within budget',cohort='validation')
                text+=[f"The tuned queue used {new['false_per_100_negative']:.2f} false reviews per 100 non-melanomas. Both arms used the first eligible image of each verified lesion group and excluded 375 secondary views.",'']
            else:
                criterion('matched validation specificity',s['initial_validation']['specificity'],s['trials'][s['selected']]['validation']['specificity'],
                          'higher',s['trials'][s['selected']]['validation']['specificity']>s['initial_validation']['specificity'],'no validation gain',cohort='validation')
                rows[-1]['artifact']=f'{task}/selection.json'
                criterion('sensitivity',old['sensitivity'],new['sensitivity'],'at least 0.98',new['sensitivity']>=.98,'below sensitivity floor',pair['sensitivity_change_95'])
                criterion('specificity',old['specificity'],new['specificity'],'higher',new['specificity']>old['specificity'],'no specificity gain',pair['specificity_change_95'])
                logit=read(LAST/task/'results.json')['arms']['logistic']
                criterion('specificity vs logistic head',logit['specificity'],new['specificity'],'higher',new['specificity']>logit['specificity'],'did not exceed best historical specificity')
                text+=[f"The historical logistic head had {logit['tp']}/387 positives and {logit['fp']} false alerts. The source cohort contains 554 images with decoded hashes also present on an earlier historical test.",'']
                stress=read(folder/'border.json')
                text+=[f"At ordinary 0.50, changing only the artificial border flipped {stress['start']['ordinary']['flips']} starting decisions and {stress['tuned']['ordinary']['flips']} tuned decisions out of 621. This is a separate perturbation measurement.",'']
        else:
            labels=['CNV','DME','DRUSEN','NORMAL']
            text+=grid(['Historical policy','Accuracy','Macro F1',*labels,'ECE','NLL','Summed Brier'],[
                [k,pct(v['accuracy']),pct(v['f1']),*[pct(v['per_class'][c]['recall']) for c in labels],
                 pct(v['calibration']['ece_10_equal_width_top_label']),f"{v['calibration']['nll']:.4f}",f"{v['calibration']['brier_multiclass_sum']:.4f}"] for k,v in result['arms'].items()])
            text+=grid(['Class','Support','Tuned precision','Recovered','Lost','Recall difference, 95% interval'],[
                [c,b['per_class'][c]['support'],pct(b['per_class'][c]['precision']),result['paired']['per_class'][c]['recovered'],
                 result['paired']['per_class'][c]['lost'],' to '.join(pct(x) for x in result['paired']['per_class'][c]['recall_change_95'])] for c in labels])
            for c in labels:
                v=b['per_class'][c]
                criterion(c+' recall',a['per_class'][c]['recall'],v['recall'],'at least 0.80 with support',v['support']>0 and v['recall']>=.8,'recall floor missed',result['paired']['per_class'][c]['recall_change_95'])
            criterion('DRUSEN detections vs starting model',a['confusion_matrix'][2][2],b['confusion_matrix'][2][2],'more',
                      b['confusion_matrix'][2][2]>a['confusion_matrix'][2][2],'no net DRUSEN recovery')
            cal=b['calibration']
            raw=b['raw']
            uncertainty=read(folder/'calibration-changes.json')
            criterion('top-label ECE',a['calibration']['ece_10_equal_width_top_label'],cal['ece_10_equal_width_top_label'],'at most 0.05',cal['ece_10_equal_width_top_label']<=.05,'above ceiling',uncertainty['ece']['paired_95'])
            for m in ('nll','brier_multiclass_sum'):
                criterion(m+' vs own raw',raw[m],cal[m],'at most own raw',cal[m]<=raw[m],'calibration worsened')
            criterion('validation early stopping','',s['validation_early_stopping'],'joint plateau reached',s['validation_early_stopping'],'epoch cap reached first',cohort='validation')
            rows[-1]['artifact']=f'{task}/selection.json'
            high=cal['reliability_bins'][-1]
            text+=[f"Temperature {p['tuned']['temperature']:.5f} preserved every argmax. Calibration changed ECE from {pct(raw['ece_10_equal_width_top_label'])} to {pct(cal['ece_10_equal_width_top_label'])}, NLL from {raw['nll']:.4f} to {cal['nll']:.4f}, and summed Brier from {raw['brier_multiclass_sum']:.4f} to {cal['brier_multiclass_sum']:.4f}. The highest bin contained {high['count']} images with mean confidence {pct(high['mean_probability'])} and accuracy {pct(high['accuracy'])}.",'']
        failures=[r['criterion'] for r in rows if r['outcome']=='failed']
        text+=['**Decision.** '+('Keep the starting reference. The tuned candidate missed the following criteria — '+', '.join(failures)+'.' if failures else 'Retain the tuned candidate offline for independent confirmation.'),'']
        criterion('independent confirmation','','','fresh linked cohort',None,'no independent cohort scored')
        rows[-1]['artifact']=f'{task}/frozen.json'
        decisions.extend(rows)
    text+=['## Reproduction','','Use an isolated repository copy with the frozen protocol and source datasets. Run from the project root. Each task directory contains its training membership, per-rate checkpoints and histories, selected policy, and paired predictions or mask-derived scan, slice and component records. The historical cohorts have already informed the research questions. Intervals use 300 paired cluster bootstrap draws, seed 2026. MRI has participant linkage, skin uses lesion groups, and OCT and chest use filename-derived groups.','',
           '```powershell','python scripts/study_v2/lr_sweep_train.py brain skin pneumonia oct','python scripts/study_v2/lr_sweep_eval.py brain skin pneumonia oct',
           'python scripts/study_v2/lr_sweep_verify.py paths','python scripts/study_v2/lr_sweep_diagnostics.py brain','python scripts/study_v2/lr_sweep_diagnostics.py skin','python scripts/study_v2/lr_sweep_diagnostics.py pneumonia','python scripts/study_v2/lr_sweep_diagnostics.py oct','python scripts/study_v2/lr_sweep_report.py','python -m unittest discover -s tests -v','python scripts/study_v2/lr_sweep_verify.py results','```']
    text+=['','## Independent evaluation','','The [cohort intake specification](../../research-v2/COHORT_INTAKE.md) defines the required metadata, reference standards, linkage, exclusions and enrollment rationale. The following commands pin the selected weights and calibration policy. Provide an adjudicated manifest and a new output directory. Development rehearsal scores are engineering checks.','',
           '```powershell']
    for task in ('brain','skin','pneumonia','oct'):
        sha=digest(OUT/task/'frozen.json')
        text.append(f'python scripts/study_v2/lr_sweep_external.py {task} --bundle-sha256 {sha} --manifest "intake/{task}.jsonl" --out "outputs/independent-lr/{task}"')
    text+=['```']
    csv_out(OUT/'decisions.csv',decisions)
    (OUT/'RESULTS.md').write_text('\n'.join(text)+'\n',encoding='utf8')


if __name__=='__main__':
    report()
