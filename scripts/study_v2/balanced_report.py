"""Write the task-specific metrics, comparison criteria and reproduction record."""
import numpy as np

from balanced_train import ARMS,OUT
from evaluate_networks import table
from common import csv_out,digest,read,run
from finetune_networks import OUT as PRIOR


def grid(labels,rows):
    return ['| '+' | '.join(labels)+' |','|'+'|'.join(['---']*len(labels))+'|',
            *['| '+' | '.join(map(str,row))+' |' for row in rows],'']


def pct(x):
    return f'{x:.2%}'


def report():
    text=['# Half-rate, balanced full-network fine-tuning','',
        'AdamW updated the entire network at 0.00001. Both arms started at identical approved weights (the staged weights for OCT). The control used conventional sampling. The balanced arm changed training exposure while keeping input transforms, losses, optimizer and batch size fixed. All outcomes below are historical replays.','']
    decisions=[]
    for task,title in [('brain','Brain MRI'),('skin','Skin lesions'),('pneumonia','Chest X-rays'),('oct','Retinal OCT')]:
        folder=OUT/task
        res=read(folder/'results.json')
        fits=read(folder/'training.json')
        pol={k:read(folder/k/'policy.json') for k in ARMS}
        arms=res['arms']
        cand=arms['balanced']
        criteria=[]

        def check(name,cohort,reference,base,observed,required,ok,ci='',reason=''):
            status='unmeasurable' if ok is None else ('passed' if ok else 'failed')
            item=dict(task=task,criterion=name,cohort=cohort,reference=reference,baseline=base,candidate=observed,
                 paired_difference=observed-base if isinstance(base,(float,int)) and isinstance(observed,(float,int)) else '',
                 interval_95=ci,requirement=required,outcome=status,reason=reason if status!='passed' else '',
                 artifact=f'{task}/'+('results.json' if cohort=='historical replay' else 'balanced/policy.json'))
            if cohort=='independent confirmation':
                item['artifact']=f'{task}/frozen.json'
            criteria.append(item)

        def compare(name,key,ref,rule,passed,ci='',reason='criterion missed on the paired historical cohort'):
            check(name,'historical replay',ref,arms[ref][key],cand[key],rule,passed,ci,reason)

        text+=['## '+title,'',f"Both arms used 1,024 of {fits['train_available']:,} eligible training units per epoch. Validation used {fits['validation']:,} units. Training group counts were {fits['control']['groups']} for control and {fits['balanced']['groups']} for balanced sampling. Class counts below follow the manifest class order.",'']
        text+=grid(['Training arm','Training class counts','Selected epoch / epochs','Validation selection score'],
          [[k,', '.join(str(c) for c in fits[k]['class_counts'].values()),f"{fits[k]['selected']} / {len(fits[k]['history'])}",
            f"{fits[k]['history'][fits[k]['selected']-1]['validation']:.5f}"] for k in ARMS])
        if task!='oct':
            previous=[r['id'] for r in table(PRIOR/task/'network/membership.csv') if r['role']=='train']
            assert previous==[r['id'] for r in table(folder/'control/train.csv')]
            text+=['The 1,024 control training IDs and their input order matched the prior 0.00002 experiment.','']
        if task=='brain':
            text+=grid(['Policy','Mean patient Dice','10th percentile','Missed lesions / 19','Missed small / 1','Empty positive slices / 192','FP pixels/scan'],
                [[k,pct(v['mean_patient_dice']),pct(v['p10_patient_dice']),v['missed'],v['missed_small'],v['empty_positive'],f"{v['mean_fp_per_scan']:,.1f}"] for k,v in arms.items()])
            base=arms['served']
            ci=res['paired']['served']
            compare('mean patient Dice','mean_patient_dice','served','higher',cand['mean_patient_dice']>base['mean_patient_dice'],ci['mean_dice_change_95'])
            compare('tenth percentile patient Dice','p10_patient_dice','served','at least served',cand['p10_patient_dice']>=base['p10_patient_dice'],ci['p10_change_95'])
            compare('missed components','missed','served','fewer',None,reason='served missed zero components')
            compare('new component misses','missed','served','no increase',cand['missed']==0)
            compare('missed small components','missed_small','served','no increase',cand['missed_small']==0)
            compare('false-positive pixels per scan','mean_fp_per_scan','served','at most 105% of paired baseline',cand['mean_fp_per_scan']<=1.05*base['mean_fp_per_scan'],ci['fp_per_scan_change_95'])
            compare('empty positive slices','empty_positive','served','no increase',cand['empty_positive']<=base['empty_positive'])
            text += [f"At the balanced arm's locked threshold of {pol['balanced']['threshold']:.2f}, {ci['dice_improved']} patients improved in Dice versus served and {ci['dice_worse']} worsened. All 17 scans contain tumor, so scan-level specificity is unmeasurable. The threshold-only arm applies the new calibration rule to the original weights. The prior network used a different MRI threshold-selection rule, so its end-to-end difference includes that decision.",'']
            if (folder/'transitions.json').exists():
                s=read(folder/'transitions.json')['served']['slices.csv']
                text += [f"On the same positive slices, {s['previously_empty_now_nonempty']} previously empty predictions acquired foreground and {s['newly_empty']} became empty. Foreground on negative slices changed from {base['negative_fp']} to {cand['negative_fp']} of 406.",'']
        elif task in ('skin','pneumonia'):
            text+=grid(['Policy','TP','FN','TN','FP','Sensitivity','Specificity','Flags / 100','Ordinary accuracy','Ordinary macro F1'],
                [[k,v['tp'],v['fn'],v['tn'],v['fp'],pct(v['sensitivity']),pct(v['specificity']),f"{v['reviews_per_100']:.2f}",pct(v['accuracy']),pct(v['macro_f1'])] for k,v in arms.items()])
            if task=='skin':
                ref='four'
                check('false reviews per 100 non-melanomas','historical replay',ref,arms[ref]['false_per_100_negatives'],cand['false_per_100_negative'],
                      'at most 10',cand['false_per_100_negative']<=10,reason='observed false-review budget exceeded')
                compare('melanomas detected','tp',ref,'more',cand['tp']>arms[ref]['tp'])
                compare('ordinary seven-class macro F1','macro_f1','served','at least served',cand['macro_f1']>=arms['served']['macro_f1'],res['paired']['served']['f1_change_95'])
                check('four-view validation detections','validation','served four rotations',
                    read(PRIOR/task/'diagnostics.json')['served']['validation_detected'],pol['balanced']['val']['tp'],'more within budget',
                    pol['balanced']['val']['tp']>read(PRIOR/task/'diagnostics.json')['served']['validation_detected'] and pol['balanced']['val']['false_per_100_negative']<=10,
                    reason='validation improvement and budget did not both hold')
                text += [f"Reference labels include 92 melanomas and 1,025 non-melanomas. The same 375 secondary views were excluded for all rules. The balanced policy sent {cand['reviews']} lesions to review, with {cand['false_per_100_negative']:.2f} false reviews per 100 non-melanomas. Independent clinic workload remains unknown.",'']
            else:
                ref='logistic'
                compare('matched operating-point sensitivity','sensitivity',ref,'at least 98%',cand['sensitivity']>=.98,res['paired'][ref]['sensitivity_change_95'])
                compare('matched operating-point specificity','specificity',ref,'higher',cand['specificity']>arms[ref]['specificity'],res['paired'][ref]['specificity_change_95'])
                compare('ordinary accuracy','accuracy','served','at least served',cand['accuracy']>=arms['served']['accuracy'],res['paired']['served']['accuracy_change_95'])
                old=read(PRIOR/task/'diagnostics.json')['served']['validation_matched_specificity']
                val=pol['balanced']['val']['matched_specificity']
                check('matched validation specificity','validation','served',old,val,'higher',val>old,reason='no validation specificity gain')
                text+=['The 621 historical images include 387 pneumonia and 234 normals. The 98% sensitivity thresholds were locked on 604 calibration images. The earlier and current historical tests share 554 decoded-image hashes.','']
                if (folder/'border.json').exists():
                    stress=read(folder/'border.json')
                    text += [f"Changing the artificial border at the separate ordinary 0.50 threshold flipped {stress['balanced']['ordinary']['flips']}/621 balanced-arm decisions, {stress['control']['ordinary']['flips']}/621 conventional-arm decisions and 117/621 archived served decisions.",'']
            c=res['paired'][ref]
            text+=[f"Against {ref}, balanced sampling recovered {c['recovered']} positives, lost {c['lost']}, cleared {c['cleared_false']} false alerts and added {c['new_false']}. Paired 95% sensitivity and specificity change intervals are in results.json. Ordinary argmax and the operating-point counts use different decisions.",'']
        else:
            fields=['CNV','DME','DRUSEN','NORMAL']
            selected=table(folder/'validation.csv')
            cache=run('oct')/'val.npz'
            assert digest(cache)==read(cache.with_suffix('.json'))['sha256']
            with np.load(cache) as archive:
                index={key:i for i,key in enumerate(archive['id'])}
                idx=[index[r['id']] for r in selected]
                val_y=archive['y'][idx]
                np.testing.assert_array_equal(val_y,[int(r['label']) for r in selected])
                val_base=archive['z'][idx].argmax(1)
            staged_recall=float((val_base[val_y==2]==2).mean())
            text+=grid(['Validation policy','DRUSEN recall on the same 1,536 images'],
                [['staged',pct(staged_recall)],*[[k,pct(pol[k]['val']['per_class']['DRUSEN']['recall'])] for k in ARMS]])
            cv=pol['balanced']['val']['per_class']['DRUSEN']['recall']
            ck=pol['control']['val']['per_class']['DRUSEN']['recall']
            check('validation DRUSEN recall improvement','validation','low-rate conventional',ck,cv,'higher',cv>ck,
                  reason='balanced validation DRUSEN recall did not exceed control')
            text+=grid(['Policy','Accuracy','Macro F1',*fields,'Calibrated ECE','NLL','Summed Brier'],
                [[k,pct(v['accuracy']),pct(v['f1']),*[pct(v['per_class'][c]['recall']) for c in fields],
                  pct(v['calibration']['ece_10_equal_width_top_label']),f"{v['calibration']['nll']:.4f}",f"{v['calibration']['brier_multiclass_sum']:.4f}"] for k,v in arms.items()])
            base=arms['staged']
            for label in fields:
                score=cand['per_class'][label]
                check(label+' recall','historical replay','staged',base['per_class'][label]['recall'],score['recall'],'support > 0 and recall >= 0.80',
                      score['support']>0 and score['recall']>=.8,res['paired']['staged']['per_class'][label]['recall_difference_95'],'recall below floor')
            check('DRUSEN improvement','historical replay','staged',base['per_class']['DRUSEN']['recall'],cand['per_class']['DRUSEN']['recall'],'higher',
                  cand['per_class']['DRUSEN']['recall']>base['per_class']['DRUSEN']['recall'],reason='no gain in DRUSEN recall')
            raw,cal=cand['raw_calibration'],cand['calibration']
            check('calibrated ECE','historical replay','staged',base['calibration']['ece_10_equal_width_top_label'],cal['ece_10_equal_width_top_label'],
                  'at most 0.05',cal['ece_10_equal_width_top_label']<=.05,reason='above calibration ceiling')
            for k in ['nll','brier_multiclass_sum']:
                check(k,'historical replay','same balanced logits, raw',raw[k],cal[k],'at most own raw',cal[k]<=raw[k],reason='calibration worsened metric')
            check('validation early stopping','validation','protocol','',fits['validation_early_stopping'],'both plateau',fits['validation_early_stopping'],reason='budget reached first')
            criteria[-1]['artifact']='oct/training.json'
            text+=grid(['Balanced OCT class','Reference support','Precision','Recall','Corrected vs staged','Regressed vs staged'],[
                [c,cand['per_class'][c]['support'],pct(cand['per_class'][c]['precision']),pct(cand['per_class'][c]['recall']),
                 res['paired']['staged']['per_class'][c]['recovered'],res['paired']['staged']['per_class'][c]['lost']] for c in fields])
            high=cal['reliability_bins'][-1]
            text += [f"The balanced temperature was {pol['balanced']['temperature']:.5f}. Raw → calibrated ECE was {pct(raw['ece_10_equal_width_top_label'])} → {pct(cal['ece_10_equal_width_top_label'])}, NLL {raw['nll']:.4f} → {cal['nll']:.4f}, and summed Brier {raw['brier_multiclass_sum']:.4f} → {cal['brier_multiclass_sum']:.4f}. Every argmax was preserved. The highest bin contained {high['count']} images with {pct(high['mean_probability'])} mean confidence and {pct(high['accuracy'])} accuracy.",'']
            text+=['The archived prediction writer hashes image IDs. This run hashes manifest paths. Joining through the manifest verified all 975 image IDs, labels and groups before replay. The original MRI evaluator and corrected OCT-aware evaluator are preserved by digest under evaluator-sources. The regression fixture records the failed path-key join, successful image-ID join and rejection of mismatched groups.','']
        failures=[r['criterion'] for r in criteria if r['outcome']=='failed']
        text+=['**Decision. '+('Reject the balanced change for this objective.** Failed criteria include '+', '.join(failures)+'.'
                  if failures else 'Retain the candidate offline pending independent confirmation.**') ,'']
        check('independent performance','independent confirmation','none','','','fresh cohort with verified linkage',None,reason='no independent qualifying cohort scored')
        decisions.extend(criteria)
    text+=['## Interpretation and reproduction','',
        'Selection used development data, followed by group-disjoint calibration and hash-verified replay. MRI validation patients had contributed to original checkpoint development. Skin uses verified lesion groups. Chest and OCT use filename-derived grouping where participant linkage is unavailable. Percentile intervals use 300 identical paired resamples with seed 2026. The conventional low-rate control separates the balancing intervention from the common learning rate in this study. The search covered one smaller rate and one balancing rule per task.','',
        'For a fresh reproduction use an isolated repository copy containing the protocol, data and archived references. Start with empty per-task output folders in that copy. For byte-identical evaluator provenance on an already frozen run, use the matching evaluator-sources file with scripts/study_v2 on PYTHONPATH.','',
        '```powershell','python scripts/study_v2/balanced_train.py brain oct skin pneumonia',
        'python scripts/study_v2/balanced_eval.py brain oct skin pneumonia','python scripts/study_v2/balanced_verify.py paths',
        'python scripts/study_v2/balanced_diagnostics.py brain pneumonia oct','python scripts/study_v2/balanced_report.py','python -m unittest discover -s tests -v','python scripts/study_v2/balanced_verify.py integrity','```']
    text+=['','## Independent intake','','The [cohort intake specification](../../research-v2/COHORT_INTAKE.md) gives eligibility, exclusions, reference diagnoses, linkage, required metadata and sample-size rationale for each task. The following commands pin the actual trained bundle. Use a new output directory and substitute the curator-adjudicated JSONL path. Historical failures remain recorded when new data are scored.','',
           '```powershell']
    for task in ('brain','skin','pneumonia','oct'):
        sha=digest(OUT/task/'frozen.json')
        text.append(f'python scripts/study_v2/balanced_score.py {task} --bundle-sha256 {sha} --manifest "intake/{task}.jsonl" --out "outputs/independent-balanced/{task}"')
    text+=['```','',
           'Each task has a development-only rehearsal under its run folder. The runner checks bundle, policy, source and candidate checkpoint digests before inference. The OCT rehearsal uses the staged research weights. Fresh outcomes require an independent cohort.']
    text+=['','## Execution record','',
           'The initial invocation trained MRI. The first MRI evaluator invocation failed during module import before any scoring. The corrected invocation completed and its source is archived by SHA-256. On continuation MRI already had a frozen result. OCT had a smoke checkpoint and training membership, with no completed epoch or selected weights. Skin, chest and OCT each ran the training command followed by evaluation. OCT restarted from its verified staged checkpoint and seed. The logs are training.log, brain/evaluation.log, brain/evaluation-run.log, continued-training.log and continued-evaluation.log. The baseline and final suite commands were python -m unittest discover -s tests -v. The new OCT archive-key regression accounts for the additional test in the final suite.']
    csv_out(OUT/'decisions.csv',decisions)
    (OUT/'RESULTS.md').write_text('\n'.join(text)+'\n',encoding='utf8')


if __name__=='__main__':
    report()
