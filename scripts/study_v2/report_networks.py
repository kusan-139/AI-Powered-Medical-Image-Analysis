"""Build the comparison report from frozen policies and paired replay records."""
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from common import ROOT,V1,checkpoint,csv_out,digest,manifest,read,run,write_json
from evaluate_networks import PRIOR,draws,interval,table
from finetune_networks import OUT


def markdown(columns, values):
    return ['| '+' | '.join(columns)+' |','|'+ '|'.join('---' for _ in columns)+'|',
            *['| '+' | '.join(str(v) for v in row)+' |' for row in values],'']


def slice_changes():
    controls={'served':run('brain')/'served-replay','historical_head':run('brain')/'head-replay',
              'threshold_only':OUT/'brain/served/historical','head':OUT/'brain/head/historical'}
    dest=OUT/'brain/network/historical'
    candidate={r['id']:r for r in table(dest/'slices.csv')}
    components=table(dest/'components.csv')
    stats={}
    for key,path in controls.items():
        old=table(path/'slices.csv')
        assert len(old)==len(candidate) and {r['id'] for r in old}==set(candidate)
        details=[]
        for a in old:
            b=candidate[a['id']]
            assert a['patient']==b['patient'] and a['target']==b['target']
            details.append(dict(id=a['id'],patient=a['patient'],target=int(a['target']),
                   old_pixels=int(a['pred']),new_pixels=int(b['pred']),old_overlap=int(a['overlap']),new_overlap=int(b['overlap'])))
        csv_out(OUT/'brain'/('slices-vs-'+key+'.csv'),details)
        positive=[r for r in details if r['target']]
        missed=np.array([int(r['new_pixels']==0)-int(r['old_pixels']==0) for r in positive])
        a_comp=table(path/'components.csv')
        component=lambda r:(r['patient'],r['scan'],r['component'],r['size'])
        old_hits={component(r):int(r['overlap'])>0 for r in a_comp}
        new_hits={component(r):int(r['overlap'])>0 for r in components}
        assert old_hits.keys()==new_hits.keys()
        stats[key]=dict(previously_empty_now_nonempty=int(sum(missed==-1)),newly_empty=int(sum(missed==1)),
            newly_overlapping=sum(r['old_overlap']==0<r['new_overlap'] for r in positive),
            lost_overlap=sum(r['new_overlap']==0<r['old_overlap'] for r in positive),
            empty_slice_rate_difference_ci=interval([missed[i].mean() for i in draws([r['patient'] for r in positive])]),
            recovered_components=sum(not hit and new_hits[k] for k,hit in old_hits.items()),
            newly_missed_components=sum(hit and not new_hits[k] for k,hit in old_hits.items()))
    write_json(OUT/'brain/slice-component-changes.json',stats)
    return stats


def main():
    changes=slice_changes()
    text=['# Full-network fine-tuning on the three local cohorts','',
          'These are paired historical replays. Each continuation updated the encoder, starting from the approved checkpoint. The matched output-layer control received identical example IDs, order, augmentations, loss, learning rate and checkpoint selection. All candidates remain offline.','']
    names={'brain':'Brain MRI','skin':'Skin lesions','pneumonia':'Chest X-rays'}
    old_hashes=read(V1/'baseline_integrity.json')
    integrity={}
    criteria=[]
    for task in ('brain','skin','pneumonia'):
        path=OUT/task
        data=read(path/'results.json')
        scores=data['arms']
        candidate=scores['network']
        policy=read(path/'network/policy.json')
        fit=read(path/'network/training.json')
        frozen=read(path/'frozen.json')
        history=read(run(task)/'frozen.json')['sha256']
        for rel,expected in history.items():
            if rel not in integrity:
                actual=digest(ROOT/rel)
                assert actual==expected,rel
                integrity[rel]=actual
        assert digest(checkpoint(task))==old_hashes[task]['served_sha256']==fit['base']
        assert digest(manifest(task))==fit['manifest'] and fit['protocol']==digest(OUT/'PROTOCOL.md')
        assert fit['training_script']==digest(Path(__file__).with_name('finetune_networks.py'))
        for arm,sha in frozen.items():
            folder=path/arm
            lock=read(folder/'policy.json')
            assert lock['evaluation_script']==digest(Path(__file__).with_name('evaluate_networks.py'))
            assert digest(folder/'policy.json')==sha
            assert digest(checkpoint(task) if arm=='served' else folder/'weights.pt')==lock['weights']
        assert digest(path/'network/membership.csv')==digest(path/'head/membership.csv')
        assert read(PRIOR/task/'policy.json')['head']==digest(PRIOR/task/'head.joblib')
        comp=data['network_vs']
        text.extend(['## '+names[task],'',
             f"Training used {fit['train_rows']:,} of {fit['eligible_training']:,} eligible training units, for two passes. Epoch {fit['selected_epoch']} was selected. The run updated {fit['trainable']:,} trainable parameters. The L2 change in the first encoder convolution was {fit['history'][fit['selected_epoch']-1]['encoder_probe_l2']:.6f}. The locked threshold was {policy['threshold']:.8f}.",''])
        def criterion(metric,ref,required,status,ci=None,reason=''):
            current=candidate[metric]
            base=scores[ref][metric]
            criteria.append(dict(task=task,criterion=metric,cohort='historical replay',reference=ref,baseline=base,
                  candidate=current,difference=current-base,uncertainty=str(ci or ''),required=required,
                  outcome=status,reason=reason,artifact=str((path/'results.json').relative_to(ROOT))))
        if task=='brain':
            text+=markdown(['Policy','Mean Dice','P10 Dice','Empty / 192 positive slices','Missed / 19 components','FP pixels/scan','Negative slices marked / 406'],
                [[k,f"{v['mean_patient_dice']:.2%}",f"{v['p10_patient_dice']:.2%}",v['empty_positive'],v['missed'],f"{v['mean_fp_per_scan']:,.1f}",v['negative_fp']] for k,v in scores.items()])
            for k,metric,rule in [('mean_patient_dice','mean_dice_ci','higher'),('p10_patient_dice','p10_dice_ci','at least baseline'),
                                  ('mean_fp_per_scan','mean_fp_ci','at most 105% of baseline')]:
                base=scores['served'][k]
                ok=(candidate[k]>base if k=='mean_patient_dice' else candidate[k]>=base if k=='p10_patient_dice' else candidate[k]<=1.05*base)
                criterion(k,'served',rule,'passed' if ok else 'failed',comp['served'][metric],'' if ok else 'outside prespecified safeguard or improvement target')
            criterion('missed','served','fewer wholly missed reference components','unmeasurable',reason='baseline misses zero')
            criterion('missed','served','no newly missed reference component','passed' if candidate['missed']==0 else 'failed',
                      reason='' if candidate['missed']==0 else 'one or more previously detected components lost')
            criterion('missed_small','served','no increase in small-component misses','passed' if candidate['missed_small']==0 else 'failed',
                      reason='one small reference component')
            text+=['The served center-slice ResNet-34 U-Net supplies the prior overlap reference. The historical head had the lowest previous false-pixel burden. The three-slice comparison used separate development folds. All 17 replay scans contained tumor. Scan specificity and a reduction from zero missed components are unmeasurable.','',
                   f"Against served masks, {comp['served']['improved_patients']} patients improved and {comp['served']['worse_patients']} worsened in Dice. On positive slices, {changes['served']['previously_empty_now_nonempty']} formerly empty predictions became nonempty and {changes['served']['newly_empty']} became empty.",'']
        else:
            text+=markdown(['Policy','TP','FN','TN','FP','Sensitivity','Specificity','All reviews or alerts / 100','Ordinary accuracy','Ordinary macro F1'],
               [[k,v['tp'],v['fn'],v['tn'],v['fp'],f"{v['sensitivity']:.2%}",f"{v['specificity']:.2%}",f"{v['reviews_per_100']:.2f}",f"{v['accuracy']:.2%}",f"{v['macro_f1']:.2%}"] for k,v in scores.items()])
            ref='four' if task=='skin' else 'logistic'
            c=comp[ref]
            text+=[f"Against {ref}, the network recovered {c['recovered']} positives, lost {c['regressed']}, cleared {c['cleared_false']} false alerts and added {c['new_false']}. The 95% paired intervals for sensitivity and specificity differences were {c['sensitivity_ci'][0]*100:+.2f} to {c['sensitivity_ci'][1]*100:+.2f} and {c['specificity_ci'][0]*100:+.2f} to {c['specificity_ci'][1]*100:+.2f} percentage points.",'']
            if task=='skin':
                for k,rule,ok in [('tp','more melanomas detected than four rotations',candidate['tp']>scores['four']['tp']),
                                  ('false_per_100_negatives','at most 10',candidate['false_per_100_negatives']<=10)]:
                    criterion(k,'four',rule,'passed' if ok else 'failed',reason='' if ok else 'historical result misses target')
                text+=['Skin denominators are 92 melanomas and 1,025 non-melanomas. All policies used 1,117 verified lesion groups and excluded 375 secondary views. The network queue includes the served ordinary calls. Temperature was fitted on 669 separate calibration lesions. Paired intervals cluster by lesion. Participant linkage is unavailable.','']
            else:
                for k,rule,ok,ci in [('sensitivity','at least 0.98',candidate['sensitivity']>=.98,'sensitivity_ci'),
                               ('specificity','higher than prior logistic head',candidate['specificity']>scores['logistic']['specificity'],'specificity_ci')]:
                    criterion(k,'logistic',rule,'passed' if ok else 'failed',c[ci],'' if ok else 'historical result misses target')
                text+=['The operating thresholds were fitted on 604 calibration images. The replay includes 387 pneumonia and 234 normal images. Intervals use filename-derived groups. Of these images, 554 share decoded hashes with an earlier test.','']
        for ref in comp:
            if task=='brain':
                continue
            for k in ['macro_f1','accuracy']:
                base=scores[ref][k]
                criterion(k,ref,'higher (secondary)','passed' if candidate[k]>base else 'failed',comp[ref][k+'_ci'],
                          '' if candidate[k]>base else 'no observed increase')
        diagnostics=read(path/'diagnostics.json')
        if task=='skin':
            text+=['**Decision. Reject this continuation for the melanoma review objective. Retain the existing offline four-rotation rule.**','']
            text+=markdown(['Ordinary class','Support','Prior logistic-head recall','Network recall'],[
                [name,sum(a),f"{a[i]/sum(a):.2%}",f"{b[i]/sum(b):.2%}"] for i,(name,a,b) in enumerate(zip(
                read(PRIOR/task/'policy.json')['classes'],scores['logistic']['confusion'],candidate['confusion']))])
            text+=markdown(['Validation policy','Ordinary macro F1','Melanomas queued','False reviews'],
                          [[k,f"{v['validation_macro_f1']:.2%}",f"{v['validation_detected']}/{v['validation_positive']}",
                            f"{v['validation_false']}/{v['validation_negative']}"] for k,v in diagnostics.items()])
        if task=='pneumonia':
            improvement=diagnostics['network']['validation_matched_specificity']>diagnostics['served']['validation_matched_specificity']
            text+=['**Decision. '+('Retain offline pending fresh confirmation.' if improvement and candidate['sensitivity']>=.98 and candidate['specificity']>scores['logistic']['specificity']
                    else 'Reject this continuation for the matched-sensitivity specificity objective.')+'**','']
            text+=markdown(['Validation policy','Specificity at matched 98% sensitivity','TP at locked threshold','TN at locked threshold'],
                          [[k,f"{v['validation_matched_specificity']:.2%}",f"{v['validation_locked_tp']}/{v['validation_positive']}",
                           f"{v['validation_locked_tn']}/{v['validation_negative']}"] for k,v in diagnostics.items()])
            flips=diagnostics['network']['historical_border']['0.5']['flips']
            text += [f"At the separate 0.50 stress operating point, changing only the letterbox border flipped {flips}/621 network decisions versus 117/621 for the archived served network.",'']
        if task=='brain':
            half=diagnostics['network']['historical_at_half']
            text+=['**Decision. Reject this continuation. One previously detected lesion was wholly missed and lower-tail patient Dice fell.**','']
            text += [f"At the original 0.50 threshold the same fine-tuned weights gave mean Dice {half['mean_patient_dice']:.2%}, tenth-percentile Dice {half['p10_patient_dice']:.2%}, {half['missed']} missed components and {half['mean_fp_per_scan']:,.1f} FP pixels/scan. This is a threshold diagnostic. The calibration-locked result governs the decision.",'']
        if task!='brain':
            text+=markdown(['Ordinary one-vs-rest score','AUROC','Average precision'],
                           [[k,f"{v['ordinary_auc']:.4f}",f"{v['ordinary_ap']:.4f}"] for k,v in scores.items() if 'ordinary_auc' in v])
    write_json(OUT/'archived-integrity.json',integrity)
    csv_out(OUT/'decisions.csv',criteria)
    write_json(OUT/'environment.json',dict(python=sys.version,executable=sys.executable,platform=platform.platform(),
        device=torch.cuda.get_device_name(),cuda=torch.version.cuda,packages={p:version(p) for p in
        ['torch','torchvision','numpy','scipy','scikit-learn','timm','segmentation-models-pytorch','opencv-python-headless','Pillow']}))
    text+=['## Reproduction','','Use an isolated copy of the repository with the same data, archived models and frozen protocol. These commands use the fixed study path in that copy. The training command also performs a one-batch checkpoint reload for each task. Historical results do not establish performance on new patients. The candidate policy and weights must both match the frozen digests.','',
           '```powershell','python scripts/study_v2/finetune_networks.py brain skin pneumonia','python scripts/study_v2/evaluate_networks.py brain skin pneumonia',
           'python scripts/study_v2/network_diagnostics.py brain skin pneumonia','python scripts/study_v2/verify_network_entrypoints.py',
           'python scripts/study_v2/report_networks.py','python -m unittest discover -s tests -v','```','',
           'Paired records, all operating-point counts, confidence intervals, membership, training history, calibration policies, checkpoint weights and SHA-256 digests are stored by task. decisions.csv lists historical criteria and observed outcomes. No independent cohort was scored.']
    (OUT/'RESULTS.md').write_text('\n'.join(text)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
