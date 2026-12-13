"""Audit case-level decisions and write one comparison report per modality."""
import argparse
import csv
from pathlib import Path
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from d201_data import OUT, ROOT, TASKS, controls, digest, read

ECE='ece_10_equal_width_top_label'
MODEL={'pneumonia':'EfficientNet-B2','oct':'EfficientNet-B0','skin':'EfficientNet-B1'}

from models.saved_paths import study_path


def verify(task,report):
    folder=OUT/task
    lock=read(folder/'frozen.json')
    inputs=read(folder/'inputs.json')
    if report['frozen']!=digest(folder/'frozen.json') or controls(task)!=inputs['controls']:
        raise ValueError('Study identity mismatch')
    if digest(OUT/'PROTOCOL.md')!=inputs['protocol']:
        raise ValueError('Protocol changed')
    for split,part in inputs['counts'].items():
        if digest(folder/(split+'.csv'))!=part['membership']:
            raise ValueError(f'{split} membership changed')
    if task=='brain':
        for key,entry in lock['models'].items():
            if digest(study_path(ROOT, entry['checkpoint']))!=entry['sha256']:
                raise ValueError('MRI checkpoint mismatch')
            with (folder/'replay'/key/'slices.csv').open() as f:
                rows=list(csv.DictReader(f))
            with (folder/'replay'/key/'components.csv').open() as f:
                lesions=list(csv.DictReader(f))
            m=report['arms'][key]
            np.testing.assert_equal([len(rows),len(lesions),sum(int(r['overlap'])==0 for r in lesions),
                sum(int(r['target'])>0 and int(r['pred'])==0 for r in rows),sum(int(r['fp']) for r in rows)],
                [598,19,m['missed'],m['empty_positive'],m['fp']])
        return
    if (digest(folder/'candidate.pt')!=lock['candidate'] or digest(folder/'test-cases.npz')!=report['cases']
            or digest(folder/'cal.npz')!=lock['calibration'] or digest(folder/'inputs.json')!=lock['stamp']['inputs']):
        raise ValueError('Checkpoint or test cases changed')
    with (folder/'test.csv').open() as f:
        rows=list(csv.DictReader(f))
    with np.load(folder/'test-cases.npz') as d:
        y=d['y']
        np.testing.assert_array_equal(d['id'],[r['id'] for r in rows])
        np.testing.assert_array_equal(d['group'],[r['group'] for r in rows])
        np.testing.assert_array_equal(y,[int(r['label']) for r in rows])
        for k,m in report['arms'].items():
            pred=d[k+'_p'].argmax(1)
            if task!='pneumonia':
                np.testing.assert_array_equal(pred,d[k+'_logits'][:,0].argmax(1))
            np.testing.assert_array_equal(confusion_matrix(y,pred),m['confusion_matrix'])
            np.testing.assert_allclose(f1_score(y,pred,average='macro'),m['f1'])
            np.testing.assert_allclose((pred==y).mean(),m['accuracy'])
            flags=d[k+'_flags']
            target=dict(pneumonia=1,skin=4,oct=2)[task]
            if task=='pneumonia':
                np.testing.assert_array_equal(flags,d[k+'_p'][:,1]>=lock['policies'][k]['threshold'])
            if task=='skin':
                if not flags[pred==4].all():
                    raise ValueError('Dropped ordinary melanoma call')
                if k in ('dense','preserve_B1'):
                    p=lock['policies'][k]
                    z=d[k+'_logits']/float(p['temperature'])
                    exp=np.exp(z-z.max(2,keepdims=True))
                    np.testing.assert_allclose((exp[:,:,4]/exp.sum(2)).mean(1),d[k+'_mean'],atol=1e-6)
                    expected=pred==4
                    if k=='preserve_B1':
                        expected|=d['start_p'].argmax(1)==4
                    if p['threshold'] is not None:
                        expected|=d[k+'_mean']>=p['threshold']
                    np.testing.assert_array_equal(flags,expected)
            np.testing.assert_array_equal(confusion_matrix(y==target,flags).ravel(),
                                          [m['operating'][j] for j in ('tn','fp','fn','tp')])


def format_value(x,unit,delta=False):
    sign='+' if delta else ''
    if unit=='percent':
        return format(x*100,sign+'.2f')+(' pp' if delta else '%')
    if unit=='count':
        return format(x,sign+'d')
    return format(x,sign+'.5f')


def table(lines,arms,keys,labels):
    controls=[i for i in range(len(keys)) if i!=2]
    headings=labels+['Δ vs '+labels[i] for i in controls]
    lines.extend(['','| Measure | '+' | '.join(headings)+' |','|---|'+'---:|'*len(headings)])
    def row(label,fn,unit='percent'):
        values=[fn(arms[k]) for k in keys]
        formatted=[format_value(x,unit) for x in values]
        formatted.extend(format_value(values[2]-values[i],unit,True) for i in controls)
        lines.append('| '+label+' | '+' | '.join(formatted)+' |')
    return row


def classification(task,r,lines):
    arms=r['arms']
    keys=['start','d121','dense']
    labels=[MODEL[task],'DenseNet-121','DenseNet-201']
    if task=='oct':
        keys+=['specialist']
        labels+=['B0 specialist']
    if task=='pneumonia':
        folder=OUT/task
        validation=read(folder/'val.json')['arms']
        policies=read(folder/'frozen.json')['policies']
        lines+=['','## Threshold selection','',
                '| Model | Validation specificity at 98% sensitivity on validation | Threshold fitted on calibration |',
                '|---|---:|---:|']
        for k,label in zip(keys,labels):
            lines.append(f"| {label} | {validation[k]['validation_floor']['specificity']:.2%} | {policies[k]['threshold']:.9f} |")
        lines+=['','Only the calibration thresholds are used for the 98% target on replay. '
                'The unprefixed class metrics and macro F1 use ordinary predictions.']
    lines+=['','## Historical replay']
    row=table(lines,arms,keys,labels)
    if task=='pneumonia':
        for k,label in [('fp','False alerts'),('fn','Misses'),('tp','Detected'),('tn','Normals cleared'),
                        ('accuracy','Accuracy'),('sensitivity','Sensitivity'),('specificity','Specificity'),
                        ('balanced_accuracy','Balanced accuracy'),('precision','Precision'),
                        ('pneumonia_F1','Pneumonia F1'),('alert_rate','Alert rate')]:
            row('98% target • '+label,lambda m:m['operating'][k],'count' if len(k)==2 else 'percent')
            row('0.50 • '+label,lambda m:m['ordinary'][k],'count' if len(k)==2 else 'percent')
    else:
        row('Accuracy',lambda m:m['accuracy'])
        row('Balanced accuracy',lambda m:m['balanced_accuracy'])
    for k,name in [('f1','Macro F1'),('auc_roc','AUROC'),('precision','Macro precision'),('recall','Macro recall')]:
        row(name,lambda m:m[k])
    for name in arms['dense']['class_names']:
        for k in ('recall','precision','f1','auroc','average_precision'):
            row(name+' '+k.replace('_',' '),lambda m:m['per_class'][name][k])
    for k,label in [(ECE,'ECE'),('nll','NLL'),('brier_multiclass_sum','Summed Brier')]:
        for phase in ('raw','calibrated'):
            row(phase+' '+label,lambda m:(m['raw'] if phase=='raw' else m)['calibration'][k],
                'percent' if k==ECE else 'score')
    if task=='oct':
        for i,j in [(2,2),(2,0),(2,3),(0,2),(3,2)]:
            row(arms['dense']['class_names'][i]+' → '+arms['dense']['class_names'][j],
                lambda m:m['confusion_matrix'][i][j],'count')
        row('False DRUSEN calls',lambda m:m['operating']['fp'],'count')
        lines+=['','Historical OCT metrics '+('passed.' if arms['dense']['historical_gates_met'] else 'failed.')+
                ' OCT stays withheld. Full-precision gates use 80% recall per class, 5% ECE, and '
                'no increase in NLL or Brier relative to the model’s own raw probabilities.']
    if task=='skin':
        for prefix,section in [('ordinary','Ordinary'),('operating','Four rotations')]:
            for k,label in [('tp','melanomas detected'),('fn','misses'),('fp','false reviews'),('reviews','total reviews')]:
                row(section+' '+label,lambda m:m[prefix][k],'count')
        for title,cols in [('Own ordinary calls',keys),('Also preserve all ordinary B1 calls',
                                                      ['start','d121_preserve','preserve_B1'])]:
            lines+=['','### Four rotations • '+title]
            q=table(lines,arms,cols,labels)
            for k,label in [('tp','Referred melanomas'),('fn','Missed'),('fp','False reviews'),('reviews','All reviews')]:
                q(label,lambda m:m['operating'][k],'count')
            for k in ('sensitivity','specificity'):
                q(k,lambda m:m['operating'][k])
            for k in ('false_per_100_negative','reviews_per_100'):
                q(k.replace('_',' '),lambda m:m['operating'][k],'score')
        lines+=['','Budget ≤10 false reviews per 100 non-melanomas. All rates count lesions once. '
                'B1 originally used secondary training views. Both DenseNets used one index view per group.']
    lines+=['','## Ordinary confusion matrices','',
            'Rows are the reference classes. Columns are the predicted classes.']
    for k,label in zip(keys,labels):
        names=arms[k]['class_names']
        lines+=['','### '+label,'','| Reference | '+' | '.join(names)+' | Support |',
                '|---|'+'---:|'*(len(names)+1)]
        for name,counts in zip(names,arms[k]['confusion_matrix']):
            lines.append('| '+name+' | '+' | '.join(map(str,counts))+' | '+str(sum(counts))+' |')
    lines+=['','## Paired changes','']
    for key,v in r['paired'].items():
        title=key.replace('start',labels[0]).replace('d121','DenseNet-121').replace('specialist','B0 specialist')
        title=title.replace('_at98',' at the 98% target').replace('_at50',' at 0.50')
        title=title.replace('preserve_vs_', 'with B1 calls versus ').replace('_preserve',' with B1 calls')
        lines+=['### DenseNet-201 '+('' if title.startswith('with ') else 'versus ')+title,'',
                ', '.join(f"{k.replace('_',' ')} {x}" for k,x in v['counts'].items())+'.','']
        if task=='pneumonia':
            values={k:(p['paired_difference']['value'],p['paired_difference']['lower'],p['paired_difference']['upper'])
                    for k,p in v['intervals'].items() if k in ('sensitivity','specificity','accuracy','alert_rate')}
        else:
            values={k:(x['value'],*x['ci95']) for k,x in v['delta'].items() if not k.startswith('recall_')}
        lines.extend(f"- {k.replace('_',' ')} {x*100:+.2f} pp ({lo*100:+.2f} to {hi*100:+.2f})"
                     for k,(x,lo,hi) in values.items())
        lines.append('')


def brain(r,lines):
    keys=['efficientnet-b0','densenet121','densenet201','resnet34']
    row=table(lines,r['arms'],keys,['EfficientNet-B0','DenseNet-121','DenseNet-201','ResNet-34'])
    for k in ('mean_patient_dice','p10_patient_dice','patient_iou','dice','iou','dice_foreground',
              'iou_foreground','pixel_accuracy','negative_slice_false_positive_pixel_fraction'):
        row({'dice':'Mean slice Dice','iou':'Mean slice IoU'}.get(k,k.replace('_',' ')),lambda m:m[k])
    for k in ('positive_slices','empty_positive','nonempty_no_overlap','lesions','small','missed','missed_small',
              'missed_scans','negative_fp','fp'):
        row({'negative_fp':'Negative slices with foreground','fp':'Total false positive pixels',
             'missed':'Wholly missed components','missed_small':'Missed small components'}.get(k,k.replace('_',' ')),
            lambda m:m[k],'count')
    row('Mean FP pixels / scan',lambda m:m['mean_fp_per_scan'],'score')
    lines+=['','Each network is a U-Net with the named encoder, threshold 0.5. Dice and IoU are '
            'reported at patient and slice level. The original 17 scans are all positive. No negative-scan '
            'false-alarm rate or improvement over zero missed reference components can be established.','']
    for key,v in r['paired'].items():
        lines+=['### DenseNet-201 versus '+key,'']
        for name in ('mean_dice','p10_dice'):
            x=v[name]
            lines.append(f"- {name} {100*x['value']:+.2f} pp ({100*x['lower']:+.2f} to {100*x['upper']:+.2f})")
        lines+= [f"- Patient Dice improved in {v['patients_improved']} and worsened in {v['patients_worse']}."]
        for k in ('empty_positives','lesions'):
            lines.append(f"- {k.replace('_',' ')} recovered {v[k]['recovered']}, newly missed {v[k]['newly_missed']}.")
        lines.append('')


def report(task):
    folder=OUT/task
    r=read(folder/'test.json')
    verify(task,r)
    info=read(folder/'inputs.json')
    title={'brain':'Brain MRI','pneumonia':'Chest X-ray','skin':'HAM10000 skin lesions','oct':'Retinal OCT'}[task]
    lines=['# '+title+' • DenseNet-201 comparison','',
           f"Single-seed historical replay on {r['units']} examples in {r['groups']} groups. "
           'All differences use DenseNet-201 minus the named control. Intervals are paired 95% '
           'percentile intervals with 300 group resamples and seed 2026. Lower error, miss and false '
           'alert metrics are preferable. No change to serving or release status.','',
           ' | '.join(f"{k} {v['n']} ({v['groups']} groups)" for k,v in info['counts'].items()),'']
    if task=='brain':
        brain(r,lines)
    else:
        status=read(folder/'train/status.json')
        lines.append(f"Selected epoch {status['best_epoch']} of {status['last_complete_epoch']}, "
                     f"validation {status['primary_metric']} {status['best_metric']:.3%}.")
        if task=='pneumonia':
            lines+=['','Thresholds fitted separately on calibration positives. Test sensitivity is observed. '
                    '554 images match an earlier test. The ordinary metrics below use 0.50.']
        classification(task,r,lines)
    lines+=['','See frozen.json for the exact policies and test.json for full-precision values. '
            'Use the project root for the reproduction command.','','~~~powershell',
            f'python scripts/study_v2/d201_study.py {task}',f'python scripts/study_v2/d201_report.py {task}','~~~']
    (folder/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Verified',task,folder/'RESULTS.md')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('tasks',nargs='+',choices=TASKS)
    for task in parser.parse_args().tasks:
        report(task)
