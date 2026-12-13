"""Recount the paired cases and render a concise, local study report."""
import argparse
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score
from dense_data import EXPECTED, OUT, ROOT, digest, read


def verify(task, result):
    folder=OUT/task
    lock=read(folder/'frozen.json')
    if (result['frozen']!=digest(folder/'frozen.json') or result['cases']!=digest(folder/'test-cases.npz')
            or digest(folder/'candidate.pt')!=lock['candidate']
            or digest(ROOT/read(folder/'inputs.json')['baseline']['checkpoint'])!=lock['control']):
        raise ValueError('Artifact changed')
    with np.load(folder/'test-cases.npz') as d:
        y=d['y']
        if len(y)!=EXPECTED[task][-1] or len(set(d['id']))!=len(y):
            raise ValueError('Unexpected test cases')
        for arm,m in result['arms'].items():
            z=d[arm+'_logits']
            pred=z[:,0].argmax(1)
            np.testing.assert_array_equal(pred,d[arm+'_p'].argmax(1))
            np.testing.assert_array_equal(confusion_matrix(y,pred),m['confusion_matrix'])
            np.testing.assert_allclose(f1_score(y,pred,average='macro'),m['f1'])
            np.testing.assert_allclose((y==pred).mean(),m['accuracy'])
            if task=='skin':
                policy=lock['policies'][arm]
                votes=z.astype(float)/policy['temperature']
                exp=np.exp(votes-votes.max(2,keepdims=True))
                scores=(exp[:,:,4]/exp.sum(2)).mean(1)
                np.testing.assert_allclose(scores,d[arm+'_mean'])
                flags=(pred==4)
                if arm=='preserve_B1':
                    flags |= d['start_p'].argmax(1)==4
                if policy['threshold'] is not None:
                    flags |= d[arm+'_mean']>=policy['threshold']
                truth=y==4
            else:
                flags=pred==2
                truth=y==2
            np.testing.assert_array_equal(flags,d[arm+'_flags'])
            np.testing.assert_array_equal(confusion_matrix(truth,flags).ravel(),
                                          [m['operating'][k] for k in ('tn','fp','fn','tp')])


def report(task):
    folder=OUT/task
    result=read(folder/'test.json')
    verify(task,result)
    arms=result['arms']
    status=read(folder/'train/status.json')
    policies=read(folder/'frozen.json')['policies']
    skin=task=='skin'
    names=arms['dense']['class_names']
    model='EfficientNet-B1' if skin else 'EfficientNet-B0'
    extra='preserve_B1' if skin else 'specialist'
    header='B1 calls preserved' if skin else 'Offline B0 specialist'
    order=('start','dense',extra)
    lines=['# '+('HAM10000' if skin else 'Retinal OCT')+' • DenseNet-121 comparison','',
           f"Single-seed historical replay of {result['units']:,} cases across {result['groups']:,} "
           +('lesion and duplicate groups.' if skin else 'filename-derived groups.'),
           'No independent clinical confirmation. The project checkpoints and serving rules are unchanged.','',
           f"Validation selected epoch {status['best_epoch']} of {status['last_complete_epoch']} "
           f"at {status['best_metric']:.2%} macro F1. The model used {status['total_steps']:,} AdamW updates.",
           'The evaluation used a calibrated positive scalar temperature and the original class mapping.','']
    if skin:
        lines+=['One index view per lesion on the existing splits gave 4,906 training, 760 validation, '
                '669 calibration and 1,117 test cases. This drops 375 secondary test images. '
                'The existing B1 used secondary training views. Architecture and training exposure both differ.','',
                'Review uses the mean melanoma probability at 0°, 90°, 180° and 270° and retains each '
                'model’s ordinary melanoma calls. The last column also preserves all B1 ordinary melanoma calls. '
                'Threshold selection allowed at most 10 false reviews per 100 non-melanomas. '
                'Accuracy and macro F1 refer to the ordinary seven-class output.','']
    else:
        lines+=['The full OCT manifest provided 77,259 training, 11,119 validation, 11,796 calibration and '
                '975 test images. The current B0 includes prior fine-tuning. The specialist is a separate '
                'offline reference using B0 features. OCT remains withheld.','',
                'DenseNet historical release metrics '+('passed.' if arms['dense']['historical_gates_met'] else 'failed.'),
                'Each class needs 80% recall, calibrated ECE at most 5%, and calibrated NLL and Brier '
                'no higher than the model’s own raw values.','']
    lines += ['## Historical metrics','',f'| Metric | {model} | DenseNet-121 | {header} |','|---|---:|---:|---:|']
    def row(label,fn):
        lines.append('| '+label+' | '+' | '.join(str(fn(arms[k],k)) for k in order)+' |')
    row('Temperature',lambda m,k:round(policies[k]['temperature'],6))
    if skin:
        row('Review threshold',lambda m,k:policies[k]['threshold'])
        for label,field in [('Referred melanomas / 92','tp'),('Missed melanomas','fn'),('False reviews / 1,025','fp'),
                            ('Total reviews','reviews'),('False reviews / 100 non-melanomas','false_per_100_negative'),
                            ('Reviews / 100 lesions','reviews_per_100')]:
            row(label,lambda m,k:round(m['operating'][field],2))
        row('Review sensitivity',lambda m,k:format(m['operating']['sensitivity'],'.2%'))
        row('Within historical budget',lambda m,k:m['budget_met'])
    else:
        row('DRUSEN detected / 231',lambda m,k:m['operating']['tp'])
        row('False DRUSEN calls',lambda m,k:m['operating']['fp'])
        for i,j in ((2,0),(0,2),(2,3),(3,2)):
            row(names[i]+' → '+names[j],lambda m,k:m['confusion_matrix'][i][j])
    for field in ('accuracy','balanced_accuracy','f1','auc_roc'):
        row('Macro F1' if field=='f1' else field.replace('_',' '),lambda m,k:format(m[field],'.2%'))
    for name in names:
        for metric in ('recall','precision'):
            row(name+' '+metric,lambda m,k:format(m['per_class'][name][metric],'.2%'))
    for field in ('ece_10_equal_width_top_label','nll','brier_multiclass_sum'):
        row(field+' raw → calibrated',lambda m,k:f"{m['raw']['calibration'][field]:.5f} → {m['calibration'][field]:.5f}")
    lines+=['','## Paired changes','',
            'Rates are percentage points with 95% paired percentile intervals, 300 group draws and seed 2026. '
            'The target is the melanoma review flag for skin and the DRUSEN class for OCT.','']
    for title,pair in result['paired'].items():
        counts=pair['counts']
        lines+=[f"### {title.replace('_',' ')}",'',
                f"Ordinary classification corrected {counts['ordinary_corrected']} cases and regressed on "
                f"{counts['ordinary_regressed']}. Target decisions recovered {counts['recovered']} positives, "
                f"newly missed {counts['new_misses']}, cleared {counts['cleared_false']} false flags and added "
                f"{counts['new_false']} new false flags.",'','| Metric | Change | 95% interval |','|---|---:|---:|']
        for k,v in pair['delta'].items():
            lo,hi=v['ci95']
            label=names[int(k[-1])]+' recall' if k.startswith('recall_') else k.replace('_',' ')
            lines.append(f"| {label} | {100*v['value']:+.2f} | {100*lo:+.2f} to {100*hi:+.2f} |")
        lines+=['']
    lines+=['## Reproduction','','Run these from the repository root with the archived controls present. '
            'The preparation command regenerates temporary image caches. The trainer resumes or reuses existing '
            'runs. Use a clean study copy for a new fit.','','~~~powershell',
            *[f'python scripts/study_v2/dense_{s}.py {task}' for s in ('data','train','compare','report')],
            '~~~','', 'See test.json for confusion matrices, denominators, raw and calibrated reliability bins, '
            'and paired intervals. The frozen model and policy hashes are in frozen.json.']
    (folder/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Verified',task,'paired decisions and artifacts')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('task',choices=EXPECTED)
    report(parser.parse_args().task)
