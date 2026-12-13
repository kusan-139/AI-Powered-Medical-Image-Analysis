"""Summarize fixed test operating points and matched changes for the three heads."""
import csv
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score
from train_local_features import OUT
from common import run,read,write_json,digest,checkpoint
from evaluation.validated_metrics import bootstrap_groups


def rows(path):
    with path.open(newline='',encoding='utf-8') as f:
        return list(csv.DictReader(f))


def main():
    text=['# Local medical-image feature training','',
          'All results use previously inspected internal test splits. The training intervention was L2-regularized logistic regression on fixed neural features. The model input contained image features only. Each modality had its own head, validation target and calibration policy.','']
    for task in ('pneumonia','skin','brain'):
        path=OUT/task
        result=read(path/'results.json')
        policy=read(path/'policy.json')
        assert policy['base']==digest(checkpoint(task)) and policy['head']==digest(path/'head.joblib')
        text.extend(['## '+task,'',f"Selected inverse regularization strength C = {policy['selected_C']}. Locked threshold = {policy['threshold']:.6f}.",''])
        if task=='brain':
            text+=['ResNet-34 U-Net decoder activations and the original segmentation logit were extracted on the full slice. The pixel-level classifier trained on 256 uniform pixel draws per training slice (seed 2026). Validation maximized mean patient Dice at 0.50. Separate calibration patients selected the highest mean patient Dice under the 105% baseline FP-pixel cap. The original U-Net had previously used the validation population for weight selection.','',
                   '| Metric | Original U-Net | Trained pixel head |','|---|---:|---:|']
            for k in ['patients','mean_patient_dice','p10_patient_dice','positive_slices','empty_positive','lesions','missed','mean_fp_per_scan']:
                text.append(f"| {k} | {result['baseline'][k]:.4f} | {result['trained'][k]:.4f} |")
            text+=['','All historical test scans are tumor-positive. Scan-level specificity is unmeasurable.','']
            continue
        pred=rows(path/'paired.csv')
        context=rows(run(task)/('test-replay.csv' if task=='pneumonia' else 'test-queues.csv'))
        lookup={r['id']:r for r in context}
        assert len(pred)==len(lookup) and {r['id'] for r in pred}==set(lookup)
        y=np.array([int(r['label']) for r in pred])
        pos=y==(1 if task=='pneumonia' else 4)
        g=np.array([lookup[r['id']]['cluster'] for r in pred])
        trained=np.array([int(r['trained']) for r in pred])
        comparisons={'baseline':np.array([int(r['baseline']) for r in pred])}
        if task=='skin':
            comparisons['frozen_four_rotation']=np.array([int(lookup[r['id']]['four']) for r in pred])
        details={}
        for name,base in comparisons.items():
            delta=trained-base
            details[name]=dict(recovered=int(sum(pos&(delta==1))),regressed=int(sum(pos&(delta==-1))),
                new_fp=int(sum(~pos&(delta==1))),cleared_fp=int(sum(~pos&(delta==-1))),
                sensitivity_change_ci=bootstrap_groups(delta[pos],g[pos],np.mean),
                specificity_change_ci=bootstrap_groups(-delta[~pos],g[~pos],np.mean))
        write_json(path/'paired-changes.json',details)
        text+=['EfficientNet-B2 (chest) or EfficientNet-B1 (skin), with 512-dimensional penultimate features. Chest used cached ordinary-image embeddings. Skin used the first image per verified lesion/duplicate group and fresh ordinary-image embeddings. Selection tested C = 0.001, 0.01, 0.1 and 1, taking the smallest C on ties. Chest selection used specificity at 98% validation sensitivity, and skin used seven-class validation macro F1. Thresholds were fitted on separate calibration rows. The skin review queue includes the served and trained melanoma argmax calls plus the threshold rule.','',
            '| Metric | Served baseline | Trained head |','|---|---:|---:|']
        for k in ('n','accuracy','macro_f1','target_auc','target_average_precision','tp','fn','tn','fp','sensitivity','specificity','precision','flags'):
            a,b=[result[n][k] for n in ('baseline','trained')]
            text.append(f'| {k} | {a:.4f} | {b:.4f} |' if isinstance(a,float) else f'| {k} | {a} | {b} |')
        text+=['','Accuracy and macro F1 use ordinary classification. Sensitivity, specificity, precision and counts use the locked alert/review rule. Paired changes and cluster-resampled intervals are in paired-changes.json.','']
    text+=['## Reproduction','','Run from the repository root with the project Python environment.','','```powershell',
           'python scripts/study_v2/train_local_features.py pneumonia','python scripts/study_v2/train_local_features.py skin',
           'python scripts/study_v2/train_mri_features.py','python scripts/study_v2/report_local_features.py','```','',
           'Each subdirectory contains the trained head, base-checkpoint and manifest digests, selection results, threshold, and test results. The frozen model, transform and fitted scaler are required to reproduce predictions.']
    (OUT/'RESULTS.md').write_text('\n'.join(text)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
