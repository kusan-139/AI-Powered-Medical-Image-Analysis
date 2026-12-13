"""Development-only calibration, test evaluation, and traceable publication."""
import json
from pathlib import Path
import time
import numpy as np
import torch
from models.saved_paths import PUBLISHED
from data.manifests import ROOT,VERSION,load_data,write_json,digest
from data.datasets import create_dataloaders
from models.checkpoint import load_model
from evaluation.validated_metrics import (probabilities,fit_temperature,classifier_metrics,calibration_metrics,
    segmentation_counts,segmentation_metrics,bootstrap_groups)

def collect(task,model,loader,device):
    logits=[]; labels=[]; counts=[]
    with torch.inference_mode():
        for x,y in loader:
            z=model(x.to(device)).float()
            if not torch.isfinite(z).all(): raise ValueError('Nonfinite evaluation logits')
            if task=='brain': counts.append(segmentation_counts(z,y.to(device)))
            else: logits.append(z.cpu().numpy()); labels.append(y.numpy())
    return np.concatenate(counts) if task=='brain' else (np.concatenate(logits),np.concatenate(labels))

def calibrate_task(task, *, output_dir=None):
    from training.trainer import atomic_save, run_directory
    out=Path(output_dir) if output_dir is not None else run_directory(task)
    source=out/'best.pt'
    if task == 'oct':
        from evaluation.oct_release import completed_status
        status = completed_status(out)
        best = torch.load(source, map_location='cpu', weights_only=True)
        if best['epoch'] != status['best_epoch'] or best['history'][-1]['val_metric'] != status['best_metric']:
            raise ValueError('OCT selected checkpoint differs from training history')
        del best
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(4)
    model,cfg=load_model(task,source,device,require_calibration=False)
    data=load_data(task)
    calibration={'method':'none; segmentation threshold fixed a priori','threshold':.5}
    if task!='brain':
        loader=create_dataloaders(task,data,batch_size=16,img_size=cfg['input_size'])['calibration']
        z,y=collect(task,model,loader,device)
        temperature=fit_temperature(z,y)
        calibration={'method':'scalar temperature NLL','temperature':temperature,'split':'calibration',
                     'manifest_sha256':data['manifest_sha256'],'n_samples':len(y),'groups':len(set(data['calibration']['groups'])),
                     'source_checkpoint_sha256':digest(source),'raw':calibration_metrics(y,probabilities(z)),
                     'calibrated':calibration_metrics(y,probabilities(z,temperature))}
        np.savez_compressed(out/'calibration_predictions.npz',logits=z,labels=y)
        cfg['calibration']=calibration
    write_json(out/'calibration.json',calibration)
    status=json.loads((out/'status.json').read_text(encoding='utf-8'))
    if status['status']=='smoke only' or 'failure' in status['status']: raise ValueError('Cannot publish failed or smoke model')
    artifact={'pipeline_version':VERSION,'task':task,'task_config':cfg,'model_state_dict':model.cpu().state_dict(),
              'training_status':status,'source_checkpoint_sha256':digest(source),'evaluation_status':'pending'}
    atomic_save(artifact,out/'candidate.pt')
    print(task,'calibration ready',calibration.get('temperature'),flush=True)
    return calibration

def run_full_evaluation(task='pneumonia',model_path=None,save_report=True,use_amp=False,*,output_dir=None):
    from training.trainer import atomic_save, run_directory
    torch.set_num_threads(4)
    out=Path(output_dir) if output_dir is not None else run_directory(task)
    candidate=Path(model_path) if model_path else out/'candidate.pt'
    if task == 'oct':
        from evaluation.oct_release import completed_status
        status = completed_status(out)
        staged = torch.load(candidate, map_location='cpu', weights_only=True)
        if (staged.get('training_status') != status or staged.get('source_checkpoint_sha256') != digest(out/'best.pt')
                or staged['task_config']['calibration'] != json.loads((out/'calibration.json').read_text())):
            raise ValueError('Staged OCT model differs from selected checkpoint or calibration')
        del staged
    try:
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model,cfg=load_model(task,candidate,device)
        data=load_data(task)
        loaders=create_dataloaders(task,data,batch_size=8 if task=='brain' else 16,img_size=cfg['input_size'])
    except (ValueError,FileNotFoundError) as error: return {'error':str(error)}
    if task == 'oct':
        lock = dict(checkpoint_sha256=digest(candidate), manifest_sha256=data['manifest_sha256'],
                    source_checkpoint_sha256=digest(out/'best.pt'), calibration_sha256=digest(out/'calibration.json'),
                    preprocessing=cfg['preprocessing'], class_names=cfg['class_names'], decision='argmax',
                    protocol_sha256=digest(ROOT/'docs/OPERATING_POINTS_V1.md'))
        lock_path = out/'test_policy_v1.json'
        if lock_path.exists() and json.loads(lock_path.read_text()) != lock:
            raise ValueError('A different OCT policy was already frozen for this provider test')
        write_json(lock_path,lock)
    start=time.monotonic()
    collected=collect(task,model,loaders['test'],device)
    if task=='brain':
        counts=collected
        result=segmentation_metrics(counts,data['test']['groups'])
        baseline=counts.copy(); baseline[:,:2]=0
        result['empty_mask_baseline']=segmentation_metrics(baseline,data['test']['groups'])
        patient_values=np.array([v['dice'] for v in result['patients'].values()])
        result['patient_dice_interval']=bootstrap_groups(patient_values,list(result['patients']),lambda a:float(a.mean()))
        np.savez_compressed(out/'test_predictions.npz',counts=counts,groups=np.array(data['test']['groups']))
    else:
        z,y=collected; raw=probabilities(z); p=probabilities(z,cfg['calibration']['temperature'])
        result=classifier_metrics(y,p,cfg['class_names']); result['raw']=classifier_metrics(y,raw,cfg['class_names'])
        majority=int(np.bincount(data['train']['labels']).argmax())
        base=np.zeros_like(p); base[:,majority]=1
        result['majority_class_baseline']=classifier_metrics(y,base,cfg['class_names'])
        values=np.column_stack([y,p.argmax(1)])
        def macro(a):
            from sklearn.metrics import f1_score
            return float(f1_score(a[:,0],a[:,1],labels=range(len(cfg['class_names'])),average='macro',zero_division=0))
        result['macro_f1_interval']=bootstrap_groups(values,data['test']['groups'],macro)
        result['accuracy_interval']=bootstrap_groups(values,data['test']['groups'],lambda a:float((a[:,0]==a[:,1]).mean()))
        if task == 'oct':
            matrix = np.asarray(result['confusion_matrix'])
            result['row_normalized_confusion_matrix'] = (matrix / matrix.sum(1, keepdims=True).clip(min=1)).tolist()
            groups = np.asarray(data['test']['groups'])
            for i, name in enumerate(cfg['class_names']):
                mask = y == i
                result['per_class'][name]['recall_interval'] = bootstrap_groups(
                    (p.argmax(1)[mask] == i), groups[mask], np.mean) if mask.any() else None
            errors = sorted(((int(matrix[i,j]), cfg['class_names'][i], cfg['class_names'][j])
                             for i,j in np.ndindex(matrix.shape) if i != j), reverse=True)
            result['largest_off_diagonal'] = errors[:3]
        np.savez_compressed(out/'test_predictions.npz',raw_logits=z,raw_probabilities=raw,calibrated_probabilities=p,labels=y,groups=np.array(data['test']['groups']))
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(9,4))
        for ax,scores,title in zip(axes,[raw,p],['Raw','Development calibrated']):
            bins=calibration_metrics(y,scores)['reliability_bins']; used=[b for b in bins if b['count']]
            ax.plot([0,1],[0,1],'--',color='gray'); ax.plot([b['mean_probability'] for b in used],[b['accuracy'] for b in used],'o-')
            ax.set(xlim=(0,1),ylim=(0,1),xlabel='Mean model probability',ylabel='Observed accuracy',title=title)
        fig.tight_layout(); fig.savefig(out/'reliability.png',dpi=150); plt.close(fig)
    result.update(task=task,pipeline_version=VERSION,manifest_sha256=data['manifest_sha256'],preprocessing=cfg['preprocessing'],
                  evaluation_population={
                      'pneumonia': 'Deduplicated provider test; overlaps the previous chest test',
                      'oct': 'Deduplicated provider test',
                  }.get(task, 'Repaired internal test (previously inspected)'),
                  independent_unit='participant' if task=='brain' else ('lesion/verified duplicate group; patient linkage unknown' if task=='skin' else 'provider filename patient and exact-image group'),
                  training_status=json.loads((out/'status.json').read_text(encoding='utf-8')),eval_time_s=time.monotonic()-start,
                  limitations=['No external validation','Dataset acquisition and population bias remain','Probability is not diagnostic certainty'])
    if save_report:
        if task == 'oct':
            from evaluation.oct_release import passes
            result.update(checkpoint_sha256=digest(candidate), backbone=cfg['backbone'],
                          policy_sha256=digest(lock_path), protocol_sha256=lock['protocol_sha256'],
                          source_checkpoint_sha256=digest(out/'best.pt'), calibration_policy=cfg['calibration'],
                          calibration_sha256=digest(out/'calibration.json'), reliability_sha256=digest(out/'reliability.png'))
            result['meets_research_criteria'] = passes(result)
            write_json(out/'evaluation.json', result)
            print('Staged OCT report', digest(out/'evaluation.json'), flush=True)
            return result
        if output_dir is not None:
            result['checkpoint_sha256']=digest(candidate)
            write_json(out/'evaluation.json',result)
            return result
        artifact=torch.load(candidate,map_location='cpu',weights_only=True)
        artifact['evaluation_status']='evaluated_internal_test'
        saved=ROOT/'models/saved'/PUBLISHED[task]
        atomic_save(artifact,saved)
        result['checkpoint_sha256']=digest(saved); result['model_path']=str(saved)
        report=ROOT/'outputs/reports'/f"{task}_eval_{out.parent.name.replace('-', '_')}.json"
        write_json(report,result)
        write_json(ROOT/'models/research'/f'{task}_model.json',{'pipeline_version':VERSION,'checkpoint_sha256':digest(saved),
                   'manifest_sha256':data['manifest_sha256'],'backbone':cfg['backbone'],'best_val_metric':result['training_status']['best_metric'],
                   'training_status':result['training_status']['status'],'report':str(report)})
        write_json(out/'evaluation.json',result)
        history=json.loads((out/'history.json').read_text(encoding='utf-8'))
        history_path=ROOT/'outputs/plots'/f'{task}_history.json'
        write_json(history_path,{key:[h[key] for h in history] for key in ['train_loss','val_loss','train_metric','val_metric']})
        write_json(ROOT/'outputs/plots'/f'{task}_history_provenance.json',{'checkpoint_sha256':digest(saved),'history_sha256':digest(history_path)})
        from evaluation.plots import save_figures
        save_figures(task,model,loaders['test'],data,cfg,result,history,out)
    print(task,'evaluation',json.dumps({k:result.get(k) for k in ['accuracy','f1','balanced_accuracy','patient_dice','dice_foreground']}),flush=True)
    return result
