"""Explicit metric definitions, development-only calibration, group bootstrap."""
import numpy as np
import torch
from sklearn.metrics import (confusion_matrix, precision_recall_fscore_support,
    roc_auc_score, average_precision_score, log_loss)
from scipy.optimize import minimize_scalar

def probabilities(logits,temperature=1.):
    z=torch.as_tensor(logits,dtype=torch.float64)/temperature
    if z.shape[1]==1:
        p=z.sigmoid().numpy().ravel()
        return np.stack([1-p,p],axis=1)
    return z.softmax(1).numpy()

def calibration_metrics(y,p):
    y=np.asarray(y); p=np.clip(p,1e-12,1-1e-12)
    confidence=p.max(1); correct=(p.argmax(1)==y)
    bins=[]; ece=0.
    edges=np.arange(11)/10
    for low,high in zip(edges[:-1],edges[1:]):
        idx=(confidence>=low)&(confidence<high if high<1 else confidence<=1)
        n=int(idx.sum()); accuracy=float(correct[idx].mean()) if n else None
        score=float(confidence[idx].mean()) if n else None
        if n: ece+=n/len(y)*abs(accuracy-score)
        bins.append({'lower':float(low),'upper':float(high),'count':n,'accuracy':accuracy,'mean_probability':score})
    return {'nll':float(log_loss(y,p,labels=list(range(p.shape[1])))),
            'brier_multiclass_sum':float(np.square(p-np.eye(p.shape[1])[y]).sum(1).mean()),
            'ece_10_equal_width_top_label':ece,'reliability_bins':bins}

def fit_temperature(logits,y):
    objective=lambda log_t: calibration_metrics(y,probabilities(logits,float(np.exp(log_t))))['nll']
    result=minimize_scalar(objective,bounds=(-3,5),method='bounded')
    if not result.success or not np.isfinite(result.fun): raise ValueError('Temperature fit failed')
    temperature=float(np.exp(result.x))
    # Identity is always an admissible calibration baseline.
    return temperature if objective(result.x)<=objective(0.) else 1.

def classifier_metrics(y,p,names):
    y=np.asarray(y,dtype=int); pred=p.argmax(1); k=len(names)
    precision,recall,f1,support=precision_recall_fscore_support(y,pred,labels=range(k),zero_division=0)
    auc=[]; ap=[]
    for i in range(k):
        binary=y==i
        auc.append(float(roc_auc_score(binary,p[:,i])) if 0<binary.sum()<len(y) else None)
        ap.append(float(average_precision_score(binary,p[:,i])) if binary.any() else None)
    result={'n_samples':len(y),'accuracy':float((y==pred).mean()),'f1':float(f1.mean()),'balanced_accuracy':float(recall[support>0].mean()),
            'precision':float(precision.mean()),'recall':float(recall.mean()),'auc_roc':float(np.mean([a for a in auc if a is not None])) if any(a is not None for a in auc) else None,
            'confusion_matrix':confusion_matrix(y,pred,labels=range(k)).tolist(), 'class_names':names,
            'per_class':{name:{'precision':float(precision[i]),'recall':float(recall[i]),'f1':float(f1[i]),'support':int(support[i]),'auroc':auc[i],'average_precision':ap[i]} for i,name in enumerate(names)},
            'calibration':calibration_metrics(y,p),'threshold_policy':'argmax calibrated probabilities; binary threshold fixed a priori at 0.5'}
    if 'mel' in names: result['melanoma_sensitivity']=float(recall[names.index('mel')])
    if 'Pneumonia' in names: result.update(pneumonia_sensitivity=float(recall[1]),pneumonia_specificity=float(recall[0]))
    return result

def segmentation_counts(logits,target,threshold=.5):
    pred=logits.sigmoid()>=threshold; target=target>0.5
    dims=(1,2,3)
    return torch.stack([(pred&target).sum(dims),pred.sum(dims),target.sum(dims),torch.full_like(pred.sum(dims),pred[0].numel())],1).cpu().numpy()

def overlap(counts):
    c=np.asarray(counts,dtype=float); inter,pred,target=c[:,:3].T
    dice=np.divide(2*inter,pred+target,out=np.ones_like(inter),where=pred+target>0)
    iou=np.divide(inter,pred+target-inter,out=np.ones_like(inter),where=pred+target-inter>0)
    return dice,iou

def segmentation_metrics(counts,groups):
    c=np.asarray(counts); d,j=overlap(c); positive=c[:,2]>0; negative=~positive
    patients={}
    for group in sorted(set(groups)):
        idx=np.asarray(groups)==group; total=c[idx].sum(0); pd,pj=overlap(total[None])
        patients[group]={'dice':float(pd[0]),'iou':float(pj[0]),'slices':int(idx.sum()),'foreground_pixels':int(total[2])}
    # Every patient's slices are aggregated first; then each patient has equal weight.
    return {'n_samples':len(c),'dice':float(d.mean()),'iou':float(j.mean()),
            'dice_foreground':float(d[positive].mean()) if positive.any() else None,
            'iou_foreground':float(j[positive].mean()) if positive.any() else None,
            'patient_dice':float(np.mean([v['dice'] for v in patients.values()])),
            'patient_iou':float(np.mean([v['iou'] for v in patients.values()])), 'patients':patients,
            'n_foreground_samples':int(positive.sum()), 'positive_slices_empty_prediction':int((positive&(c[:,1]==0)).sum()),
            'negative_slices_with_false_positive':int((negative&(c[:,1]>0)).sum()),'negative_slices':int(negative.sum()),
            'negative_slice_false_positive_pixel_fraction':float(c[negative,1].sum()/c[negative,3].sum()) if negative.any() else None,
            'pixel_accuracy':float(1-(c[:,1]+c[:,2]-2*c[:,0]).sum()/c[:,3].sum()),
            'conventions':'Binary masks threshold 0.5; both empty Dice/IoU=1; one empty=0. Patient score aggregates all slices before overlap. No lesion matching metric.'}

def bootstrap_groups(values,groups,statistic,repeats=300):
    groups=np.asarray(groups); unique=np.unique(groups); rng=np.random.default_rng(2026)
    positions={g:np.flatnonzero(groups==g) for g in unique}; scores=[]
    for _ in range(repeats):
        idx=np.concatenate([positions[g] for g in rng.choice(unique,len(unique),replace=True)])
        scores.append(statistic(np.asarray(values)[idx]))
    return {'lower':float(np.quantile(scores,.025)),'upper':float(np.quantile(scores,.975)),'method':'95% percentile group bootstrap','replicates':repeats,'groups':len(unique)}
