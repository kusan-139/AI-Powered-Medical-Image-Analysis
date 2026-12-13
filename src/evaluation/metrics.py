"""Compatibility helpers using the same explicit repair-v3 metric definitions.

Use run_full_evaluation for calibrated, provenance-bound published reports.
These low-level helpers evaluate supplied models and do not publish artifacts.
"""
from evaluation.validated_metrics import probabilities,classifier_metrics,segmentation_metrics

def evaluate_classifier(model,test_loader,device,num_classes=2,class_names=None,task_name='classification',save_plots=False,use_amp=False,threshold=.5,temperature=1.):
    if threshold != .5: raise ValueError('Repair-v3 uses a prespecified 0.5 threshold')
    from evaluation.evaluator import collect
    names=class_names or [str(i) for i in range(num_classes)]
    model.eval()
    logits,labels=collect(task_name,model,test_loader,device)
    result=classifier_metrics(labels,probabilities(logits,temperature),names)
    result['temperature']=temperature
    result['provenance']='Supplied model; not a published checkpoint-bound evaluation. Use evaluation.evaluator.run_full_evaluation.'
    return result

def evaluate_segmentation(model,test_loader,device,task_name='brain',save_plots=False,use_amp=False,threshold=.5):
    if threshold != .5: raise ValueError('Repair-v3 uses a prespecified 0.5 threshold')
    from evaluation.evaluator import collect
    groups=getattr(test_loader.dataset,'groups',None)
    if not groups or len(groups)!=len(test_loader.dataset): raise ValueError('Verified participant groups are required')
    from torch.utils.data import SequentialSampler
    if not isinstance(test_loader.sampler,SequentialSampler): raise ValueError('Evaluation requires sequential sample/group alignment')
    model.eval()
    return segmentation_metrics(collect('brain',model,test_loader,device),groups)
