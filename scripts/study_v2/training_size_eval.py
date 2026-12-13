"""Calibrate every prespecified arm, freeze its policy, then replay the common cohort."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from training_size import ARMS, OUT, PRIOR, TASKS
from lr_sweep_train import all_logits, development, start
from lr_sweep_eval import mri_threshold, source_policy
from balanced_eval import apply_rule, as_ids, operating
from audit_melanoma_review import choose_threshold
from common import csv_out, digest, manifest, read, write_json
from data.manifests import load_data
from evaluate_networks import skin_scores
from evaluation.validated_metrics import calibration_metrics, classifier_metrics, fit_temperature, probabilities
from features import records
from finetune_networks import DEVICE, subset
from improve_melanoma_review import sweep
from mri import volumes, evaluate
from mri_misses import GRID, scan_scores, summary
from operating_points import chest_threshold


def restore(task, selection, folder):
    models = {}
    for arm in ('start', *ARMS):
        model, cfg, source = start(task)
        assert digest(source) == selection['weights']
        if arm != 'start':
            path = folder/arm/'weights.pt'
            assert digest(path) == selection['trials'][arm]['weights']
            model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
        models[arm] = model.eval()
    return models, cfg


def calibrate(task, models, cfg, cal):
    if task == 'brain':
        grid = {k:{t:summary(rr) for t,rr in scan_scores(m,cfg,cal,DEVICE,GRID).items()} for k,m in models.items()}
        base = grid['start'][.5]
        return {k:dict(threshold=.5 if k == 'start' else mri_threshold(values,base),grid=values)
                for k,values in grid.items()}
    logits = all_logits(task,models,cal,cfg)
    y = np.asarray(cal['labels'])
    policies = {'start':source_policy(task)}
    for arm in ARMS:
        z = logits[arm]
        temp = fit_temperature(z[:,0],y)
        pol = dict(temperature=temp)
        if task == 'pneumonia':
            pol['threshold'] = chest_threshold(y,probabilities(z[:,0],temp)[:,1])
        if task == 'skin':
            ordinary = np.where(logits['start'][:,0].argmax(1)==4,4,z[:,0].argmax(1))
            options = sweep(y,ordinary,skin_scores(z,temp),4)
            feasible = any(r['false_flags_per_100_nonmelanoma']<=10 for r in options)
            pol.update(feasible=feasible,threshold=choose_threshold(options,10)['threshold'] if feasible else None)
        policies[arm] = pol
    return policies


def classify(task, models, cfg, part, policies, folder, split):
    zz = all_logits(task,models,part,cfg)
    ids, groups = as_ids(task,part['rows'])
    y = np.asarray(part['labels'])
    arrays = dict(id=ids,group=groups,y=y)
    target = {'skin':4,'oct':2,'pneumonia':1}[task]
    ordinary = zz['start'][:,0].argmax(1)==4 if task=='skin' else None
    metrics = {}
    for arm, z in zz.items():
        p, flags = apply_rule(task,z,policies[arm],ordinary)
        raw = probabilities(z[:,0])
        cls = p.argmax(1)
        np.testing.assert_array_equal(cls,raw.argmax(1))
        if flags is None:
            flags = cls == target
        if task=='skin':
            assert flags[ordinary | (cls==4)].all()
        metrics[arm] = classifier_metrics(y,p,cfg['class_names'])
        metrics[arm].update(operating=operating(y,target,flags),raw=calibration_metrics(y,raw))
        arrays.update({arm+'_p':p,arm+'_flags':flags,arm+'_logits':z})
    if split=='historical':
        with np.load(PRIOR/task/'historical.npz') as old:
            for key in ('id','y','start_flags'):
                np.testing.assert_array_equal(arrays[key],old[key])
            np.testing.assert_allclose(arrays['start_p'],old['start_p'],atol=1e-6,rtol=1e-6)
    np.savez_compressed(folder/(split+'-cases.npz'),**arrays)
    return metrics


def run_eval(task, output):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    folder = output/task
    s = read(folder/'selection.json')
    data = load_data(task)
    val, cal = development(task,data)
    models, cfg = restore(task,s,folder)
    stamp = dict(selection=digest(folder/'selection.json'),evaluator=digest(Path(__file__)),
                 manifest=digest(manifest(task)),calibration=digest(folder/'calibration.csv'))
    bundle = folder/'frozen.json'
    if not bundle.exists():
        write_json(bundle,dict(stamp=stamp,arms=calibrate(task,models,cfg,cal)))
    frozen = read(bundle)
    assert frozen['stamp']==stamp
    policies = frozen['arms']
    for split,part in [('validation',val),('historical',subset(records(task,data,'test'),task))]:
        if task=='brain':
            metrics = {}
            for arm,model in models.items():
                scans = evaluate(volumes(model,cfg,part['rows'],DEVICE),{arm:('ordinary',policies[arm]['threshold'])},
                                 folder/split/arm)[arm]
                metrics[arm] = summary(scans)
            if split=='historical':
                assert metrics['start']==read(PRIOR/task/'historical.json')['arms']['start']
        else:
            metrics = classify(task,models,cfg,part,policies,folder,split)
        write_json(folder/(split+'.json'),dict(arms=metrics,bundle=digest(bundle)))
    print(task,'evaluated',s['selected'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('tasks',nargs='+',choices=TASKS)
    from training_size_offline import evaluate_task
    for task in parser.parse_args().tasks:
        print(evaluate_task(task)['status'])
