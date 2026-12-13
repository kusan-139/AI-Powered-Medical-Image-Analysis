"""Fit a small-target-weighted segmentation head and lock patient-grouped comparisons."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import label

from compare_brain_context import development_fold, split_partition, slice_key
from audit_brain_thresholds import collect_masks
from data.datasets import create_dataloaders
from data.manifests import ROOT, digest, load_data, write_json
from evaluation.validated_metrics import bootstrap_groups
from models.checkpoint import load_model
from training.trainer import build_model, seed_all, segmentation_loss, atomic_save

OUT = ROOT/'outputs/research-v1/mri'
GRID = [.10, .25, .40, .45, .50, .55, .60, .75, .90, 1.01]


def targets3d(masks, numbers):
    # Break connectivity at gaps, without allocating potentially huge missing ranges.
    pieces = np.split(np.arange(len(numbers)), np.flatnonzero(np.diff(numbers) != 1) + 1)
    indices = np.zeros_like(masks, dtype=np.int32)
    count = 0
    for piece in pieces:
        ids, n = label(masks[piece], structure=np.ones((3,3,3)))
        indices[piece] = np.where(ids, ids+count, 0)
        count += n
    return indices, np.bincount(indices.ravel(), minlength=count+1)[1:]


def measure(pred, mask, ids, sizes):
    positive = mask.any((1,2))
    foreground = pred.any((1,2))
    overlap = (pred & mask).any((1,2))
    missed = np.bincount(ids[pred], minlength=len(sizes)+1)[1:] == 0
    return dict(slices=len(mask), positive_slices=int(sum(positive)), empty_positive=int(sum(positive & ~foreground)),
                nonempty_no_overlap=int(sum(positive & foreground & ~overlap)), negative_fp=int(sum(~positive & foreground)),
                lesions=len(sizes), small=int(sum(sizes<100)), missed=int(sum(missed)), missed_small=int(sum(missed & (sizes<100))),
                positive_scans=int(positive.any()), missed_scans=int(positive.any() and not overlap.any()),
                scans=1, intersection=int((pred & mask).sum()), denominator=int(pred.sum()+mask.sum()),
                fp=int((pred & ~mask).sum()))


def loader(subset, split, cfg):
    return create_dataloaders('brain', {split:subset}, batch_size=4, img_size=cfg['input_size'])[split]


def scan_scores(model, cfg, subset, device, thresholds):
    scans = defaultdict(list)
    for i, r in enumerate(subset['rows']):
        scan, number = (r['scan_id'],r['slice_index']) if 'scan_id' in r else slice_key(r['image_path'])
        scans[(r['participant_id'],str(scan))].append((number,i))
    result = {t:[] for t in thresholds}
    for (patient, scan), numbered in scans.items():
        numbers, idx = zip(*sorted(numbered))
        if len(set(numbers)) != len(numbers):
            raise ValueError('Repeated slice index')
        part = {k:[subset[k][i] for i in idx] for k in ['images','masks']}
        p, y = collect_masks(model, loader(part,'val',cfg), device)
        ids, sizes = targets3d(y, numbers)
        for t in thresholds:
            result[t].append(dict(patient=patient, scan=scan, **measure(p>=t, y, ids, sizes)))
    return result


def summary(rows):
    result = {key:sum(r[key] for r in rows) for key in rows[0] if key not in ('patient','scan')}
    patients = sorted({r['patient'] for r in rows})
    dice = []
    for patient in patients:
        sub = [r for r in rows if r['patient']==patient]
        denominator = sum(r['denominator'] for r in sub)
        dice.append(2*sum(r['intersection'] for r in sub)/denominator if denominator else 1.)
    result.update(patients=len(patients), mean_patient_dice=float(np.mean(dice)), p10_patient_dice=float(np.quantile(dice,.1)),
                  mean_fp_per_scan=result['fp']/len(rows))
    return result


def paired(a,b):
    if [(r['patient'],r['scan']) for r in a] != [(r['patient'],r['scan']) for r in b]:
        raise ValueError('Unpaired scan results')
    metrics = {}
    for name in ['missed','missed_small','missed_scans','empty_positive','fp']:
        delta = np.array([y[name]-x[name] for x,y in zip(a,b)])
        metrics[name+'_per_scan'] = dict(mean=float(delta.mean()), **bootstrap_groups(delta,[r['patient'] for r in a],np.mean))
    return metrics


def restore(path, device):
    ck = torch.load(path,map_location='cpu',weights_only=True)
    cfg = ck['task_config']
    model = build_model('brain',cfg,False)
    model.load_state_dict(ck['model_state_dict'])
    return model.to(device).eval(),cfg


def fit(model,cfg,train,device):
    # Only update the output convolution. Keep encoder/decoder and learned normalization fixed.
    model.requires_grad_(False)
    head = model.model.segmentation_head
    head.requires_grad_(True)
    optimizer = torch.optim.AdamW(head.parameters(),lr=1e-4)
    for x,y in loader(train,'train',cfg):
        y = y.to(device)
        z = model(x.to(device)).float()
        area = y.sum((1,2,3))
        small = (area>0) & (area<100)
        dice = 1-(2*(z.sigmoid()*y).sum((1,2,3))+1)/(z.sigmoid().sum((1,2,3))+area+1)
        loss = segmentation_loss(z,y) + .5*(small*dice).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def select(table, cap):
    feasible = [(summary(rows), threshold) for threshold,rows in table.items()]
    return min((r['missed'],r['missed_small'],r['fp'],-t) for r,t in feasible if r['mean_fp_per_scan']<=cap)[-1]*-1


def study(data,device):
    arms = defaultdict(list)
    for i in range(1,4):
        seed_all(42+i)
        fold, outer = development_fold(data,i)
        patients = sorted(set(outer['groups']))
        cal = split_partition(outer['rows'],set(patients[::3]))
        held = split_partition(outer['rows'],set(patients)-set(cal['groups']))
        source = ROOT/f'models/runs/mri-context/fold-{i}/center/best.pt'
        model,cfg = restore(source,device)
        if cfg['manifest_sha256'] != fold['manifest_sha256']:
            raise ValueError('Fold fingerprint differs')
        original = scan_scores(model,cfg,cal,device,GRID)
        cap = 1.05*summary(original[.5])['mean_fp_per_scan']
        center_t = select(original,cap)
        fit(model,cfg,fold['train'],device)
        headpath = OUT/f'fold_{i}_head.pt'
        atomic_save(model.model.segmentation_head.state_dict(),headpath)
        new = scan_scores(model,cfg,cal,device,GRID)
        new_t = select(new,cap)
        policy = dict(fold_sha256=fold['manifest_sha256'], source_sha256=digest(source), head_sha256=digest(headpath),
                      served_sha256=digest(ROOT/'models/saved/brain_unet_resnet34.pt'), preprocessing=cfg['preprocessing'],
                      manifest_sha256=data['manifest_sha256'], calibration_patients=sorted(set(cal['groups'])),
                      evaluation_patients=sorted(set(held['groups'])), fp_cap=cap, head_threshold=new_t, center_threshold=center_t,
                      calibration_grid={arm:{str(t):summary(rows) for t,rows in table.items()} for arm,table in [('center',original),('head',new)]})
        write_json(OUT/f'fold_{i}_policy.json',policy)
        candidate = scan_scores(model,cfg,held,device,[new_t])[new_t]
        model,cfg = restore(source,device)
        center = scan_scores(model,cfg,held,device,set([.5,center_t]))
        for name, rows in [('center',center[.5]),('threshold',center[center_t]),('head',candidate)]:
            arms[name].extend(rows)
        print('Completed MRI fold',i,flush=True)
    write_json(OUT/'folds.json', dict(population='Previously inspected development folds; new reserved calibration subsets',
        summaries={a:summary(rows) for a,rows in arms.items()}, paired={a:paired(arms['center'],arms[a]) for a in ['threshold','head']}, scans=arms))


def final(data, device, external):
    from research_manifest import external_rows, exclusions
    served = ROOT/'models/saved/brain_unet_resnet34.pt'
    model,cfg = load_model('brain',served,device,require_published=True)
    subset = data['test']
    if external:
        rows = external_rows('brain',external)
        subset = dict(rows=rows,images=[r['image_path'] for r in rows],masks=[r['mask_path'] for r in rows])
    baseline = scan_scores(model,cfg,subset,device,[.5])[.5]
    # Fold 1 is fixed in advance for the final paired comparison.
    source = ROOT/'models/runs/mri-context/fold-1/center/best.pt'
    head = OUT/'fold_1_head.pt'
    policy = json.loads((OUT/'fold_1_policy.json').read_text())
    if (digest(source),digest(head),digest(served)) != (policy['source_sha256'],policy['head_sha256'],policy['served_sha256']):
        raise ValueError('MRI policy fingerprint mismatch')
    model,cfg = restore(source,device)
    model.model.segmentation_head.load_state_dict(torch.load(head,map_location=device,weights_only=True))
    t = policy['head_threshold']
    candidate = scan_scores(model,cfg,subset,device,[t])[t]
    write_json(OUT/(f'external_{digest(external)}.json' if external else 'internal_replay.json'),
        dict(population='supplied external scans pending provenance review' if external else 'internal replay',
             screening=exclusions(external) if external else {'excluded_slices':0},
             manifest_sha256=digest(external) if external else data['manifest_sha256'], policy_sha256=digest(OUT/'fold_1_policy.json'),
             baseline=summary(baseline),candidate=summary(candidate),paired=paired(baseline,candidate),scans=[baseline,candidate]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--external', type=Path)
    args = parser.parse_args()
    data = load_data('brain')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(3)
    if not args.external:
        study(data,device)
    final(data,device,args.external)
