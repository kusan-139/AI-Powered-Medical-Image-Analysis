"""Bounded paired continuation from the approved weights. Run from the project root."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch.nn import functional as F

from common import ROOT, V1, checkpoint, csv_out, digest, group, manifest, read, token, write_json
from compare_brain_context import split_partition
from data.datasets import create_dataloaders
from data.manifests import load_data
from evaluation.validated_metrics import probabilities
from features import records
from models.checkpoint import load_model
from mri_misses import scan_scores, summary
from operating_points import chest_threshold
from training.trainer import atomic_save, seed_all, segmentation_loss

OUT = ROOT / 'outputs/network-finetuning/20261211'
DEVICE = torch.device('cuda')
SEED = 2026
BATCH = 8
LIMIT = 1024
EPOCHS = 2
LR = 0.00002


def subset(rows, task):
    part = dict(images=[str(ROOT / r['image_path']) for r in rows],
                labels=[r['label'] for r in rows], rows=rows)
    if task == 'brain':
        part['masks'] = [str(ROOT / r['mask_path']) for r in rows]
    return part


def partitions(data, task):
    if task == 'brain':
        rows = data['val']['rows']
        ids = sorted({r['participant_id'] for r in rows})
        return tuple(split_partition(rows, set(ids[start::2])) for start in (0, 1))
    return tuple(subset(records(task, data, s), task) for s in ('val','calibration'))


def loader(task, part, cfg, split='val'):
    return create_dataloaders(task, {split:part}, batch_size=BATCH, img_size=cfg['input_size'],
                              generator=torch.Generator().manual_seed(SEED))[split]


@torch.inference_mode()
def logits(task, model, part, cfg, rotations=1):
    chunks = []
    for x, _ in loader(task, part, cfg):
        x = x.to(DEVICE)
        chunks.append(torch.stack([model(x.rot90(k,(-2,-1)).contiguous()) for k in range(rotations)], 1).cpu().numpy())
    return np.concatenate(chunks)


def validation(task, model, part, cfg):
    if task == 'brain':
        return summary(scan_scores(model, cfg, part, DEVICE, [.5])[.5])['mean_patient_dice']
    y = np.asarray(part['labels'])
    p = probabilities(logits(task, model, part, cfg)[:,0])
    if task == 'skin':
        return float(f1_score(y, p.argmax(1), average='macro'))
    return float((p[y == 0,1] < chest_threshold(y,p[:,1])).mean())


def train(task, arm, smoke=False):
    seed_all(SEED)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    out = OUT/task/('smoke' if smoke else arm)
    out.mkdir(parents=True, exist_ok=True)
    base = digest(checkpoint(task))
    assert base == read(V1/'baseline_integrity.json')[task]['served_sha256']
    data = load_data(task)
    model, cfg = load_model(task, checkpoint(task), DEVICE)
    # Keep learned normalization buffers and dropout fixed in both arms. Eval mode allows gradients.
    model.eval().requires_grad_(arm == 'network')
    trunk = model.model.encoder if task == 'brain' else model.backbone
    head = model.model.segmentation_head if task == 'brain' else model.classifier[-1]
    head.requires_grad_(True)
    name, probe = next((n,p) for n,p in trunk.named_parameters() if p.ndim == 4)
    initial = probe.detach().clone()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=.0001)
    rows = records(task, data, 'train')
    labels = [r['label'] for r in rows]
    strata = [r['participant_id'] for r in rows] if task == 'brain' else labels
    idx, _ = next(StratifiedShuffleSplit(1,train_size=LIMIT,random_state=SEED).split(labels,strata))
    selected = [rows[i] for i in idx[:BATCH if smoke else LIMIT]]
    part = subset(selected, task)
    batches = loader(task, part, cfg, 'train')
    val, _ = partitions(data,task)
    membership = [dict(role=s,id=token(r['image_path']),cluster=token(group(task,r))) for s,rr in
                  [('train',selected),('validation',val['rows'])] for r in rr]
    csv_out(out/'membership.csv',membership)
    weights = torch.tensor(data.get('class_weights',[]),device=DEVICE,dtype=torch.float32)
    positive_weight = np.sqrt(np.sum(np.array(labels)==0)/max(np.sum(np.array(labels)==1),1)) if task=='pneumonia' else 1.
    history = []
    best = -float('inf')
    for epoch in range(1, (1 if smoke else EPOCHS)+1):
        total = 0.
        for x,y in batches:
            x,y = x.to(DEVICE),y.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z = model(x).float()
                if task=='brain':
                    loss = segmentation_loss(z,y)
                elif task=='skin':
                    loss = F.cross_entropy(z,y,weight=weights)
                else:
                    loss = F.binary_cross_entropy_with_logits(z.flatten(),y.float(),pos_weight=z.new_tensor(positive_weight))
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss')
            loss.backward()
            optimizer.step()
            total += loss.item()*len(x)
        delta = (probe.detach()-initial).norm().item()
        assert bool(delta>0) == (arm=='network')
        score = 0. if smoke else validation(task,model,val,cfg)
        history.append(dict(epoch=epoch,loss=total/len(selected),validation=score,encoder_probe_l2=delta))
        if score>best:
            best, chosen = score, epoch
            atomic_save(model.state_dict(), out/'weights.pt')
        print(task, arm, epoch, history[-1], flush=True)
    model.load_state_dict(torch.load(out/'weights.pt',map_location=DEVICE,weights_only=True))
    with torch.inference_mode():
        assert torch.isfinite(model(x[:1])).all()
    write_json(out/'training.json',dict(task=task, arm=arm, history=history, selected_epoch=chosen, validation=best,
        probe=name, trainable=sum(p.numel() for p in params), train_rows=len(selected), eligible_training=len(rows),
        validation_rows=len(val['rows']), base=base, manifest=digest(manifest(task)), weights=digest(out/'weights.pt'),
        device=torch.cuda.get_device_name(),torch=str(torch.__version__),seed=SEED,training_script=digest(Path(__file__)),
        protocol=digest(OUT/'PROTOCOL.md'),reload=True))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('tasks',nargs='+',choices=['brain','skin','pneumonia'])
    for task in parser.parse_args().tasks:
        for arm,smoke in [('network',True),('network',False),('head',False)]:
            train(task,arm,smoke)
