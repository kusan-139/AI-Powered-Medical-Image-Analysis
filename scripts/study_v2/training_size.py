"""Conventional sampling from nested training sets with an equal optimizer budget."""
import hashlib
import inspect
import math
import shutil
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from lr_sweep_train import OUT as PRIOR, development, start, validate
from balanced_train import compute_loss, probe, stratified
from common import ROOT, csv_out, digest, group, manifest, read, token, write_json
from data.manifests import load_data
from evaluate_networks import table
from features import records
from finetune_networks import BATCH, DEVICE, SEED, loader, subset
from training.trainer import atomic_save, seed_all

OUT = ROOT / 'outputs/training-size/20261212'
ARMS = ('n1024', 'r70', 'r80')
TASKS = ('brain', 'skin', 'pneumonia', 'oct')
LEGACY_RECIPE = '16abafabdb37b46dc3c6ec20e5caa39adbb523421b0336a280da84573194d9e5'


def schedule(size, budget):
    rng = np.random.default_rng(SEED)
    return np.concatenate([rng.permutation(size) for _ in range((budget + size - 1) // size)])[:budget].tolist()


def membership(task, data, val, cal, folder):
    pool = records(task, data, 'train')
    test = records(task, data, 'test')
    roles = dict(pool=pool, validation=val['rows'], calibration=cal['rows'], historical=test)
    for a, b in combinations(roles, 2):
        for key in ('group', 'sha256', 'pixel_sha256'):
            def values(rows):
                return {group(task, r) if key == 'group' else r[key] for r in rows}
            if values(roles[a]) & values(roles[b]):
                raise ValueError(f'{task} {key} overlap crosses {a} and {b}')
    idx = {token(r['image_path']): r for r in pool}
    small = [idx[r['id']] for r in table(PRIOR / task / 'train.csv')]
    if len({r['image_path'] for r in small}) != 1024 or len(small) != 1024:
        raise ValueError('Invalid archived control membership')
    arms = {'n1024': small}
    previous = small
    for name, size in [('r70', round(len(test)*7/3)), ('r80', 4*len(test))]:
        taken = {r['image_path'] for r in previous}
        available = [r for r in pool if r['image_path'] not in taken]
        strata = [group(task, r) if task == 'brain' else r['label'] for r in available]
        previous = previous + stratified(available, strata, size - len(previous))
        arms[name] = previous
    for name, rows in {**roles, **arms}.items():
        csv_out(folder/(name+'.csv'), (dict(id=token(r['image_path']), cluster=token(group(task,r)), label=r['label']) for r in rows))
    return arms, {k:dict(units=len(v),groups=len({group(task,r) for r in v})) for k,v in {**roles, **arms}.items()}


def recipe():
    # Fingerprint the optimizer loop separately from orchestration and file routing.
    body = inspect.getsource(train).split('        opt = torch.optim.AdamW',1)[1].split('        write_json(record',1)[0]
    h = hashlib.sha256((body + inspect.getsource(schedule)).encode())
    for p in ('scripts/study_v2/balanced_train.py','scripts/study_v2/finetune_networks.py',
              'scripts/study_v2/lr_sweep_train.py','src/data/datasets.py','src/preprocessing/preprocess.py',
              'src/models/cnn_classifier.py','src/models/unet_segmentation.py','src/training/trainer.py'):
        h.update(bytes.fromhex(digest(ROOT/p)))
    return h.hexdigest()


def reuse_arm(task, arm, caches, folder, signature, count, model, cfg, val, cap, counts):
    for cache in caches:
        src = cache/task
        try:
            old = read(src/'selection.json')
            saved = read(src/arm/'training.json')
            expected = dict(signature)
            if cache == OUT:
                # Reviewed legacy recipe and archived training script, before output routing changed.
                if signature['recipe'] != LEGACY_RECIPE:
                    continue
                expected.pop('recipe')
                expected['script'] = '713ac8c21b0717c00ca6a94ba1d91751951b79d4716c783cd4f483ff2a8eac95'
            if (old['seed']!=SEED or old['torch']!=str(torch.__version__) or old['counts']!=counts
                    or saved!=old['trials'][arm] or saved['signature']!=expected or saved['units']!=count
                    or saved['updates']!=math.ceil(signature['budget']/BATCH) or saved['encoder_change']<=0
                    or not math.isfinite(saved['train_loss']) or digest(src/arm/'weights.pt')!=saved['weights']):
                continue
            if any(digest(src/(k+'.csv'))!=digest(folder/(k+'.csv')) for k in (arm,'validation','calibration','historical','pool')):
                continue
            model.load_state_dict(torch.load(src/arm/'weights.pt',map_location=DEVICE,weights_only=True))
            if validate(task,{arm:model},val,cfg,cap)[arm]!=saved['validation']:
                continue
            path = folder/arm/'weights.pt'
            path.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(src/arm/'weights.pt',path)
            if digest(path)!=saved['weights']:
                raise ValueError('Checkpoint changed during copy')
            return dict(saved,signature=signature), str((src/arm).relative_to(ROOT))
        except (OSError, KeyError, ValueError, TypeError, EOFError):
            continue
    return None, None


def train(task, output, caches):
    folder = output / task
    folder.mkdir(parents=True, exist_ok=True)
    previous = read(PRIOR/task/'selection.json')
    rate = float(previous['selected'])
    data = load_data(task)
    if digest(manifest(task)) != previous['manifest']:
        raise ValueError('Manifest differs from the previous comparison')
    val, cal = development(task, data)
    arms, counts = membership(task, data, val, cal, folder)
    budget = len(arms['r80'])
    seed_all(SEED)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    model, cfg, source = start(task)
    if digest(source) != previous['initial_sha256']:
        raise ValueError('Starting checkpoint changed')
    ref = validate(task, {'start':model}, val, cfg, None)['start']
    cap = 1.05 * ref['mean_fp_per_scan'] if task == 'brain' else None
    full_counts = np.bincount([r['label'] for r in records(task,data,'train')])
    pos = torch.tensor(np.sqrt(full_counts[0]/full_counts[1]),dtype=torch.float32,device=DEVICE)
    weights = torch.tensor(data.get('class_weights', []),dtype=torch.float32,device=DEVICE)
    trials = {}
    actions = {}
    recipe_sha = recipe()
    for arm, rows in arms.items():
        seed_all(SEED)
        torch.set_num_threads(2)
        path = folder/arm/'weights.pt'
        record = path.with_name('training.json')
        signature = dict(script=digest(Path(__file__)),recipe=recipe_sha,protocol=digest(OUT/'PROTOCOL.md'),ids=digest(folder/(arm+'.csv')),
                         source=previous['initial_sha256'],manifest=previous['manifest'],rate=rate,budget=budget)
        saved, origin = reuse_arm(task,arm,caches,folder,signature,len(rows),model,cfg,val,cap,counts)
        if saved is not None:
            trials[arm] = saved
            actions[arm] = dict(action='reused',source=origin)
            write_json(record,saved)
            print(task,arm,'verified and reused',flush=True)
            continue
        actions[arm] = dict(action='trained')
        model, _, _ = start(task)
        model.eval().requires_grad_(True)
        opt = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=.0001)
        initial = probe(task,model).detach().clone()
        ds = loader(task,subset(rows,task),cfg,'train').dataset
        order = schedule(len(ds),budget)
        assert len(set(order)) == len(ds)
        batches = DataLoader(ds,batch_size=BATCH,sampler=order,pin_memory=True)
        total = seen = 0
        for x, y in batches:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = compute_loss(task, model(x).float(), y, weights, pos)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite loss')
            loss.backward()
            opt.step()
            total += loss.item()*len(x)
            seen += len(x)
        assert seen == budget
        movement = (initial-probe(task,model).detach()).norm().item()
        assert movement > 0
        atomic_save(model.state_dict(),path)
        with torch.inference_mode():
            expected = model(x[:1])
        del model, opt
        model, _, _ = start(task)
        model.load_state_dict(torch.load(path,map_location=DEVICE,weights_only=True))
        with torch.inference_mode():
            torch.testing.assert_close(model(x[:1]),expected,rtol=0,atol=0)
        score = validate(task,{arm:model},val,cfg,cap)[arm]
        trials[arm] = dict(signature=signature,units=len(rows),updates=len(batches),train_loss=total/seen,
                           encoder_change=movement,weights=digest(path),validation=score)
        write_json(record,trials[arm])
        print(task,arm,len(rows),len(batches),score['rank'],flush=True)
    from training_size_policy import rank_sizes
    ranking = rank_sizes(task,trials,ref,nonmelanomas=sum(r['label']!=4 for r in val['rows']))
    selection = dict(task=task,source=str(source.relative_to(ROOT)),weights=digest(source),
                     validation_start=ref,selected=ranking['winner'],ranking=ranking,counts=counts,trials=trials,
                     actions=actions,device=torch.cuda.get_device_name(),torch=str(torch.__version__),seed=SEED,
                     config=dict(batch=BATCH,rate=rate,optimizer='AdamW',weight_decay=.0001,stopping='fixed updates',
                                 presentations=budget,loss_weights=weights.tolist(),positive_weight=float(pos),
                                 normalization='frozen',preprocessing=cfg['preprocessing'],recipe_sha256=recipe_sha))
    write_json(folder/'selection.json',selection)
    return selection


if __name__ == '__main__':
    from training_size_workflow import main
    main()
