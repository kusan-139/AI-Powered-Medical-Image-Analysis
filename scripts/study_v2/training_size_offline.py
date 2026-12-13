"""Evaluate or infer using exactly the effective model and operating policy."""
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image

from common import ROOT, digest, manifest, read
from training_size_policy import ACTIVE, RULES
from balanced_eval import apply_rule, operating
from data.manifests import load_data
from evaluation.validated_metrics import classifier_metrics
from features import records
from finetune_networks import DEVICE, subset
from lr_sweep_train import all_logits, start
from mri import evaluate, volumes
from mri_misses import summary
from preprocessing.image_io import read_image
from preprocessing.preprocess import restore_map, transform, validate_image

from models.saved_paths import study_path


def load_effective(task, entry):
    if entry['status']=='withheld':
        raise ValueError(f'{task} is withheld: {entry["reason"]}')
    if entry['status']!='offline_only' or task=='oct':
        raise ValueError('Unsupported offline availability status')
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    chosen = entry['effective']
    expected = entry['starting'] if entry['disposition']=='retain' else entry['validation_winner']
    if chosen!=expected or entry['disposition'] not in ('retain','replace'):
        raise ValueError('Effective model differs from recorded disposition')
    arm, policy = chosen['arm'], chosen['policy']
    bundle = ROOT/policy['artifact']
    if digest(bundle)!=policy['sha256'] or policy['key']!=arm:
        raise ValueError('Calibration artifact differs from the manifest')
    frozen = read(bundle)
    selection_path = bundle.with_name('selection.json')
    if (digest(selection_path)!=entry['selection_sha256'] or frozen['stamp']['selection']!=entry['selection_sha256']
            or frozen['stamp']['manifest']!=digest(manifest(task))):
        raise ValueError('Changed validation selection or data manifest')
    s = read(selection_path)
    if s['selected']!=entry['validation_winner']['arm']:
        raise ValueError('Manifest winner differs from frozen validation winner')
    params = {k:v for k,v in frozen['arms'][arm].items() if k!='grid'}
    if params!=policy['parameters'] or policy['rule']!=RULES[task]:
        raise ValueError('Changed operating policy')
    if task=='skin' and (policy['rotations_degrees']!=[0,90,180,270] or policy['melanoma_index']!=4):
        raise ValueError('Changed melanoma review rule')
    model,cfg,source = start(task)
    path = study_path(ROOT, chosen['checkpoint'])
    ref = entry['starting']
    if source!=study_path(ROOT, ref['checkpoint']) or digest(source)!=ref['sha256'] or ref['sha256']!=s['weights']:
        raise ValueError('Starting weights differ from the validation comparison')
    expected_sha = s['weights'] if arm=='start' else s['trials'][arm]['weights']
    if digest(path)!=expected_sha or chosen['sha256']!=expected_sha:
        raise ValueError('Effective checkpoint digest mismatch')
    models = {}
    if arm!='start':
        if task=='skin':
            models['starting_ordinary'] = model
            model,_,_ = start(task)
        model.load_state_dict(torch.load(path,weights_only=True,map_location=DEVICE))
    models['effective'] = model.eval()
    return models,cfg,params


def classify_offline(task, models, cfg, part, policy):
    z = all_logits(task,models,part,cfg)
    ordinary = z.get('starting_ordinary',z['effective'])[:,0].argmax(1)==4 if task=='skin' else None
    return apply_rule(task,z['effective'],policy,ordinary)


@torch.inference_mode()
def evaluate_selected(task):
    """Replay the current research selection. Keep evaluate_task for archived size trials."""
    from inference.selection import selection, load_selected
    from finetune_networks import loader
    study = selection()
    entry = study['tasks'][task]
    result = dict(task=task, status=entry['status'], evidence=study['evidence'], reason=entry['reason'])
    if entry['status'] == 'withheld':
        return result
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, cfg, entry = load_selected(task, device)
    policy = entry['policy']
    rows = records(task, load_data(task), 'test')
    if len(rows) != entry['n_samples']:
        raise ValueError('Selected test population changed')
    if task == 'brain':
        scans = evaluate(volumes(model,cfg,rows,device), {'effective':('ordinary',policy['threshold'])})
        metrics = summary(scans['effective'])
    else:
        part = subset(rows,task)
        chunks = []
        for images,_ in loader(task,part,cfg):
            x = images.to(device)
            views = [model(x.rot90(angle//90,(-2,-1)).contiguous())
                     for angle in policy.get('rotations_degrees',[0])]
            chunks.append(torch.stack(views,1).float().cpu().numpy())
        z = np.concatenate(chunks)
        if not np.isfinite(z).all():
            raise ValueError('Nonfinite selection logits')
        y = np.asarray(part['labels'])
        p,flags = apply_rule(task,z,policy,np.zeros(len(y),bool))
        metrics = classifier_metrics(y,p,cfg['class_names'])
        metrics['operating'] = operating(y,4 if task=='skin' else 1,flags)
        if task == 'pneumonia':
            metrics['operating']['accuracy'] = float(np.mean(flags == y))
    result.update(units=len(rows), metrics=metrics,
                  loaded={k:entry[k] for k in ('name','checkpoint','sha256','parameters','policy')})
    return result


def evaluate_task(task, decisions_path=ACTIVE):
    study = read(decisions_path)
    entry = study['tasks'][task]
    result = dict(task=task,status=entry['status'],evidence=study['evidence'],reason=entry['reason'])
    if entry['status']=='withheld':
        return result
    models,cfg,policy = load_effective(task,entry)
    rows = records(task,load_data(task),'test')
    if task=='brain':
        scans = evaluate(volumes(models['effective'],cfg,rows,DEVICE),{'effective':('ordinary',policy['threshold'])})
        metrics = summary(scans['effective'])
    else:
        part = subset(rows,task)
        p,flags = classify_offline(task,models,cfg,part,policy)
        y = np.asarray(part['labels'])
        metrics = classifier_metrics(y,p,cfg['class_names'])
        metrics['operating'] = operating(y,4 if task=='skin' else 1,flags)
    result.update(units=len(rows),metrics=metrics,loaded=entry['effective'])
    return result


def predict_offline(task, path, decisions_path=ACTIVE):
    entry = read(decisions_path)['tasks'][task]
    models,cfg,policy = load_effective(task,entry)
    path = Path(path)
    image = read_image(path.read_bytes(),path.name)
    validate_image(image,task,quality=True)
    if task=='brain':
        x = transform(image,task,cfg['input_size'])['image'][None].to(DEVICE)
        with torch.inference_mode():
            mask = (models['effective'](x)[0,0].sigmoid()>=policy['threshold']).cpu().numpy()
        pixels = restore_map(mask.astype(np.uint8)*255,image.shape,cfg['input_size'],nearest=True)
        dest = ACTIVE.parent/'predictions'/(path.stem+'_mask.png')
        dest.parent.mkdir(exist_ok=True,parents=True)
        Image.fromarray(pixels).save(dest)
        return dict(mask=str(dest),threshold=policy['threshold'])
    p,flag = classify_offline(task,models,cfg,dict(images=[str(path)],labels=[0]),policy)
    return dict(ordinary_class=cfg['class_names'][p[0].argmax()],probabilities=p[0].tolist(),
                **{'melanoma_review' if task=='skin' else 'pneumonia_alert':bool(flag[0])},
                policy=entry['effective']['policy'])
