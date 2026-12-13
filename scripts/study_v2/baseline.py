"""Hash protected artifacts, inventory units, and compare production and evaluation paths."""
from collections import Counter
from importlib import metadata
import platform
import shutil
import sys
import numpy as np
import torch
from common import *
from data.manifests import load_data, load_manifest, inspect_image
from data.datasets import create_dataloaders
from inference.predictor import Predictor
from models.checkpoint import load_model
from preprocessing.image_io import read_image
from preprocessing.preprocess import decode, letterbox, restore_map, validate_image
from evaluation.validated_metrics import probabilities


def protected():
    files = list(V1.rglob('*')) + list((ROOT/'models/saved').glob('*')) + list((ROOT/'outputs/reports').glob('*'))
    for task in TASKS:
        files += list(archive(task).glob('*')) + [manifest(task), manifest_directory(task)/f'{task}_audit.json']
    files += list((ROOT/'models/runs/mri-context').glob('fold-*/center/best.pt'))
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in files if p.is_file()}


def trace(task, data):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if task == 'oct':
        # The published Predictor constructor must reject this checkpoint. Use its real
        # preprocessing/decision methods offline with the staged model explicitly loaded.
        predictor = Predictor.__new__(Predictor)
        predictor.task, predictor.device = task, device
        predictor.model, predictor.config = load_model(task, checkpoint(task), device)
        predictor.img_size = predictor.config['input_size']
        predictor.class_names = predictor.config['class_names']
    else:
        predictor = Predictor(task, checkpoint(task))
    ds = create_dataloaders(task, {'test':data['test']}, img_size=predictor.img_size)['test'].dataset
    archive_scores = np.load(archive(task)/'test_predictions.npz')
    seen, cases = set(), []
    for i,row in enumerate(data['test']['rows']):
        if row['label'] in seen or (task == 'brain' and not row['label']):
            continue
        path = ROOT / row['image_path']
        a = decode(path)
        try:
            validate_image(a, task, quality=True)
        except ValueError:
            continue
        b = read_image(path.read_bytes(), path.name)
        np.testing.assert_array_equal(a,b)
        actual = inspect_image(path)
        assert all(actual[k] == row[k] for k in ('sha256','pixel_sha256','width','height'))
        x,y = ds[i]
        assert torch.equal(x, predictor._preprocess(b)[0].cpu())
        with torch.inference_mode():
            z = predictor.model(x[None].to(device)).float()
        served = predictor.predict_image(b)
        record = dict(id=token(row['image_path']), row=i, reference=row['class'], sha256=actual['sha256'],
                      tensor_max_abs=0, input_shape=list(a.shape), box=letterbox(a,predictor.img_size)[1],
                      contract=predictor.config['preprocessing'])
        if task == 'brain':
            foreground = (z.sigmoid()[0,0]>=predictor.threshold).cpu().numpy()
            recovered = restore_map(foreground.astype('uint8')*255,a.shape,predictor.img_size,nearest=True)
            np.testing.assert_array_equal(served['mask'],recovered)
            record.update(foreground_pixels=int(foreground.sum()),threshold=predictor.threshold,mask_equal=True)
        else:
            scores = probabilities(z.cpu().numpy(),predictor.config['calibration']['temperature'])[0]
            np.testing.assert_allclose(served['probabilities'],scores,rtol=1e-4,atol=1e-5)
            assert served['class']==predictor.class_names[scores.argmax()] and row['class']==data['class_names'][y]
            ref=archive_scores['calibrated_probabilities'][i]
            record.update(display=served['class'],index=int(scores.argmax()),scores=scores.tolist(),
                          archived_max_abs=float(abs(scores-ref).max()),
                          archived_within_tolerance=bool(np.allclose(scores,ref,rtol=1e-4,atol=1e-5)))
        seen.add(row['label'])
        cases.append(record)
        if task=='brain' or len(seen)==len(data['class_names']):
            break
    assert cases
    return cases


def main():
    torch.set_num_threads(3)
    before=STUDY/'protected-before.json'
    fingerprint=protected()
    if '--verify' in sys.argv:
        old=read(before)
        diff=[p for p in old.keys()|fingerprint.keys() if old.get(p)!=fingerprint.get(p)]
        write_json(STUDY/'protected-after.json',dict(files=len(old),changes=diff))
        assert not diff, diff
        return
    if before.exists():
        assert read(before)==fingerprint
    else:
        write_json(before,fingerprint)
    write_json(STUDY/'environment.json',dict(executable=sys.executable,python=sys.version,platform=platform.platform(),
        dependencies=sorted(f'{d.metadata["Name"]}=={d.version}' for d in metadata.distributions()),
        device=torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu',cuda=torch.version.cuda,
        free_bytes=shutil.disk_usage(ROOT).free,root=str(ROOT)))
    expected=read(V1/'baseline_integrity.json')
    for task in TASKS:
        out=run(task)
        policy={'pneumonia':'pneumonia_policy.json','skin':'skin_linked_policy.json','brain':'mri/fold_1_policy.json',
                'oct':None}[task]
        active=manifest(task)
        pairs=[(active, read(manifest_directory(task)/f'{task}_audit.json')['sha256'])]
        if policy:
            pairs += [(checkpoint(task),expected[task]['served_sha256']), (V1/policy,expected[task]['policy_sha256'])]
        else:
            pairs += [(active,'2b9caec2460b5ff889eec87a62221edb64ddb7b8e1a2669e3463fb32dc0f9448'),
                (checkpoint(task),'cdd08aec01fd0da854e932b332088f5291ea31bdf0cc2f190821bb15c68266b3'),
                (archive(task)/'evaluation.json','cc75124fa7e5b368f749dabbd9fcb27dc6fdc994cc9ec79ac6685a0022f99dc4')]
        integrity=[dict(path=p.relative_to(ROOT).as_posix(),actual=digest(p),expected=h) for p,h in pairs]
        write_json(out/'integrity.json',integrity)
        assert all(r['actual']==r['expected'] for r in integrity),task
        rows,audit=load_manifest(task)
        csv_out(out/'membership.csv',(dict(id=token(r['image_path']),cluster=token(group(task,r)),split=r['split'],
                    label=r['label'],exclusion=r.get('exclusion_reason') or '') for r in rows))
        counts={}
        for split in sorted({r['split'] for r in rows}):
            sub=[r for r in rows if r['split']==split]
            counts[split]={}
            for label in sorted({r['class'] for r in sub}):
                volumes=Counter(group(task,r) for r in sub if r['class']==label)
                counts[split][label]=dict(images=sum(volumes.values()),groups=len(volumes),max=max(volumes.values()),
                    median=float(np.median(list(volumes.values()))),top_decile_fraction=sum(sorted(volumes.values(),reverse=True)[:int(np.ceil(len(volumes)/10))])/sum(volumes.values()))
        write_json(out/'split_counts.json',counts)
        data=load_data(task)
        cases=trace(task,data)
        write_json(out/'parity.json',cases)
        print(task,[(r['reference'],r.get('archived_max_abs')) for r in cases],flush=True)

if __name__=='__main__':
    main()
