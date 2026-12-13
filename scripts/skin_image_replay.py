"""Attribute the two historical image-budget flags to ordinary confusion pairs."""
import json
import time

import numpy as np
import torch

from audit_melanoma_review import OUTPUT, RUN
from audit_melanoma_orientation import orientation_batch
from operating_points import OUT, ROOT, decode, describe, digest, load_data, load_model, probabilities, score, transform, write_json


def main():
    data = load_data('skin')
    rows = data['test']['rows']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(3)
    path = ROOT/'models/saved/skin_efficientnet_b1.pt'
    model,cfg = load_model('skin',path,device,require_published=True)
    y,z,alt,_ = score('skin',rows,model,cfg,device)
    target = cfg['class_names'].index('mel')
    historical = RUN/'test_predictions.npz'
    with np.load(historical, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['labels'], y)
        np.testing.assert_array_equal(saved['groups'], data['test']['groups'])
        stored = saved['calibrated_probabilities']
    pred = stored.argmax(1)
    temperature = cfg['calibration']['temperature']
    result = dict(population='previously inspected HAM10000 image-level replay',
                  images=len(y), checkpoint_sha256=digest(path),manifest_sha256=data['manifest_sha256'],
                  preprocessing=cfg['preprocessing'], temperature=temperature,arms={},
                  historical_predictions_sha256=digest(historical),
                  fresh_vs_archived_argmax_disagreements=int(sum(pred != z.argmax(1))))
    for key,policy_path,values in [('score', OUTPUT/'operating_point.json',stored[:,target]),
                                   ('orientation',OUTPUT/'orientation/policy.json',alt)]:
        policy = json.loads(policy_path.read_text())
        if (policy['checkpoint_sha256'],policy['manifest_sha256'],policy['temperature']) != (
                digest(path),data['manifest_sha256'],temperature):
            raise ValueError('Image policy differs from model')
        ordinary = pred == target
        flag = ordinary | (values >= policy['calibration_selected']['threshold'])
        added = flag & ~ordinary
        arm = describe(y==target,ordinary,flag,np.array(data['test']['groups']))
        arm['policy_sha256'] = digest(policy_path)
        arm['by_ordinary_prediction'] = {}
        for i,name in enumerate(cfg['class_names']):
            subgroup = pred == i
            arm['by_ordinary_prediction'][name] = dict(melanomas=int(sum(subgroup & (y==target))),
                recovered=int(sum(subgroup & added & (y==target))), additional_nonmelanomas=int(sum(subgroup & added & (y!=target))))
        result['arms'][key] = arm
    # Time serial single-image scoring after warmup; transfer and decoding outside the timed region.
    x = transform(decode(ROOT/rows[0]['image_path']),'skin',cfg['input_size'])['image'][None].to(device)
    durations = []
    for i in range(31):
        with torch.inference_mode():
            start = time.perf_counter()
            model(x).float().cpu()
            end = time.perf_counter()
            orientation_batch(model,x,temperature,target)
            if i:
                durations.append([(end-start)*1000,(time.perf_counter()-end)*1000])
    result['latency_ms'] = dict(device=torch.cuda.get_device_name() if device.type=='cuda' else 'CPU',
        batch=1,repetitions=30,ordinary_p50=float(np.median(durations,axis=0)[0]),
        additional_orientation_p50=float(np.median(durations,axis=0)[1]),
        additional_orientation_p95=float(np.quantile(durations,.95,axis=0)[1]),
        conditions='Warm model, single image, synchronized CPU output, concurrent OCT training. Excludes decoding.')
    write_json(OUT/'skin_image_replay.json',result)


if __name__ == '__main__':
    main()
