"""Fit and freeze a DRUSEN correction before replaying the archived OCT cases."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.nn import functional as F

from oct_rescue_features import SOURCE, STUDY
from oct_pair_specialist import (DEVICE, NAMES, build, head_margins, load_features, offset_logits,
                                 predict, route)
from common import digest, read, write_json
from evaluation.validated_metrics import calibration_metrics, classifier_metrics, fit_temperature, probabilities
from training.trainer import atomic_save, seed_all

OTHERS = np.array([0, 1, 3])
ARMS = ('specialist', 'threshold', 'residual')


def prior(data):
    policy = read(SOURCE/'frozen.json')['policies']['specialist']
    return route(offset_logits(data), head_margins(SOURCE, data['features']), policy['cutoff']) / policy['temperature']


def margin(z):
    return z[:, 2] - z[:, OTHERS].max(axis=1)


def cutoff(z, scores, y):
    alternative = OTHERS[z[:, OTHERS].argmax(axis=1)]
    limits = []
    for c, percent in [(0, 90), (1, 80), (3, 80)]:
        needed = (int((y == c).sum()) * percent + 99) // 100
        possible = np.sort(scores[(y == c) & (alternative == c)])
        if not needed or len(possible) < needed:
            raise ValueError(f'Infeasible safeguard for {NAMES[c]}')
        limits.append(possible[needed - 1])
    negatives = y != 2
    allowed = int(((z.argmax(1) == 2) & negatives).sum()) + 2 * int(negatives.sum()) // 100
    required = int(negatives.sum()) - allowed
    if required > 0:
        limits.append(np.sort(scores[negatives])[required - 1])
    return float(max(limits))


def corrected(z, scores, threshold):
    # Preserve the operating decision after softmax even for a tied order statistic.
    out = z.copy()
    diff = scores - threshold
    gap = np.where(diff > 0, np.maximum(diff, 1e-10), np.minimum(diff, -1e-10))
    out[:, 2] = z[:, OTHERS].max(axis=1) + gap
    np.testing.assert_array_equal(out.argmax(1) == 2, diff > 0)
    return out


def provenance(folder):
    inputs = read(folder/'inputs.json')
    previous = read(SOURCE/'frozen.json')
    checks = [(SOURCE/'frozen.json', inputs['prior']), (SOURCE/'best.pt', previous['weights']),
              (Path(__file__).with_name('oct_pair_specialist.py'), previous['code']),
              (Path(__file__).with_name('oct_pair_features.py'), previous['extractor']),
              (STUDY/'PROTOCOL.md', inputs['protocol']),
              (Path(__file__).with_name('oct_rescue_features.py'), inputs['code']),
              (folder/'negative-cache/extra-features.json', inputs['negative_cache']),
              (SOURCE/'calibration-roles.csv', previous['calibration_roles'])]
    checks.extend((SOURCE/(k+'-features.json'), h) for k, h in previous['feature_inputs'].items())
    for path, expected in checks:
        if digest(path) != expected:
            raise ValueError(f'Artifact changed: {path}')
    return previous


def normalized(features, weights):
    return (torch.as_tensor(features, device=DEVICE) - weights['mean']) / weights['std']


def model(width):
    head = build(width)
    torch.nn.init.zeros_(head[-1].weight)
    torch.nn.init.zeros_(head[-1].bias)
    return head


def train(folder):
    main = load_features(SOURCE, 'train')
    extra = load_features(folder/'negative-cache', 'extra')
    val = load_features(SOURCE, 'val')
    assert not set(main['id']) & set(extra['id'])
    groups = set(main['group']) | set(extra['group'])
    assert not groups & set(val['group'])
    weights = torch.load(SOURCE/'best.pt', map_location=DEVICE, weights_only=True)
    x = normalized(np.concatenate([main['features'], extra['features']]), weights)
    xv = normalized(val['features'], weights)
    y = np.concatenate([main['y'], extra['y']])
    counts = np.bincount(y, minlength=4)
    labels = torch.tensor(y == 2, device=DEVICE, dtype=torch.float32)
    w = np.array([1/6, 1/6, 1/2, 1/6]) * len(y) / counts
    sample_w = torch.tensor(w[y], dtype=torch.float32, device=DEVICE)
    m = torch.tensor(np.concatenate([margin(prior(main)), margin(prior(extra))]), device=DEVICE, dtype=torch.float32)
    zv = prior(val)
    required = int(((val['y'] == 2) & (zv.argmax(1) == 2)).sum())

    def step(head, optimizer, idx):
        optimizer.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(m[idx] + head(x[idx]).flatten(), labels[idx], weight=sample_w[idx])
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite training loss')
        loss.backward()
        optimizer.step()
        return loss.item()

    def init():
        seed_all(2026)
        head = model(x.shape[1])
        return head, torch.optim.AdamW(head.parameters(), lr=.0003, weight_decay=.0001)

    head, optimizer = init()
    idx = np.concatenate([np.flatnonzero(y == c)[:4] for c in range(4)])
    step(head, optimizer, idx)
    assert torch.count_nonzero(head[-1].weight)
    atomic_save(head.state_dict(), folder/'smoke.pt')
    reloaded = model(x.shape[1])
    reloaded.load_state_dict(torch.load(folder/'smoke.pt', map_location=DEVICE, weights_only=True))
    np.testing.assert_array_equal(predict(head, x[idx]), predict(reloaded, x[idx]))

    head, optimizer = init()
    history = []
    best = None
    for epoch in range(1, 31):
        head.train()
        loss = sum(step(head, optimizer, idx) * len(idx) for idx in torch.randperm(len(x)).split(256)) / len(x)
        residual = predict(head, xv)
        scores = margin(zv) + residual
        threshold = cutoff(zv, scores, val['y'])
        pred = corrected(zv, scores, threshold).argmax(1)
        hits = int(((pred == 2) & (val['y'] == 2)).sum())
        f1 = float(f1_score(val['y'], pred, average='macro'))
        gain = hits > required
        if best is None or gain > best[0] or (gain == best[0] and f1 >= best[1] + .002):
            best = gain, f1, epoch
            best_scores = residual.copy()
            atomic_save(dict(head=head.state_dict(), mean=weights['mean'], std=weights['std']), folder/'best.pt')
        history.append(dict(epoch=epoch, loss=loss, provisional_threshold=threshold, drusen_detected=hits, macro_f1=f1))
        print(f'Epoch {epoch}, validation DRUSEN {hits}, macro F1 {f1:.5f}', flush=True)
        if epoch - best[2] >= 6:
            break
    np.testing.assert_array_equal(best_scores, head_margins(folder, val['features']))
    write_json(folder/'training.json', dict(epochs=history, selected=best[2], validation_reference=required,
               early_stopped=epoch-best[2]>=6, classes=counts.tolist(), groups=len(groups), samples=len(y),
               smoke_verified=True, reload_verified=True, seed=2026, device=torch.cuda.get_device_name()))


def freeze(folder):
    data = load_features(SOURCE, 'calibration')
    z = prior(data)
    with (SOURCE/'calibration-roles.csv').open(newline='') as f:
        roles = list(csv.DictReader(f))
    for key in ('id', 'group'):
        np.testing.assert_array_equal([r[key] for r in roles], data[key])
    np.testing.assert_array_equal([int(r['label']) for r in roles], data['y'])
    cut = np.asarray([r['role'] == 'cutoff' for r in roles])
    assert set(r['role'] for r in roles) == {'cutoff', 'temperature'}
    assert not set(data['group'][cut]) & set(data['group'][~cut])
    policies = {}
    calibration = {}
    for arm, score in [('threshold', margin(z)), ('residual', margin(z) + head_margins(folder, data['features']))]:
        threshold = cutoff(z[cut], score[cut], data['y'][cut])
        raw = corrected(z, score, threshold)
        t = fit_temperature(raw[~cut], data['y'][~cut])
        assert t > 0
        np.testing.assert_array_equal(raw.argmax(1), probabilities(raw, t).argmax(1))
        ycut = data['y'][cut]
        pred = raw[cut].argmax(1)
        for c, minimum in [(0, .9), (1, .8), (3, .8)]:
            assert np.mean(pred[ycut == c] == c) >= minimum
        extra_false = int(((pred == 2) & (ycut != 2)).sum()) - int(((z[cut].argmax(1) == 2) & (ycut != 2)).sum())
        assert 100*extra_false <= 2*int((ycut != 2).sum())
        calibration[arm] = {role:classifier_metrics(data['y'][mask], probabilities(raw[mask],t), NAMES)
                            for role,mask in [('cutoff',cut), ('temperature',~cut)]}
        policies[arm] = dict(cutoff=threshold, temperature=t)
    write_json(folder/'calibration.json', calibration)
    write_json(folder/'frozen.json', dict(policies=policies, inputs=digest(folder/'inputs.json'),
               code=digest(Path(__file__)), weights=digest(folder/'best.pt'), training=digest(folder/'training.json'),
               prior=digest(SOURCE/'frozen.json'), protocol=digest(STUDY/'PROTOCOL.md'), status='withheld'))


def replay(folder, split):
    bundle = read(folder/'frozen.json')
    for k, path in [('inputs', folder/'inputs.json'), ('code', Path(__file__)), ('weights', folder/'best.pt'),
                    ('training', folder/'training.json'), ('prior', SOURCE/'frozen.json'), ('protocol', STUDY/'PROTOCOL.md')]:
        assert digest(path) == bundle[k]
    data = load_features(SOURCE, split)
    z = prior(data)
    with np.load(SOURCE/(split+'-scores.npz')) as archived:
        for key in ('id', 'group', 'y'):
            np.testing.assert_array_equal(data[key], archived[key])
        np.testing.assert_allclose(probabilities(z), archived['specialist_p'], rtol=0, atol=1e-12)
    arrays = {k:data[k] for k in ('id', 'group', 'y')}
    results = {}
    for arm in ARMS:
        raw, t = z, 1.
        if arm != 'specialist':
            policy = bundle['policies'][arm]
            score = margin(z)
            if arm == 'residual':
                score += head_margins(folder, data['features'])
            raw = corrected(z, score, policy['cutoff'])
            t = policy['temperature']
        p = probabilities(raw, t)
        np.testing.assert_array_equal(p.argmax(1), raw.argmax(1))
        results[arm] = classifier_metrics(data['y'], p, NAMES)
        results[arm]['raw'] = calibration_metrics(data['y'], probabilities(raw)) if arm!='specialist' else read(SOURCE/(split+'-metrics.json'))['arms'][arm]['raw']
        arrays[arm+'_p'] = p
    write_json(folder/(split+'-metrics.json'), dict(arms=results, bundle=digest(folder/'frozen.json')))
    np.savez_compressed(folder/(split+'-scores.npz'), **arrays)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    folder = parser.parse_args().run
    torch.set_num_threads(2)
    provenance(folder)
    if not (folder/'frozen.json').exists():
        train(folder)
        freeze(folder)
    for split in ('val', 'test'):
        replay(folder, split)
