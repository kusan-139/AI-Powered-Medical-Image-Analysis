"""Compare the preregistered residual to both controls on identical OCT images."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from oct_drusen_rescue import ARMS, NAMES, SOURCE, provenance
from common import csv_out, digest, read, write_json
from evaluate_networks import draws, interval
from report_oct_pair_specialist import measures


def report(folder):
    provenance(folder)
    frozen = digest(folder/'frozen.json')
    training = read(folder/'training.json')
    metrics = read(folder/'test-metrics.json')
    assert metrics['bundle'] == frozen
    with np.load(folder/'test-scores.npz') as d, np.load(SOURCE/'test-scores.npz') as archived:
        y, groups = d['y'], d['group']
        for key in ('id', 'group', 'y'):
            np.testing.assert_array_equal(d[key], archived[key])
        p = {a:archived[a+'_p'] for a in ('start', 'offset')}
        p.update({a:d[a+'_p'] for a in ARMS})
    arms = list(p)
    samples = list(draws(groups))
    def summarize(y, p):
        values = measures(y, p)
        values['false_DRUSEN_per_100_other'] = 100 * np.mean(p[y != 2].argmax(1) == 2)
        return values
    values = {a:summarize(y, p[a]) for a in arms}
    uncertainty = {a:[summarize(y[i], p[a][i]) for i in samples] for a in arms}
    pairs, counts, absolute = [], [], []
    for a in arms:
        for k, v in values[a].items():
            lo, hi = interval([m[k] for m in uncertainty[a]])
            absolute.append(dict(arm=a, metric=k, value=v, lower95=lo, upper95=hi))
    for ref, arm in combinations(arms, 2):
        for k, v in values[arm].items():
            lo, hi = interval([b[k]-a[k] for a,b in zip(uncertainty[ref],uncertainty[arm])])
            pairs.append(dict(candidate=arm, reference=ref, metric=k, delta=v-values[ref][k], lower95=lo, upper95=hi))
        a, b = p[ref].argmax(1), p[arm].argmax(1)
        for c, name in enumerate(NAMES):
            pos = y == c
            counts.append(dict(candidate=arm, reference=ref, label=name, support=int(pos.sum()),
                               recovered=int(sum(pos & (a!=c) & (b==c))), lost=int(sum(pos & (a==c) & (b!=c))),
                               false_calls_cleared=int(sum(~pos & (a==c) & (b!=c))),
                               new_false_calls=int(sum(~pos & (a!=c) & (b==c)))))
    csv_out(folder/'paired-differences.csv', pairs)
    csv_out(folder/'corrections.csv', counts)
    csv_out(folder/'absolute-metrics.csv', absolute)
    val = read(folder/'val-metrics.json')
    decisions = {}
    for arm in ARMS:
        v = values[arm]
        dr = metrics['arms'][arm]
        raw = dr['raw']
        decisions[arm] = dict(recall_target=bool(v['DRUSEN_recall']>=.8), ece_target=bool(v['ECE']<.05),
            jointly=bool(v['DRUSEN_recall']>=.8 and v['ECE']<.05), all_recalls=bool(all(v[n+'_recall']>=.8 for n in NAMES)),
            nll_vs_own_raw=bool(v['NLL']<=raw['nll']), brier_vs_own_raw=bool(v['Brier']<=raw['brier_multiclass_sum']),
            development_gain=bool(val['arms'][arm]['confusion_matrix'][2][2]>training['validation_reference']),
            historical_CNV_floor=bool(v['CNV_recall']>=.9), historical_false_call_cap=bool(
                v['false_DRUSEN_per_100_other']<=values['specialist']['false_DRUSEN_per_100_other']+2))
    write_json(folder/'decision.json', dict(status='withheld', evidence='single-seed historical replay',
               independent_confirmation=False, arms=decisions, images=len(y), filename_groups=len(set(groups)), frozen=frozen,
               early_stopped=training['early_stopped']))
    lines = ['# OCT DRUSEN recovery', '', f'Single-seed historical replay of {len(y)} OCT images in {len(set(groups))} filename-derived groups. OCT remains withheld.',
             '', '| Metric | Starting model | Offset rule | Pair specialist | Threshold only | Trained correction |',
             '|---|---:|---:|---:|---:|---:|']
    for key in values['residual']:
        def fmt(a):
            v = values[a][key]
            if key in ('NLL','Brier','false_DRUSEN_per_100_other'):
                return f'{v:.4f}'
            return f'{v:.2%}'
        lines.append('| '+' | '.join([key,*map(fmt,arms)])+' |')
    for c in range(4):
        lines.append('| True DRUSEN classified as '+' | '.join([NAMES[c], *[str(sum((y==2) & (p[a].argmax(1)==c))) for a in arms]])+' |')
    lines += ['', '## Development and calibration', '',
              f"Training used {training['samples']} images from {training['groups']} filename groups. Counts in CNV, DME, DRUSEN, NORMAL order were {training['classes']}. Validation selected epoch {training['selected']} of {len(training['epochs'])}.",
              '', '| Frozen arm | Validation DRUSEN detected | Historical raw → calibrated ECE | Historical raw → calibrated NLL | Historical raw → calibrated Brier |',
              '|---|---:|---:|---:|---:|']
    for arm in ARMS:
        vm = val['arms'][arm]['confusion_matrix'][2]
        raw, cal = metrics['arms'][arm]['raw'], metrics['arms'][arm]['calibration']
        lines.append(f'| {arm} | {vm[2]}/{sum(vm)} | '+ ' | '.join(
            f'{raw[k]:{fmt}} → {cal[k]:{fmt}}' for k,fmt in [('ece_10_equal_width_top_label','.2%'),('nll','.4f'),('brier_multiclass_sum','.4f')])+' |')
    lines += ['', 'Calibration cutoffs and temperatures were fitted on separate filename groups. The 50 unresolved development/test similarity pairs and repeated use of this historical cohort limit generalization.',
              '', '[Decision gates](decision.json) · [Paired 95% intervals](paired-differences.csv) · [Case corrections and regressions](corrections.csv) · [Reliability and confusion](test-metrics.json) · [Frozen policy](frozen.json)',
              '', '## Reproduction', '', 'From the project root using the archived backbone and specialist artifacts, run these commands with a fresh destination.', '',
              '```powershell', '$run = "outputs/oct-drusen-rescue/reproduction-01"',
              'python scripts/study_v2/oct_rescue_features.py $run', 'python scripts/study_v2/oct_drusen_rescue.py $run',
              'python scripts/study_v2/report_oct_drusen_rescue.py $run', '```', '']
    (folder/'RESULTS.md').write_text('\n'.join(lines), encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    report(parser.parse_args().run)
