"""Validation ranking and offline checkpoint disposition are separate decisions."""
import math
from common import ROOT, digest, read
from training_size import ARMS
from training_size_report import decisions

ACTIVE = ROOT/'outputs/training-size/dynamic/decisions.json'
RULES = {
    'brain':'sigmoid foreground at inclusive threshold',
    'skin':'refer on starting or effective ordinary melanoma call, or mean calibrated melanoma probability across rotations at inclusive threshold',
    'pneumonia':'calibrated pneumonia probability at inclusive threshold',
    'oct':'argmax after positive scalar temperature',
}


def rank_sizes(task, trials, starting, nonmelanomas=None):
    def priorities(v):
        if task=='brain':
            return dict(within_FP_cap=int(v['mean_fp_per_scan']<=1.05*starting['mean_fp_per_scan']),
                        fewer_missed=-v['missed'],fewer_small_missed=-v['missed_small'],
                        mean_patient_Dice=v['mean_patient_dice'],p10_patient_Dice=v['p10_patient_dice'])
        if task=='skin':
            return dict(within_budget=int(100*v['fp']<=10*nonmelanomas),melanomas_detected=v['tp'],
                        fewer_false_reviews=-v['fp'],ordinary_macro_F1=v['macro_f1'])
        if task=='pneumonia':
            return dict(specificity_at_98_sensitivity=v['specificity'],AUROC=v['auc'])
        if task=='oct':
            return dict(macro_F1=v['macro_f1'])
        raise ValueError(task)
    scores = {}
    for arm in ARMS:
        scores[arm] = priorities(trials[arm]['validation'])
        scores[arm]['smaller_training_size'] = -trials[arm]['units']
        if not all(map(math.isfinite,scores[arm].values())):
            raise ValueError('Nonfinite validation metric')
    order = sorted(ARMS,key=lambda k:tuple(scores[k].values()),reverse=True)
    best,second = order[:2]
    metric = next(k for k in scores[best] if scores[best][k]!=scores[second][k])
    return dict(winner=best,runner_up=second,deciding_metric=metric,values=scores,order=order)


def descriptor(task, folder, selection, arm, policies):
    path = ROOT/selection['source'] if arm=='start' else folder/arm/'weights.pt'
    p = {k:v for k,v in policies[arm].items() if k!='grid'}
    result = dict(arm=arm,checkpoint=path.relative_to(ROOT).as_posix(),
                  sha256=selection['weights'] if arm=='start' else selection['trials'][arm]['weights'],
                  policy=dict(artifact=(folder/'frozen.json').relative_to(ROOT).as_posix(),
                              sha256=digest(folder/'frozen.json'),key=arm,parameters=p,rule=RULES[task]))
    if task=='skin':
        result['policy'].update(rotations_degrees=[0,90,180,270],melanoma_index=4,budget_per_100_nonmelanomas=10)
    return result


def decide(task, folder):
    s = read(folder/'selection.json')
    frozen = read(folder/'frozen.json')
    replay = read(folder/'historical.json')
    if (frozen['stamp']['selection']!=digest(folder/'selection.json')
            or replay['bundle']!=digest(folder/'frozen.json')):
        raise ValueError('Replay differs from the frozen selection/policy')
    winner = s['selected']
    checks = decisions(task,winner,s,replay['arms'])
    # Independent confirmation is a release gate. This choice controls offline research only.
    blockers = [r for r in checks if r['criterion']!='independent confirmation' and r['outcome']!='passed']
    if task=='skin' and not frozen['arms'][winner]['feasible']:
        blockers.append(dict(criterion='calibration review budget',reason='mandatory ordinary calls exceed capacity'))
    choice = 'start' if blockers else winner
    reference = descriptor(task,folder,s,'start',frozen['arms'])
    candidate = descriptor(task,folder,s,winner,frozen['arms'])
    return dict(validation_winner=candidate,ranking=s['ranking'],starting=reference,
                effective=reference if blockers else candidate,disposition='retain' if blockers else 'replace',
                status='withheld' if task=='oct' else 'offline_only',
                reason='; '.join(f"{r['criterion']}: {r['reason']}" for r in blockers) if blockers else 'All offline replacement criteria passed',
                criteria=checks,counts=s['counts'],training_actions=s['actions'],
                selection_sha256=digest(folder/'selection.json'),historical_sha256=digest(folder/'historical.json'))
