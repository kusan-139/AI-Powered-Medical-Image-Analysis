"""Fit a melanoma reranker on development logits and compare review workloads."""

import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from audit_melanoma_review import (
    OUTPUT, ROOT, RUN, choose_threshold, digest, load_data, measures, probabilities, write_json,
)


def centered_logits(logits):
    logits = np.asarray(logits, dtype=np.float64)
    return logits - logits.mean(axis=1, keepdims=True)


def sweep(labels, predicted, scores, melanoma):
    # Include the existing melanoma calls at every operating point.
    thresholds = np.r_[np.nextafter(scores.max(), np.inf), np.unique(scores)[::-1]]
    return [
        {
            'threshold': float(threshold),
            **measures(labels, predicted, (predicted == melanoma) | (scores >= threshold), melanoma),
        }
        for threshold in thresholds
    ]


def collect_validation_logits(path, data):
    import torch
    from data.datasets import create_dataloaders
    from evaluation.evaluator import collect
    from models.checkpoint import load_model

    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, config = load_model('skin', ROOT / 'models/saved/skin_efficientnet_b1.pt', device)
    loader = create_dataloaders('skin', {'val': data['val']}, batch_size=16,
                                img_size=config['input_size'])['val']
    logits, labels = collect('skin', model, loader, device)
    np.testing.assert_array_equal(labels, data['val']['labels'])
    np.savez_compressed(path, logits=logits, labels=labels, groups=data['val']['groups'])


def main():
    data = load_data('skin')
    melanoma = data['class_names'].index('mel')
    source_path = OUTPUT / 'operating_point.json'
    prior = json.loads(source_path.read_text(encoding='utf-8'))
    checkpoint_hash = digest(ROOT / 'models/saved/skin_efficientnet_b1.pt')
    calibration_path = RUN / 'calibration_predictions.npz'
    if (prior['checkpoint_sha256'] != checkpoint_hash
        or prior['manifest_sha256'] != data['manifest_sha256']
        or prior['calibration_predictions_sha256'] != digest(calibration_path)):
        raise ValueError('Baseline policy provenance does not match the current artifacts')

    val_path = OUTPUT / 'validation_logits.npz'
    val_provenance = OUTPUT / 'validation_logits_provenance.json'
    expected = {'checkpoint_sha256': checkpoint_hash, 'manifest_sha256': data['manifest_sha256']}
    if not val_path.exists():
        collect_validation_logits(val_path, data)
        write_json(val_provenance, {**expected, 'logits_sha256': digest(val_path)})
    if json.loads(val_provenance.read_text(encoding='utf-8')) != {
        **expected, 'logits_sha256': digest(val_path),
    }:
        raise ValueError('Validation logits do not match the current artifacts')
    with np.load(val_path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['labels'], data['val']['labels'])
        np.testing.assert_array_equal(saved['groups'], data['val']['groups'])
        z_val = centered_logits(saved['logits'])
        y_val = saved['labels']
    eligible = z_val.argmax(axis=1) != melanoma
    scaler = StandardScaler().fit(z_val[eligible])
    reranker = LogisticRegression(C=1.0, max_iter=1000).fit(
        scaler.transform(z_val[eligible]), y_val[eligible] == melanoma)

    def scores_for(logits):
        p = probabilities(logits, prior['temperature'])
        z = centered_logits(logits)
        return p.argmax(axis=1), {
            'calibrated_melanoma_score': p[:, melanoma],
            'melanoma_logit_margin': z[:, melanoma] - np.max(np.delete(z, melanoma, axis=1), axis=1),
            'fitted_reranker': reranker.decision_function(scaler.transform(z)),
        }

    with np.load(calibration_path, allow_pickle=False) as saved:
        y_cal = saved['labels']
        pred_cal, cal_scores = scores_for(saved['logits'])
    np.testing.assert_array_equal(y_cal, data['calibration']['labels'])
    operating_curves = {
        name: sweep(y_cal, pred_cal, scores, melanoma) for name, scores in cal_scores.items()
    }
    capacity = prior['calibration_capacity']
    same_budget = {name: choose_threshold(curve, capacity) for name, curve in operating_curves.items()}
    winner = min(same_budget, key=lambda name: (-same_budget[name]['melanomas_flagged'],
                                               same_budget[name]['false_flags'], name))
    # Prespecify an exploratory high-sensitivity option and quantify its workload separately.
    sensitivity_target = .90
    high_options = [
        (name, row) for name, curve in operating_curves.items() for row in curve
        if row['melanoma_sensitivity'] >= sensitivity_target
    ]
    high_name, high = min(high_options, key=lambda item: (item[1]['false_flags'],
                              -item[1]['melanomas_flagged'], item[0], -item[1]['threshold']))
    output = OUTPUT / 'followup'
    output.mkdir(exist_ok=True)
    policy_path = output / 'policy.json'
    policy = {
        'purpose': 'Offline research replay; independent cohort pending',
        'checkpoint_sha256': checkpoint_hash, 'manifest_sha256': data['manifest_sha256'],
        'original_policy_sha256': digest(source_path), 'validation_logits_sha256': digest(val_path),
        'calibration_predictions_sha256': digest(calibration_path),
        'melanoma_index': melanoma, 'temperature': prior['temperature'],
        'reranker_fit': {
            'partition': 'validation images with non-melanoma argmax',
            'training_images': int(eligible.sum()), 'melanomas': int((y_val[eligible] == melanoma).sum()),
            'centered_logit_means': scaler.mean_.tolist(), 'centered_logit_scales': scaler.scale_.tolist(),
            'coef': reranker.coef_[0].tolist(), 'intercept': float(reranker.intercept_[0]),
        },
        'same_budget_capacity': capacity, 'same_budget_comparison': same_budget,
        'same_budget_selected': {'score': winner, **same_budget[winner]},
        'high_sensitivity_calibration_target': sensitivity_target,
        'high_sensitivity_selected': {'score': high_name, **high},
    }
    if policy_path.exists() and json.loads(policy_path.read_text(encoding='utf-8')) != policy:
        raise ValueError('The operating rules have already been frozen')
    write_json(policy_path, policy)

    test_path = RUN / 'test_predictions.npz'
    with np.load(test_path, allow_pickle=False) as saved:
        y_test = saved['labels']
        np.testing.assert_array_equal(y_test, data['test']['labels'])
        np.testing.assert_array_equal(saved['groups'], data['test']['groups'])
        pred, test_scores = scores_for(saved['raw_logits'])
        np.testing.assert_array_equal(pred, saved['calibrated_probabilities'].argmax(axis=1))
    baseline = pred == melanoma
    options = {
        'original_review_flag': ('calibrated_melanoma_score', prior['calibration_selected']['threshold']),
        'same_budget': (winner, same_budget[winner]['threshold']),
        'high_sensitivity': (high_name, high['threshold']),
    }
    result = {
        'population': 'Previously inspected internal test',
        'policy_sha256': digest(policy_path), 'test_predictions_sha256': digest(test_path),
        'seven_class_accuracy': float((pred == y_test).mean()),
        'seven_class': measures(y_test, pred, baseline, melanoma),
    }
    for name, (score, threshold) in options.items():
        flagged = baseline | (test_scores[score] >= threshold)
        result[name] = measures(y_test, pred, flagged, melanoma)
    write_json(output / 'internal_replay.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
