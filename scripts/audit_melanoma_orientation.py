"""Evaluate orientation averaging as an add-on melanoma review score."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from audit_melanoma_review import (
    OUTPUT, ROOT, RUN, choose_threshold, digest, load_data, measures, probabilities, write_json,
)
from improve_melanoma_review import sweep
from data.datasets import create_dataloaders
from models.checkpoint import load_model


@torch.inference_mode()
def orientation_batch(model, images, temperature, melanoma):
    scores = []
    for turns in range(4):
        rotated = torch.rot90(images, turns, dims=(-2, -1))
        for view in (rotated, rotated.flip(-1)):
            logits = model(view.contiguous()).float().cpu().numpy()
            if not np.isfinite(logits).all():
                raise ValueError('Non-finite Dermoscopy logits')
            scores.append(probabilities(logits, temperature)[:, melanoma])
    return np.mean(scores, axis=0)


def orientation_scores(model, loader, device, temperature, melanoma):
    values, targets = [], []
    for images, labels in loader:
        values.append(orientation_batch(model, images.to(device), temperature, melanoma))
        targets.append(labels.numpy())
    return np.concatenate(values), np.concatenate(targets)


def score_image(image_path):
    from inference.predictor import Predictor
    from preprocessing.preprocess import decode

    policy = json.loads((OUTPUT / 'orientation/policy.json').read_text(encoding='utf-8'))
    checkpoint = ROOT / 'models/saved/skin_efficientnet_b1.pt'
    if policy['checkpoint_sha256'] != digest(checkpoint):
        raise ValueError('Review policy belongs to a different checkpoint')
    predictor = Predictor('skin', checkpoint)
    melanoma = predictor.class_names.index('mel')
    if (policy['manifest_sha256'] != predictor.config['manifest_sha256']
        or policy['temperature'] != predictor.config['calibration']['temperature']
        or policy['melanoma_class'] != melanoma):
        raise ValueError('Review policy does not match the model configuration')
    image = decode(image_path)
    ordinary = predictor.predict_image(image)
    score = float(orientation_batch(predictor.model, predictor._preprocess(image),
                                    policy['temperature'], melanoma)[0])
    threshold = policy['calibration_selected']['threshold']
    print(json.dumps({
        'mode': 'experimental image review', 'seven_class_prediction': ordinary['class'],
        'melanoma_review_flag': ordinary['class_id'] == melanoma or score >= threshold,
        'averaged_melanoma_score': score, 'review_threshold': threshold,
    }, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, help='Apply the frozen research review flag to one image')
    args = parser.parse_args()
    if args.image is not None:
        score_image(args.image)
        return
    output = OUTPUT / 'orientation'
    output.mkdir(exist_ok=True)
    checkpoint = ROOT / 'models/saved/skin_efficientnet_b1.pt'
    source = json.loads((OUTPUT / 'operating_point.json').read_text(encoding='utf-8'))
    data = load_data('skin')
    melanoma = data['class_names'].index('mel')
    cal_predictions = RUN / 'calibration_predictions.npz'
    if (source['manifest_sha256'] != data['manifest_sha256']
        or source['checkpoint_sha256'] != digest(checkpoint)
        or source['calibration_predictions_sha256'] != digest(cal_predictions)
        or source['melanoma_class'] != melanoma):
        raise ValueError('Original flag is not linked to these artifacts')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(4)
    model, config = load_model('skin', checkpoint, device)
    loaders = create_dataloaders('skin', {name: data[name] for name in ('calibration', 'test')},
                                 batch_size=16, img_size=config['input_size'])
    temperature = source['temperature']
    scores, labels = orientation_scores(model, loaders['calibration'], device, temperature, melanoma)
    with np.load(cal_predictions, allow_pickle=False) as prior:
        np.testing.assert_array_equal(labels, prior['labels'])
        predictions = prior['logits'].argmax(axis=1)
    np.testing.assert_array_equal(labels, data['calibration']['labels'])
    choice = choose_threshold(sweep(labels, predictions, scores, melanoma), source['calibration_capacity'])
    print('Calibration orientation candidate:', choice, flush=True)
    policy = {
        'checkpoint_sha256': source['checkpoint_sha256'], 'manifest_sha256': data['manifest_sha256'],
        'calibration_predictions_sha256': digest(cal_predictions),
        'temperature': temperature, 'melanoma_class': melanoma,
        'rule': 'Average the calibrated melanoma score over rotations 0, 90, 180, 270 degrees and their horizontal reflections. Preserve ordinary melanoma calls.',
        'calibration_capacity': source['calibration_capacity'], 'calibration_selected': choice,
    }
    path = output / 'policy.json'
    if path.exists() and policy != json.loads(path.read_text(encoding='utf-8')):
        raise ValueError('The orientation policy has already been frozen')
    write_json(path, policy)
    test_scores, test_labels = orientation_scores(model, loaders['test'], device, temperature, melanoma)
    with np.load(RUN / 'test_predictions.npz', allow_pickle=False) as prior:
        np.testing.assert_array_equal(test_labels, prior['labels'])
        np.testing.assert_array_equal(prior['groups'], data['test']['groups'])
        predictions = prior['calibrated_probabilities'].argmax(axis=1)
    np.testing.assert_array_equal(test_labels, data['test']['labels'])
    result = {
        'population': 'Previously inspected internal test', 'policy_sha256': digest(path),
        **measures(test_labels, predictions, (predictions == melanoma) | (test_scores >= choice['threshold']), melanoma),
    }
    write_json(output / 'internal_replay.json', result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
