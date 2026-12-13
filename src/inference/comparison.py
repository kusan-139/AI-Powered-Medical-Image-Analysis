"""Local three-model research comparison. No checkpoint names come from requests."""
import base64
import hashlib
from io import BytesIO
import json
from threading import Lock

import cv2
import numpy as np
import torch

from data.manifests import CLASSES, load_manifest_audit
from inference.predictor import Predictor, encode_mask
from inference.selection import ROOT, selection
from models.checkpoint import model_from_checkpoint
from preprocessing.preprocess import restore_map, validate_image

MANIFEST = ROOT / 'models/research/comparison.json'
FINGERPRINT = 'ee27ac6f950d6ccd63ce3b2e057ce0cf107456047263ff25aae2ddc5d7068a80'
# Avoid competing GPU allocations from concurrent comparison requests.
_lock = Lock()


def roster(task):
    blob = MANIFEST.read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha256(blob).hexdigest() != FINGERPRINT:
        raise ValueError('Comparison manifest or policies changed.')
    return json.loads(blob)[task]


def _verified(path, expected, unpacked_sha256=None):
    blob = (ROOT / path).read_bytes()
    if hashlib.sha256(blob).hexdigest() != expected:
        raise ValueError('Comparison weights do not match the frozen study.')
    if unpacked_sha256:
        # Group bytes by position within each float for lossless compression.
        with np.load(BytesIO(blob), allow_pickle=False) as archive:
            blob = archive['lanes'].T.tobytes() + archive['tail'].tobytes()
        if hashlib.sha256(blob).hexdigest() != unpacked_sha256:
            raise ValueError('Reconstructed checkpoint differs from the study.')
    return torch.load(BytesIO(blob), map_location='cpu', weights_only=True)


def _specialist(features, logits, head, policy):
    """Frozen DRUSEN offset followed by routing inside the CNV/DRUSEN pair."""
    adjusted = logits.double().clone()
    adjusted[:, 2] += policy['drusen_offset']
    if adjusted.argmax(1).item() not in (0, 2):
        return adjusted, None
    z = (features - head['mean']) / head['std']
    margin = head['network'](z).squeeze().double() - policy['cutoff']
    peak = adjusted.max()
    routed = adjusted.clone()
    routed[:, 0] = peak - margin.clamp_min(0)
    routed[:, 2] = peak + margin.clamp_max(0)
    # The winning pair logit is fixed at the peak. Explain the signed decision margin.
    return routed, margin if margin.item() > 0 else -margin


def _overlay(image, spatial, target, size):
    """Grad-CAM on the final spatial features, cropped back through letterboxing."""
    gradient, = torch.autograd.grad(target, spatial)
    weights = gradient.mean(dim=(-2,-1), keepdim=True)
    field = (spatial.detach() * weights).sum(dim=1)[0].relu().cpu().numpy()
    if not np.isfinite(field).all():
        raise ValueError('Non-finite Grad-CAM response.')
    grid = cv2.resize(field, tuple(reversed(size)), interpolation=cv2.INTER_LINEAR)
    heat = restore_map(grid, image.shape, size)
    maximum = float(heat.max())
    if maximum > 0:
        heat /= maximum
    colors = cv2.applyColorMap((heat*255).astype(np.uint8), cv2.COLORMAP_TURBO)
    alpha = (0.65*heat)[..., None]
    pixels = ((1-alpha)*image + alpha*colors[:,:,::-1]).astype(np.uint8)
    return base64.b64encode(encode_mask(pixels)).decode('ascii'), maximum > 0


class ComparisonPredictor(Predictor):
    def __init__(self, task, entry, device):
        self.task, self.selection, self.device = task, entry, device
        ck = _verified(entry['checkpoint'], entry['sha256'], entry.get('unpacked_sha256'))
        self.pair = None
        if 'head_sha256' in entry:
            # The specialist archive stores a fine-tuned B0 state and a separate MLP.
            from training.trainer import build_model
            self.config = dict(backbone=entry['backbone'], num_classes=4, class_names=CLASSES[task],
                               input_size=[224,224], calibration=entry['policy'])
            self.model = build_model(task,self.config,False)
            self.model.load_state_dict(ck['backbone'], strict=True)
            self.model.to(device).eval()
            head = ck['specialist']
            net = torch.nn.Sequential(torch.nn.Linear(len(head['mean']),128),torch.nn.ReLU(),
                                      torch.nn.Dropout(.2),torch.nn.Linear(128,1))
            net.load_state_dict(head['head'], strict=True)
            self.pair = dict(network=net.to(device).eval(), mean=head['mean'].to(device),
                             std=head['std'].to(device))
        else:
            self.model, self.config = model_from_checkpoint(task,ck,device)
        if (self.config['backbone'] != entry['backbone'] or
                self.config.get('calibration',{}).get('temperature') != entry['policy'].get('temperature')):
            raise ValueError('Model or temperature mismatch.')
        self._configure()

    def run(self, image):
        if self.task == 'brain':
            result = self.predict_image(image)
            result['mask_b64'] = base64.b64encode(encode_mask(result.pop('mask'))).decode('ascii')
        else:
            tensor = self._preprocess(image)
            # Gradients need only the last feature map and the classification head.
            with torch.no_grad():
                spatial = self.model.backbone.forward_features(self._study_batch(tensor))
            spatial = spatial.detach().requires_grad_(True)
            features = self.model.backbone.forward_head(spatial)
            logits = self.model.classifier(features)[:1]
            target = None
            if self.pair is not None:
                logits, target = _specialist(features[:1], logits, self.pair, self.selection['policy'])
            result = self._format_prediction(image,tensor,logits)
            idx = result['class_id']
            result['cam_target'] = 'Specialist margin' if target is not None else 'Class score'
            if target is None:
                if self.task == 'pneumonia':
                    target = logits[0,0] if idx == 1 else -logits[0,0]
                else:
                    target = logits[0,idx]
            result['gradcam_b64'],result['has_activation'] = _overlay(image,spatial,target,self.img_size)
        result.update(name=self.selection['name'], model=self.config['backbone'],
                      checkpoint_sha256=self.selection['sha256'], policy=self.selection['policy'])
        if self.pair is not None:
            result['head_sha256'] = self.selection['head_sha256']
        return result


def compare(task, image):
    validate_image(image, task, quality=True)
    entries = roster(task)
    if load_manifest_audit(task)['sha256'] != selection()['tasks'][task]['manifest_sha256']:
        raise ValueError('Dataset differs from the comparison study.')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    with _lock:
        torch.set_num_threads(4)
        results = [ComparisonPredictor(task,entry,device).run(image) for entry in entries]
    return dict(task=task, status='offline_only', results=results)
