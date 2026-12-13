"""Single-image classification and segmentation with saved PyTorch models."""

from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from models.saved_paths import PUBLISHED
from models.checkpoint import load_model
from preprocessing.image_io import read_image
from preprocessing.preprocess import transform, validate_image, restore_map
from utils.logger import get_logger

logger = get_logger("Predictor")

CLASS_MAPS = {
    "pneumonia": ["Normal", "Pneumonia"],
    "oct": ["CNV", "DME", "DRUSEN", "NORMAL"],
    "skin": ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"],
    "brain": ["Background", "Tumor"],
}


class Predictor:
    def __init__(self, task: str = "pneumonia", model_path=None, *, offline=False):
        if task not in CLASS_MAPS:
            raise ValueError(f"Unknown task: {task}")
        self.task = task
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.set_num_threads(4)
        path = Path(model_path or Path("models/saved") / PUBLISHED[task])
        self.selection = None
        if offline:
            if model_path is not None:
                raise ValueError("Offline inference uses the pinned selection")
            from inference.selection import load_selected
            self.model, self.config, self.selection = load_selected(task, self.device)
        else:
            self.model, self.config = load_model(task, path, self.device, require_published=True)
        self._configure()

    def _configure(self):
        task = self.task
        self.img_size = tuple(self.config.get("input_size", (256, 256) if task == "brain" else (224, 224)))
        self.class_names = self.config.get("class_names", CLASS_MAPS[task])
        self.threshold = self.config.get("threshold", 0.5)
        if self.selection:
            self.threshold = self.selection['policy'].get('threshold')

    def predict(self, image_path: str, generate_gradcam: bool = True) -> dict:
        path = Path(image_path)
        image = read_image(path.read_bytes(), path.name)
        result = self.predict_image(image)
        if self.task == "brain":
            mask_path = Path("outputs/predictions") / f"{path.stem}_mask.png"
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(result.pop("mask")).save(mask_path)
            result["mask_path"] = str(mask_path)
        elif generate_gradcam:
            self.add_gradcam(image, result, Path("outputs/gradcam") / f"{path.stem}_gradcam.png")
        return result

    def _study_batch(self, tensor):
        # cuDNN selects different kernels at N=1. Match the archived classifier
        # replay shapes with identical copies and read only row zero, never average.
        if self.selection and self.task != 'brain' and tensor.is_cuda:
            return tensor.repeat(16 if self.task == 'pneumonia' else 8, 1, 1, 1)
        return tensor

    def predict_image(self, image: np.ndarray) -> dict:
        validate_image(image, self.task, quality=True)
        tensor = self._preprocess(image)
        with torch.inference_mode():
            outputs = self.model(self._study_batch(tensor))[:1].float()
        return self._format_prediction(image, tensor, outputs)

    def _format_prediction(self, image, tensor, outputs):
        with torch.inference_mode():
            outputs = outputs.detach()
            if not torch.isfinite(outputs).all():
                raise ValueError("The model returned non-finite predictions.")
            if self.task == "brain":
                probabilities = outputs[0, 0].sigmoid()
                foreground = probabilities >= self.threshold
                mean_foreground_score = probabilities[foreground].mean().item() if foreground.any() else None
                mask = foreground.cpu().numpy()
                height, width = image.shape[:2]
                pixels = restore_map(mask.astype(np.uint8) * 255, image.shape, self.img_size, nearest=True)
                return {
                    "task": self.task,
                    "mask": pixels,
                    "foreground_fraction": float(np.count_nonzero(pixels) / pixels.size),
                    "mean_foreground_score": mean_foreground_score,
                }
            from evaluation.validated_metrics import probabilities as class_probabilities
            logits = outputs.cpu().numpy()
            probs = class_probabilities(logits, self.config['calibration']['temperature'])[0]
            raw_probs = class_probabilities(logits)[0]
            cls = int(probs.argmax())
            extra = {}
            if self.selection:
                extra.update(ordinary_class=self.class_names[cls], policy=self.selection['policy'])
                if self.task == 'pneumonia':
                    extra['pneumonia_alert'] = bool(probs[1] >= self.threshold)
                elif self.task == 'skin':
                    rule = self.selection['policy']
                    idx = rule['melanoma_index']
                    scores = [probs[idx]]
                    for angle in rule['rotations_degrees'][1:]:
                        rotated = tensor.rot90(angle // 90, (-2,-1)).contiguous()
                        z = self.model(self._study_batch(rotated))[:1].float().cpu().numpy()
                        if not np.isfinite(z).all():
                            raise ValueError("Non-finite rotated prediction")
                        scores.append(class_probabilities(z, rule['temperature'])[0,idx])
                    extra['rotation_mean'] = float(np.mean(scores))
                    extra['melanoma_review'] = bool(cls == idx or extra['rotation_mean'] >= self.threshold)
        return {**extra, "task": self.task, "class": self.class_names[cls], "class_id": cls,
                "confidence": float(probs[cls]), "raw_score": float(raw_probs[cls]),
                "probabilities": probs.tolist(), "raw_probabilities": raw_probs.tolist(),
                "score_type": "development-temperature-scaled model probability; not diagnostic certainty"}

    def add_gradcam(self, image, result, path):
        from explainability.gradcam import generate_gradcam

        try:
            heatmap = generate_gradcam(
                self.model, self._preprocess(image), image.astype(np.float32) / 255,
                target_class=result["class_id"], save_path=str(path), task_name=self.task,
            )
            if heatmap is not None and Path(path).is_file():
                result["gradcam_path"] = str(path)
        except Exception as error:
            logger.warning("Grad-CAM generation failed: %s", error)

    def _preprocess(self, image: np.ndarray) -> torch.Tensor:
        return transform(image, self.task, self.img_size)["image"].unsqueeze(0).to(self.device)


def encode_mask(mask: np.ndarray) -> bytes:
    buffer = BytesIO()
    Image.fromarray(mask).save(buffer, format="PNG")
    return buffer.getvalue()
