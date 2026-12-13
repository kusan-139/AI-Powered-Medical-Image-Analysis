"""Flask dashboard and prediction API."""

import base64
import json
import math
import sys
from io import BytesIO
from pathlib import Path
from random import choice
from tempfile import TemporaryDirectory

from flask import Flask, jsonify, render_template, request, send_file

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
TASKS = ("pneumonia", "skin", "brain", "oct")
PROVIDER_URL = 'https://data.mendeley.com/datasets/rscbjbr9sj/3'
MODEL_DIR = ROOT / "models/saved"
OUTPUT_DIR = ROOT / "outputs"


def sample_filename(path: Path) -> str:
    return path.with_suffix(".png").name if path.suffix.lower() == ".tif" else path.name


def create_app(*, offline=False) -> Flask:
    from inference.selection import selection, verified_entry
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

    @app.errorhandler(413)
    def upload_too_large(error):
        return jsonify(error="Upload exceeds the 16 MB request limit."), 413

    @app.route("/")
    def index():
        profiles = {task:{k:entry[k] for k in ('name','input_size','parameters','policy','reason')}
                    for task,entry in selection()['tasks'].items()}
        return render_template("index.html", offline=offline, profiles=profiles)

    @app.route("/api/status")
    def status():
        import torch

        gpu = {"available": torch.cuda.is_available()}
        if gpu["available"]:
            gpu.update(name=torch.cuda.get_device_name(), cuda_version=torch.version.cuda,
                       vram_gb=round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1))
        return jsonify(status="online", version="2.0.0", framework="PyTorch", tasks=TASKS,
                       gpu=gpu, offline=offline, trained_models=_get_trained_models(offline))

    @app.route("/api/models")
    def models_info():
        return jsonify(_get_trained_models(offline))

    @app.get("/api/sample/<task>")
    def sample(task):
        from PIL import Image

        from data.manifests import load_data
        try:
            candidates = [Path(path) for path in load_data(task)['test']['images']] if task in TASKS else []
        except (OSError, ValueError):
            candidates = []
        if not candidates:
            return jsonify(error="No example image is available for this task."), 404

        previous = request.args.get("exclude")
        available = [path for path in candidates if sample_filename(path) != previous]
        available = available or candidates
        from preprocessing.preprocess import decode, validate_image
        while available:
            path = choice(available)
            try:
                validate_image(decode(path), task, quality=True)
                break
            except (OSError, ValueError):
                available.remove(path)
        else:
            return jsonify(error='No example passes the source input-quality checks.'), 404
        if path.suffix.lower() == ".tif":
            buffer = BytesIO()
            with Image.open(path) as image:
                image.convert("RGB").save(buffer, format="PNG")
            buffer.seek(0)
            response = send_file(buffer, mimetype="image/png", download_name=sample_filename(path))
        else:
            response = send_file(path)
        response.cache_control.no_store = True
        return response

    @app.route("/api/predict", methods=["POST"])
    def predict():
        task = request.form.get("task", "pneumonia")
        file = request.files.get("file")
        if task not in TASKS:
            return jsonify(error="Choose pneumonia, skin, brain, or OCT."), 400
        if file is None:
            return jsonify(error="No file uploaded."), 400

        from inference.predictor import Predictor, encode_mask
        from preprocessing.image_io import read_image

        try:
            image = read_image(file.read(), file.filename or "")
            from preprocessing.preprocess import validate_image
            validate_image(image, task, quality=True)
        except ValueError as error:
            return jsonify(error=str(error)), 400
        except RuntimeError as error:
            return jsonify(error=str(error)), 503
        try:
            predictor = Predictor(task, offline=True) if offline else Predictor(task, MODEL_DIR / f"{task}_best.pt")
            result = predictor.predict_image(image)
            result["model"] = predictor.config.get("backbone", task)
            if offline:
                result.update(status='offline_only', checkpoint_sha256=predictor.selection['sha256'],
                              policy=predictor.selection['policy'])
            if task == "brain":
                result["mask_b64"] = base64.b64encode(encode_mask(result.pop("mask"))).decode("ascii")
            else:
                with TemporaryDirectory() as temp:
                    predictor.add_gradcam(image, result, Path(temp) / "gradcam.png")
                    path = result.pop("gradcam_path", None)
                    result["gradcam_b64"] = base64.b64encode(Path(path).read_bytes()).decode("ascii") if path else ""
            return jsonify(result)
        except (FileNotFoundError, ValueError) as error:
            return jsonify(error=str(error)), 503
        except Exception:
            app.logger.exception("Prediction failed for %s", task)
            return jsonify(error="Prediction failed. See the server log for details."), 500

    if offline:
        @app.post("/api/compare")
        def compare_models():
            from preprocessing.image_io import read_image
            from preprocessing.preprocess import validate_image
            from inference.comparison import compare

            if (request.remote_addr not in {'127.0.0.1', '::1'} or
                    request.headers.get('Origin') not in (None, request.host_url.rstrip('/'))):
                return jsonify(error='Comparison is restricted to the local dashboard.'), 403
            task = request.form.get('task')
            file = request.files.get('file')
            if task not in TASKS or file is None:
                return jsonify(error='Choose a supported task and supply one image.'), 400
            try:
                image = read_image(file.read(), file.filename or '')
                validate_image(image,task,quality=True)
            except ValueError as error:
                return jsonify(error=str(error)), 400
            except RuntimeError as error:
                return jsonify(error=str(error)), 503
            try:
                response = jsonify(compare(task,image))
                response.cache_control.no_store = True
                return response
            except FileNotFoundError:
                message = ('Offline OCT comparison requires the local research weights. They are withheld from GitHub.'
                           if task=='oct' else 'The comparison requires all three model files and the restored dataset manifests.')
                return jsonify(error=message), 503
            except (ValueError, OSError, RuntimeError):
                app.logger.exception('Offline comparison unavailable for %s',task)
                return jsonify(error='Model verification or inference failed. Check the local research files.'), 503

    @app.route("/api/datasets")
    def datasets():
        """Return dataset info used in this project."""
        from data.manifests import load_manifest_audit

        def source_size(task):
            try:
                audit = load_manifest_audit(task)
                return f"{sum(row['images'] for row in audit['counts'].values()):,} source images"
            except (OSError, ValueError):
                return 'Manifest preparation required'

        return jsonify([
            {
                "name": "Chest X-Ray (Pneumonia)",
                "size": source_size('pneumonia'),
                "source": "Mendeley Data",
                "url": PROVIDER_URL,
                "task": "Binary Classification",
                "classes": ["Normal", "Pneumonia"],
            },
            {
                "name": "Retinal OCT",
                "size": source_size('oct'),
                "source": "Mendeley Data",
                "url": PROVIDER_URL,
                "task": "4-class Classification",
                "classes": ["CNV", "DME", "DRUSEN", "NORMAL"],
            },
            {
                "name": "HAM10000 (Skin Lesion)",
                "size": "10,015 images",
                "source": "Kaggle / ISIC",
                "url": "https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000",
                "task": "7-class Classification",
                "classes": ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"],
            },
            {
                "name": "LGG Segmentation (Brain MRI)",
                "size": "3,929 slices / 110 patients",
                "source": "Kaggle / TCIA",
                "url": "https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation",
                "task": "Binary Segmentation",
                "classes": ["Background", "Tumor"],
            },
        ])

    @app.route("/api/evaluate/<task>")
    def evaluate(task):
        if offline and task in TASKS:
            try:
                entry = verified_entry(task)
            except (OSError, ValueError) as error:
                return jsonify(error=str(error)), 404
            if task in ('pneumonia','skin'):
                return jsonify(**entry['ordinary'], task=task, n_samples=entry['n_samples'],
                               checkpoint_sha256=entry['sha256'], manifest_sha256=entry['manifest_sha256'],
                               evaluation_population='Historical replay', model=entry['backbone'],
                               training_status=dict(status='validation early stopping'),
                               policy=entry['policy'], operating=entry['operating'])
        if task == 'oct':
            from evaluation.oct_release import reviewed_report
            try:
                return jsonify(reviewed_report(MODEL_DIR / 'oct_best.pt'))
            except ValueError as error:
                return jsonify(error=str(error)), 404
        if task not in TASKS:
            return jsonify(error="Unknown task."), 400
        model_path = MODEL_DIR / f"{task}_best.pt"
        if not model_path.is_file():
            return jsonify(error=f"No saved model for {task}."), 404

        from models.checkpoint import checkpoint_digest

        metadata = _read_json(MODEL_DIR / f"{task}_model.json") or {}
        if metadata.get("pipeline_version") != "repair-v3":
            return jsonify(error="Legacy evaluation superseded by the data audit. Corrected training/evaluation is required."), 404
        digest = checkpoint_digest(model_path)
        from data.manifests import load_manifest_audit
        try:
            audit = load_manifest_audit(task)
        except (OSError, ValueError):
            return jsonify(error="Prepare the current dataset and train a matching model."), 404
        for path in sorted((OUTPUT_DIR / "reports").glob(f"{task}_eval_*.json"), reverse=True):
            report = _read_json(path)
            if not report or report.get("pipeline_version") != "repair-v3" or report.get("task") != task or report.get("checkpoint_sha256") != digest:
                continue
            if report.get("manifest_sha256") != audit["sha256"]:
                continue
            if task != "brain" and sum(map(sum, report.get("confusion_matrix", []))) != report.get("n_samples"):
                continue
            return jsonify(report)
        return jsonify(error=f"No evaluation for the current {task} checkpoint. Run the evaluation CLI."), 404

    @app.route("/api/history/<task>")
    def history(task):
        if task not in TASKS:
            return jsonify(error="Unknown task."), 400
        if offline:
            try:
                entry = verified_entry(task)
            except (OSError, ValueError) as error:
                return jsonify(error=str(error)), 404
            if task == 'pneumonia':
                return jsonify(entry['history'])
        metadata = _read_json(MODEL_DIR / f"{task}_model.json") or {}
        if metadata.get("pipeline_version") != "repair-v3":
            return jsonify(error="Legacy training history is superseded."), 404
        from data.manifests import digest
        if not _get_trained_models()[task]['trained']:
            return jsonify(error='Train a model on the current dataset to view its history.'), 404
        history_path = OUTPUT_DIR / 'plots' / f'{task}_history.json'
        provenance = _read_json(OUTPUT_DIR / 'plots' / f'{task}_history_provenance.json') or {}
        if not history_path.is_file() or not (MODEL_DIR / f'{task}_best.pt').is_file() or provenance.get('checkpoint_sha256') != digest(MODEL_DIR / f'{task}_best.pt') or provenance.get('history_sha256') != digest(history_path):
            return jsonify(error='Training history does not match the current artifact.'), 404
        history = _read_json(history_path)
        if not history or not all(math.isfinite(value) for series in history.values() for value in series):
            return jsonify(error=f"No valid training history for {task}."), 404
        return jsonify(history)

    return app


def _read_json(path):
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
        return result if isinstance(result, dict) else None
    except (OSError, ValueError):
        return None


def _get_trained_models(offline=False):
    from models.checkpoint import checkpoint_digest
    from data.manifests import load_manifest_audit

    models = {}
    for task in TASKS:
        if offline:
            from inference.selection import selection, verified_entry
            entry = selection()['tasks'][task]
            try:
                verified_entry(task)
                ready, reason = True, 'validation early stopping'
            except (OSError, ValueError) as error:
                ready, reason = False, str(error)
            models[task] = dict(trained=ready, training_status=reason, status=entry['status'],
                                checkpoint_present=ready, backbone=entry['backbone'], best_metric=None,
                                parameters=entry['parameters'], input_size=entry['input_size'],
                                policy=entry['policy'] if ready else None)
            continue
        path = MODEL_DIR / f"{task}_best.pt"
        metadata = _read_json(MODEL_DIR / f"{task}_model.json") or {}
        present = path.is_file()
        try:
            audit = load_manifest_audit(task) if present else {}
        except (OSError, ValueError):
            audit = {}
        current = bool(audit) and metadata.get('manifest_sha256') == audit.get('sha256')
        if task == 'oct' and current:
            from evaluation.oct_release import reviewed_report
            try:
                reviewed_report(path, metadata)
            except ValueError:
                current = False
        models[task] = {
            "trained": present and current and metadata.get("pipeline_version") == "repair-v3" and metadata.get("checkpoint_sha256") == checkpoint_digest(path),
            "training_status": metadata.get("training_status") if current else "No published model for the active dataset",
            "checkpoint_present": present,
            "backbone": metadata.get("backbone") if current else None,
            "best_metric": metadata.get("best_val_metric") if current else None,
        }
    return models
