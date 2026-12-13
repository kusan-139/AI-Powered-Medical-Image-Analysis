# AI-Powered Medical Image Analysis

A PyTorch research project with a Flask dashboard for local inference and held-out evaluation on public imaging datasets. The outputs are intended for experimentation and have no clinical validation.

| Task | Dataset | Model | Output |
| --- | --- | --- | --- |
| Pneumonia | Chest X-Ray v2 | EfficientNet-B2 | Normal or pneumonia research score, with optional Grad-CAM |
| Retinal OCT | Kermany retinal OCT | EfficientNet-B0 | CNV, DME, DRUSEN or NORMAL with optional Grad-CAM |
| Skin | HAM10000 | EfficientNet-B1 | One of seven lesion classes, with optional Grad-CAM |
| Brain | LGG Brain MRI | U-Net with ResNet34 | Binary segmentation mask for one MRI slice |

## Repair-v3 pipeline

Legacy three-epoch models and reports are superseded. The original files are preserved in `outputs/legacy_before_repair_v3/`. See [the repair protocol](docs/REPAIR_PROTOCOL.md) and [actual run results](docs/REPAIR_RESULTS.md). Current inference requires a matching versioned manifest, preprocessing contract, class mapping, and development calibration; it never falls back to legacy weights.

Chest X-ray v2 and OCT use provider-based manifests and separate training directories. Old chest checkpoints and reports describe the previous data split. The dashboard requires evaluation of a checkpoint trained on the active manifest before showing model results for either new dataset.

## Setup

Use Python 3.11 or later from the project root. Install a matching PyTorch and torchvision build first. The following uses the CUDA 12.8 build for the RTX 5060 workspace. CPU builds can use the CPU wheel index.

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python main.py --mode setup
```

See [the dataset guide](docs/DATASET_GUIDE.md) for the expected directories. The first pretrained run may download ImageNet weights. Use `--no-pretrained` to start with random initialization without downloading weights.

### Files for running a fresh checkout

This repository includes the published brain MRI, pneumonia and skin checkpoints, their metadata, source code, and selected research results and policies. The local research workspace also contains the datasets, matching manifests, original split snapshot, resumable training runs and per-case artifacts. Restore those separately at the paths documented in the [dataset guide](docs/DATASET_GUIDE.md) and the [research reproduction guide](outputs/research-v2/REPRODUCTION.md). The checkpoints verify the exact dataset manifests before inference. The original split snapshot is needed when rebuilding the historical skin and MRI splits.

The OCT models remain withheld. The OCT reports describe historical research results.

## Train, evaluate and predict

The training-size workflow verifies cached arms or trains replacements, chooses a size independently for each task on validation, freezes its policy, and compares it with the starting model and 1,024-example control on single-seed historical replay. The default evaluation CLI reads the effective checkpoint and policy from the [offline decisions](outputs/training-size/dynamic/decisions.json). Each run retains its memberships, hashes, operating policies, paired measurements and 95% intervals. Withheld tasks are reported and skipped in a four-task evaluation.

```powershell
python scripts/study_v2/training_size_workflow.py
python main.py --mode evaluate --task all
python main.py --mode predict --offline --task skin --image path/to/lesion.jpg
```

Offline HAM10000 prediction returns the ordinary class and a separate melanoma review decision based on 0°, 90°, 180° and 270° rotations. The mean calibrated melanoma probability, the fitted threshold and mandatory ordinary melanoma calls determine referral. The default prediction CLI and Flask use the approved inference artifacts. The legacy staged evaluation command below runs the original training/publication procedure. For OCT it stages a report under `models/runs/provider-v3/oct/` for explicit review. See the [research results and release commands](docs/RESEARCH_EVALUATION_V1.md).

```powershell
python main.py --mode prepare
python -m unittest discover -s tests -v
python scripts/verify_data.py
python main.py --mode train --task all --smoke
python main.py --mode train --task all
python main.py --mode calibrate --task all
python main.py --mode evaluate --task all --staged
python main.py --mode predict --task pneumonia --image path/to/chest-image.jpeg
python main.py --mode predict --task oct --image path/to/retinal-oct.jpeg
python main.py --mode predict --task brain --image path/to/mri-slice.tif
python main.py --mode dashboard
```

Open http://127.0.0.1:5000. Pick the task before uploading. Prediction accepts compatible 8-bit source JPEG, PNG, and TIFF rasters. DICOM conversion is not validated for these models and is rejected. MRI expects the source dataset channel order and raster intensity format; source channels may repeat. An arbitrary MRI frame is not established as compatible. Blank and very low-contrast images are rejected; other wrong-modality inputs can still pass these heuristic checks.

The dashboard loads an evaluation only when its checkpoint hash matches the current saved model. Its reports come from the staged training and release workflow. Training history, test reports, masks and Grad-CAM images are written to `outputs/`. The Flask server listens on localhost by default. Use public research images in the demo.

## Project map

- `main.py` provides the CLI.
- `src/config.yaml` defines the task models, data locations and training settings.
- `src/data/` implements dataset splits and tensor transforms.
- `src/models/` defines the models and checkpoint loader.
- `src/training/`, `src/evaluation/`, `src/inference/` and `src/explainability/` implement the model workflow.
- `src/dashboard/` serves the Flask API and dashboard.
- `notebooks/` contains optional Python scripts for data exploration, training, prediction and evaluation.
- `models/runs/provider-v3/` and `models/runs/repair-v3/` hold resumable training runs and `models/saved/` holds evaluated inference artifacts. Preserved legacy weights are in `outputs/legacy_before_repair_v3/models/`.

See the [project report](docs/PROJECT_REPORT.md) for evaluation methodology and the [API reference](docs/API_REFERENCE.md) for request and response details.

## License

MIT. Copyright 2026 kusan-139. The datasets have their own usage terms.
