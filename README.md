# AI-Powered Medical Image Analysis

**A PyTorch research workspace for chest X-rays, dermoscopy, brain MRI, and retinal OCT.**

Built by **[Kusan Chakraborty](https://github.com/kusan-139)**. The Flask dashboard lets you load public dataset examples, run the available models locally, and inspect classification heatmaps, segmentation masks, and held-out evaluation results.

[Quick start](#quick-start) · [Dataset downloads](data/README.md) · [Research results](#research-evaluation) · [MIT License](LICENSE)

![MedImage Lab dashboard showing a chest X-ray Grad-CAM heatmap and the calibrated model output](docs/screenshots/chest-xray-gradcam.png)

*Chest X-ray example by Kermany, Zhang, and Goldbaum. The dashboard shows a Grad-CAM heatmap alongside the model’s calibrated score. [Source dataset](https://doi.org/10.17632/rscbjbr9sj.3)*

## Supported tasks

| Task | Dataset | Model | What you can inspect |
| --- | --- | --- | --- |
| Chest X-ray | Kermany Chest X-Ray v2 | EfficientNet-B2 | Normal or pneumonia classification and a Grad-CAM heatmap |
| Dermoscopy | HAM10000 | EfficientNet-B1 | Seven-class lesion classification. Offline inference also provides a four-rotation melanoma review decision. |
| Brain MRI | LGG MRI Segmentation | U-Net with a ResNet-34 encoder | Predicted lesion mask for a single MRI slice |
| Retinal OCT | Kermany retinal OCT | EfficientNet-B0 | Offline research on CNV, DME, DRUSEN, and NORMAL. Dashboard predictions remain withheld pending release review. |

The models support research experiments on compatible source images. Independent clinical validation remains pending.

## Quick start

From PowerShell, clone the latest `main` branch and switch to the project folder.

```powershell
git clone https://github.com/kusan-139/AI-Powered-Medical-Image-Analysis.git
Set-Location .\AI-Powered-Medical-Image-Analysis
```

**1. Install the Python dependencies.** The PyTorch command below uses the CUDA 12.8 build used on the RTX 5060 research workstation. Select the matching PyTorch build for your system if you use a different GPU or CPU-only inference. [PyTorch installation options](https://pytorch.org/get-started/locally/)

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

**2. Restore the datasets.** The script downloads all 19 ZIPs, verifies their checksums, and restores the images and original split manifests under `data/`. Allow about 14 GiB of free space for the data restore. [Dataset release and source licenses](https://github.com/kusan-139/AI-Powered-Medical-Image-Analysis/releases/tag/datasets-20261213)

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\Restore-Datasets.ps1
```

**3. Start the dashboard.** Open [127.0.0.1:5000](http://127.0.0.1:5000) in your browser. Choose a task, select **Use example** or upload a compatible source image, then select **Run analysis**.

```powershell
python main.py --mode dashboard
```

![Brain MRI dashboard showing a binary lesion mask and its foreground coverage](docs/screenshots/brain-mri-mask.png)

*Brain MRI example from Mateusz Buda’s LGG Segmentation Dataset. Mask coverage is the proportion of the slice marked by the model. [Source dataset](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation)*

## Command-line workflow

```powershell
python main.py --mode predict --task pneumonia --image path/to/chest-image.jpeg
python main.py --mode predict --offline --task skin --image path/to/lesion.jpg
python main.py --mode evaluate --task all
python -m unittest discover -s tests -v
```

The standard CLI and dashboard load the saved inference checkpoints in `models/saved/`. Offline evaluation checks the selected checkpoint and operating policy against the [decision manifest](outputs/training-size/dynamic/decisions.json). The skin review policy uses 0°, 90°, 180°, and 270° rotations. See the [API reference](docs/API_REFERENCE.md) for supported inputs and response formats.

## Research evaluation

Experiments compare candidates with the retained model on the same cases. Validation selects candidates, and a separate calibration split sets decision thresholds or probability temperatures. The saved test comparisons are historical replays of previously inspected cohorts.

| Reference | What it covers |
| --- | --- |
| [Dataset guide](docs/DATASET_GUIDE.md) | Source datasets, split roles, overlap checks, and file layout |
| [Four-task evaluation](outputs/research-v2/DECISIONS.md) | Chest false alerts, melanoma review capacity, MRI lesion misses, and OCT calibration |
| [Training-size comparison](outputs/training-size/20261212/RESULTS.md) | 1,024-example, 70/30, and 80/20 training comparisons |
| [OCT specialist report](outputs/oct-pair-specialist/study-01/RESULTS.md) | DRUSEN-versus-CNV training and probability calibration on historical replay |
| [Training and repair protocol](docs/REPAIR_PROTOCOL.md) | Preparation, training, calibration, and staged evaluation commands |

The full local research workspace also contains resumable training runs, per-case artifacts, and the original split snapshot needed to rebuild historical MRI and skin manifests. Use the [reproduction guide](outputs/research-v2/REPRODUCTION.md) to identify the artifacts needed for each experiment.

## Author and license

**Kusan Chakraborty** · [GitHub profile](https://github.com/kusan-139)

Copyright © 2026 Kusan Chakraborty. The project’s original software is available under the [MIT License](LICENSE). Third-party datasets retain their [source licenses and attribution requirements](https://github.com/kusan-139/AI-Powered-Medical-Image-Analysis/releases/tag/datasets-20261213).
