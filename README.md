# AI-Powered Medical Image Analysis

**A PyTorch research workspace for chest X-rays, dermoscopy, brain MRI, and retinal OCT.**

Built by **[Kusan Chakraborty](https://github.com/kusan-139)**. The Flask dashboard lets you load public dataset examples, run the available models locally, and inspect classification heatmaps, segmentation masks, and held-out evaluation results.

[Saved model weights](models/saved/) Â· [Quick start](#quick-start) Â· [Compare models](#compare-models) Â· [Dataset downloads](data/README.md) Â· [Research results](#research-evaluation) Â· [MIT License](LICENSE)

## Selected research models

| Task and dataset | Selected model | Parameters | Input | Operating policy |
| --- | --- | ---: | --- | --- |
| Chest X-ray Â· Kermany v2 | **DenseNet-201** | 19,078,017 | 224 Ã— 224 | Alert at calibrated pneumonia probability â‰¥ 0.993972299 |
| Dermoscopy Â· HAM10000 | **EfficientNet-B1** | 7,173,671 | 224 Ã— 224 | Retain ordinary melanoma calls and review four-rotation means â‰¥ 0.134863784 |
| Brain MRI Â· LGG | **U-Net / ResNet-34** | 24,436,369 | 256 Ã— 256 | Foreground at sigmoid score â‰¥ 0.50 |
| Retinal OCT Â· Kermany | **DenseNet-201** | 19,079,556 | 224 Ã— 224 | **Withheld.** DRUSEN recall was 70.13% against an 80% minimum |

The [selection manifest](models/research/selection.json) pins checkpoint hashes, full-precision thresholds, and probability temperatures. The [DenseNet comparison](outputs/densenet-201/study-01/README.md) explains the trade-offs. Independent validation remains pending. Use these models for research only.

![MedImage Lab dashboard showing a chest X-ray Grad-CAM heatmap and the calibrated model output](docs/screenshots/chest-xray-gradcam.png)

*Earlier published-mode dashboard with EfficientNet-B2. Chest X-ray example by Kermany, Zhang, and Goldbaum. [Source dataset](https://doi.org/10.17632/rscbjbr9sj.3)*

## Quick start

Install [Git LFS](https://git-lfs.com/) for the brain MRI DenseNet-201 weights. From PowerShell, clone the latest `main` branch and switch to the project folder.

```powershell
git lfs install
git clone https://github.com/kusan-139/AI-Powered-Medical-Image-Analysis.git
Set-Location .\AI-Powered-Medical-Image-Analysis
git lfs pull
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

**3. Start the selected research dashboard.** Open [127.0.0.1:5000](http://127.0.0.1:5000) in your browser. Choose a task, select **Use example** or upload a compatible source image, then select **Run analysis**.

```powershell
python main.py --mode dashboard --offline
```

The offline dashboard binds to localhost. It shows the active model, input size, parameter count and policy. Chest and skin display the ordinary class separately from the alert or review decision. To reproduce the earlier published research interface, omit `--offline`. That mode still uses EfficientNet-B2 at 0.50 for chest, ordinary EfficientNet-B1 for skin and the same MRI model. Single-model OCT prediction remains disabled in both modes.

## Compare models

In the **offline dashboard**, choose a task and load one example or upload one image. Select **Compare models** to run three checkpoints on that same input. Each card shows its own prediction and image. Select **Enlarge** to inspect a heatmap or mask. On narrow screens, swipe horizontally between cards. **Run analysis** still runs the single selected model for chest, skin and MRI.

| Task | Three models displayed side by side | What to compare |
| --- | --- | --- |
| Chest X-ray | DenseNet-201 Â· DenseNet-121 Â· EfficientNet-B2 | Predicted class, Grad-CAM, pneumonia probability and alert at each modelâ€™s calibrated threshold |
| Dermoscopy | EfficientNet-B1 Â· DenseNet-121 Â· DenseNet-201 | Upright class and Grad-CAM, four-rotation melanoma score and one review decision per model |
| Brain MRI | ResNet-34 Â· DenseNet-201 Â· EfficientNet-B0 as U-Net encoders | Binary masks, slice coverage and mean foreground score |
| Retinal OCT | DenseNet-201 Â· DenseNet-121 Â· EfficientNet-B0 with CNV/DRUSEN specialist | Class, DRUSEN probability and Grad-CAM in offline mode |

The cards show independent results. No scores or masks are averaged across models. Grad-CAM highlights positive contributions to the displayed class. For a routed OCT specialist decision, it explains the CNV/DRUSEN decision margin. White MRI mask pixels indicate predicted foreground. These views support research inspection only.

**Checkpoint availability.** All four tasks have named weights in [models/saved](models/saved/). Each task has three files. Git LFS stores the original brain_unet_densenet201.pt checkpoint. The dashboard loads the OCT EfficientNet-B0 specialist from the same file as its backbone. The [comparison manifest](models/research/comparison.json) fixes the model order, SHA-256 hashes and operating policies. The dashboard rejects missing or mismatched weights.

**OCT is available for offline comparison.** After restoring the datasets, choose **Compare models** to run all three OCT models. Single-model OCT prediction remains disabled pending independent validation. See the [API reference](docs/API_REFERENCE.md#offline-comparison) for details.

![Brain MRI dashboard showing a binary lesion mask and its foreground coverage](docs/screenshots/brain-mri-mask.png)

*Brain MRI example from Mateusz Budaâ€™s LGG Segmentation Dataset. Mask coverage is the proportion of the slice marked by the model. [Source dataset](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation)*

## Command-line workflow

```powershell
python main.py --mode predict --offline --task pneumonia --image path/to/chest-image.jpeg
python main.py --mode predict --offline --task skin --image path/to/lesion.jpg
python main.py --mode predict --offline --task brain --image path/to/slice.tif
python main.py --mode evaluate --task all
python -m unittest discover -s tests -v
```

Evaluation uses the selected research profile by default. Offline prediction and evaluation verify the checkpoint and dataset manifest before scoring. The skin policy averages calibrated melanoma probabilities across 0Â°, 90Â°, 180Â°, and 270Â° and counts each lesion once. The [training-size decisions](outputs/training-size/dynamic/decisions.json) remain available for the earlier experiment. See the [API reference](docs/API_REFERENCE.md) for supported inputs and response formats.

## Research evaluation

Experiments compare candidates with the retained model on the same cases. Validation selects candidates, and a separate calibration split sets decision thresholds or probability temperatures. The saved test comparisons are historical replays of previously inspected cohorts.

| Single-seed historical replay | Selected result | Important limitation |
| --- | --- | --- |
| [Chest X-ray](outputs/densenet-201/study-01/pneumonia/RESULTS.md) | 93.88% alert accuracy, 99.48% sensitivity, 84.62% specificity | 36 false alerts among 234 normals. 554 of 621 images overlap an earlier test. |
| [Dermoscopy](outputs/densenet-201/study-01/skin/RESULTS.md) | 77/92 melanomas referred, 165 total reviews | 88 false reviews among 1,025 non-melanomas. 15 melanomas missed. |
| [Brain MRI](outputs/densenet-201/study-01/brain/RESULTS.md) | 76.75% mean patient Dice, 19/19 components overlapped | All 17 scans were tumor-positive. Eight positive slices had empty predictions. |
| [Retinal OCT](outputs/densenet-201/study-01/oct/RESULTS.md) | 92.21% accuracy, 3.71% calibration error | 162/231 DRUSEN cases detected. The earlier B0 specialist detected 177. Both fall short of 185. |

The DenseNet-201 classifiers used ImageNet initialization, a 512-unit head, AdamW, batch size 16, backbone learning rate 0.00002 and head learning rate 0.0001. Validation selected chest epoch 19 and OCT epoch 5. Positive scalar temperatures were 2.011758 for chest, 4.112156 for the retained skin model and 2.032134 for the withheld OCT candidate. See the [study protocol](outputs/densenet-201/study-01/PROTOCOL.md) for training details.

| Reference | What it covers |
| --- | --- |
| [Dataset guide](docs/DATASET_GUIDE.md) | Source datasets, split roles, overlap checks, and file layout |
| [Four-task evaluation](outputs/research-v2/DECISIONS.md) | Chest false alerts, melanoma review capacity, MRI lesion misses, and OCT calibration |
| [Training-size comparison](outputs/training-size/20261212/RESULTS.md) | 1,024-example, 70/30, and 80/20 training comparisons |
| [OCT specialist report](outputs/oct-pair-specialist/study-01/RESULTS.md) | DRUSEN-versus-CNV training and probability calibration on historical replay |
| [Training and repair protocol](docs/REPAIR_PROTOCOL.md) | Preparation, training, calibration, and staged evaluation commands |

The full local research workspace also contains resumable training runs, per-case artifacts, and the original split snapshot needed to rebuild historical MRI and skin manifests. Use the [reproduction guide](outputs/research-v2/REPRODUCTION.md) to identify the artifacts needed for each experiment.

## Author and license

**Kusan Chakraborty** Â· [GitHub profile](https://github.com/kusan-139)

Copyright Â© 2026 Kusan Chakraborty. The projectâ€™s original software is available under the [MIT License](LICENSE). Third-party datasets retain their [source licenses and attribution requirements](https://github.com/kusan-139/AI-Powered-Medical-Image-Analysis/releases/tag/datasets-20261213).
