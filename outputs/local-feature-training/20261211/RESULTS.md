# Local medical-image feature training

All results use previously inspected internal test splits. The training intervention was L2-regularized logistic regression on fixed neural features. The model input contained image features only. Each modality had its own head, validation target and calibration policy.

## pneumonia

Selected inverse regularization strength C = 0.001. Locked threshold = 0.830773.

EfficientNet-B2 (chest) or EfficientNet-B1 (skin), with 512-dimensional penultimate features. Chest used cached ordinary-image embeddings. Skin used the first image per verified lesion/duplicate group and fresh ordinary-image embeddings. Selection tested C = 0.001, 0.01, 0.1 and 1, taking the smallest C on ties. Chest selection used specificity at 98% validation sensitivity, and skin used seven-class validation macro F1. Thresholds were fitted on separate calibration rows. The skin review queue includes the served and trained melanoma argmax calls plus the threshold rule.

| Metric | Served baseline | Trained head |
|---|---:|---:|
| n | 621 | 621 |
| accuracy | 0.8937 | 0.8921 |
| macro_f1 | 0.8789 | 0.8773 |
| target_auc | 0.9858 | 0.9831 |
| target_average_precision | 0.9913 | 0.9874 |
| tp | 383 | 383 |
| fn | 4 | 4 |
| tn | 174 | 176 |
| fp | 60 | 58 |
| sensitivity | 0.9897 | 0.9897 |
| specificity | 0.7436 | 0.7521 |
| precision | 0.8646 | 0.8685 |
| flags | 443 | 441 |

Accuracy and macro F1 use ordinary classification. Sensitivity, specificity, precision and counts use the locked alert/review rule. Paired changes and cluster-resampled intervals are in paired-changes.json.

## skin

Selected inverse regularization strength C = 0.1. Locked threshold = 0.001213.

EfficientNet-B2 (chest) or EfficientNet-B1 (skin), with 512-dimensional penultimate features. Chest used cached ordinary-image embeddings. Skin used the first image per verified lesion/duplicate group and fresh ordinary-image embeddings. Selection tested C = 0.001, 0.01, 0.1 and 1, taking the smallest C on ties. Chest selection used specificity at 98% validation sensitivity, and skin used seven-class validation macro F1. Thresholds were fitted on separate calibration rows. The skin review queue includes the served and trained melanoma argmax calls plus the threshold rule.

| Metric | Served baseline | Trained head |
|---|---:|---:|
| n | 1117 | 1117 |
| accuracy | 0.8666 | 0.8684 |
| macro_f1 | 0.7240 | 0.7352 |
| target_auc | 0.9312 | 0.9217 |
| target_average_precision | 0.6862 | 0.6803 |
| tp | 60 | 68 |
| fn | 32 | 24 |
| tn | 990 | 934 |
| fp | 35 | 91 |
| sensitivity | 0.6522 | 0.7391 |
| specificity | 0.9659 | 0.9112 |
| precision | 0.6316 | 0.4277 |
| flags | 95 | 159 |

Accuracy and macro F1 use ordinary classification. Sensitivity, specificity, precision and counts use the locked alert/review rule. Paired changes and cluster-resampled intervals are in paired-changes.json.

## brain

Selected inverse regularization strength C = 1.0. Locked threshold = 0.400000.

ResNet-34 U-Net decoder activations and the original segmentation logit were extracted on the full slice. The pixel-level classifier trained on 256 uniform pixel draws per training slice (seed 2026). Validation maximized mean patient Dice at 0.50. Separate calibration patients selected the highest mean patient Dice under the 105% baseline FP-pixel cap. The original U-Net had previously used the validation population for weight selection.

| Metric | Original U-Net | Trained pixel head |
|---|---:|---:|
| patients | 17.0000 | 17.0000 |
| mean_patient_dice | 0.7675 | 0.7649 |
| p10_patient_dice | 0.4760 | 0.4732 |
| positive_slices | 192.0000 | 192.0000 |
| empty_positive | 8.0000 | 8.0000 |
| lesions | 19.0000 | 19.0000 |
| missed | 0.0000 | 0.0000 |
| mean_fp_per_scan | 2759.7059 | 2609.2353 |

All historical test scans are tumor-positive. Scan-level specificity is unmeasurable.

## Reproduction

Run from the repository root with the project Python environment.

```powershell
python scripts/study_v2/train_local_features.py pneumonia
python scripts/study_v2/train_local_features.py skin
python scripts/study_v2/train_mri_features.py
python scripts/study_v2/report_local_features.py
```

Each subdirectory contains the trained head, base-checkpoint and manifest digests, selection results, threshold, and test results. The frozen model, transform and fitted scaler are required to reproduce predictions.
