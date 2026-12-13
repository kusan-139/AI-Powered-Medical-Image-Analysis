# Chest X-ray • DenseNet-201 comparison

Single-seed historical replay on 621 examples in 431 groups. All differences use DenseNet-201 minus the named control. Intervals are paired 95% percentile intervals with 300 group resamples and seed 2026. Lower error, miss and false alert metrics are preferable. No change to serving or release status.

calibration 604 (318 groups) | test 621 (431 groups) | train 3979 (2014 groups) | val 623 (318 groups)

Selected epoch 19 of 27, validation balanced_accuracy 99.166%.

Thresholds fitted separately on calibration positives. Test sensitivity is observed. 554 images match an earlier test. The ordinary metrics below use 0.50.

## Threshold selection

| Model | Validation specificity at 98% sensitivity on validation | Threshold fitted on calibration |
|---|---:|---:|
| EfficientNet-B2 | 98.77% | 0.785402834 |
| DenseNet-121 | 98.77% | 0.991806473 |
| DenseNet-201 | 98.77% | 0.993972299 |

Only the calibration thresholds are used for the 98% target on replay. The unprefixed class metrics and macro F1 use ordinary predictions.

## Historical replay

| Measure | EfficientNet-B2 | DenseNet-121 | DenseNet-201 | Δ vs EfficientNet-B2 | Δ vs DenseNet-121 |
|---|---:|---:|---:|---:|---:|
| 98% target • False alerts | 60 | 46 | 36 | -24 | -10 |
| 0.50 • False alerts | 65 | 79 | 63 | -2 | -16 |
| 98% target • Misses | 4 | 3 | 2 | -2 | -1 |
| 0.50 • Misses | 1 | 2 | 1 | +0 | -1 |
| 98% target • Detected | 383 | 384 | 385 | +2 | +1 |
| 0.50 • Detected | 386 | 385 | 386 | +0 | +1 |
| 98% target • Normals cleared | 174 | 188 | 198 | +24 | +10 |
| 0.50 • Normals cleared | 169 | 155 | 171 | +2 | +16 |
| 98% target • Accuracy | 89.69% | 92.11% | 93.88% | +4.19 pp | +1.77 pp |
| 0.50 • Accuracy | 89.37% | 86.96% | 89.69% | +0.32 pp | +2.74 pp |
| 98% target • Sensitivity | 98.97% | 99.22% | 99.48% | +0.52 pp | +0.26 pp |
| 0.50 • Sensitivity | 99.74% | 99.48% | 99.74% | +0.00 pp | +0.26 pp |
| 98% target • Specificity | 74.36% | 80.34% | 84.62% | +10.26 pp | +4.27 pp |
| 0.50 • Specificity | 72.22% | 66.24% | 73.08% | +0.85 pp | +6.84 pp |
| 98% target • Balanced accuracy | 86.66% | 89.78% | 92.05% | +5.39 pp | +2.27 pp |
| 0.50 • Balanced accuracy | 85.98% | 82.86% | 86.41% | +0.43 pp | +3.55 pp |
| 98% target • Precision | 86.46% | 89.30% | 91.45% | +4.99 pp | +2.15 pp |
| 0.50 • Precision | 85.59% | 82.97% | 85.97% | +0.38 pp | +2.99 pp |
| 98% target • Pneumonia F1 | 92.29% | 94.00% | 95.30% | +3.01 pp | +1.29 pp |
| 0.50 • Pneumonia F1 | 92.12% | 90.48% | 92.34% | +0.22 pp | +1.86 pp |
| 98% target • Alert rate | 71.34% | 69.24% | 67.79% | -3.54 pp | -1.45 pp |
| 0.50 • Alert rate | 72.62% | 74.72% | 72.30% | -0.32 pp | -2.42 pp |
| Macro F1 | 87.89% | 84.88% | 88.29% | +0.40 pp | +3.41 pp |
| AUROC | 98.58% | 98.51% | 98.39% | -0.19 pp | -0.11 pp |
| Macro precision | 92.50% | 90.85% | 92.69% | +0.19 pp | +1.84 pp |
| Macro recall | 85.98% | 82.86% | 86.41% | +0.43 pp | +3.55 pp |
| Normal recall | 72.22% | 66.24% | 73.08% | +0.85 pp | +6.84 pp |
| Normal precision | 99.41% | 98.73% | 99.42% | +0.01 pp | +0.69 pp |
| Normal f1 | 83.66% | 79.28% | 84.24% | +0.57 pp | +4.95 pp |
| Normal auroc | 98.58% | 98.51% | 98.39% | -0.19 pp | -0.11 pp |
| Normal average precision | 97.94% | 97.99% | 98.06% | +0.11 pp | +0.06 pp |
| Pneumonia recall | 99.74% | 99.48% | 99.74% | +0.00 pp | +0.26 pp |
| Pneumonia precision | 85.59% | 82.97% | 85.97% | +0.38 pp | +2.99 pp |
| Pneumonia f1 | 92.12% | 90.48% | 92.34% | +0.22 pp | +1.86 pp |
| Pneumonia auroc | 98.58% | 98.51% | 98.39% | -0.19 pp | -0.11 pp |
| Pneumonia average precision | 99.13% | 98.97% | 98.74% | -0.39 pp | -0.23 pp |
| raw ECE | 10.02% | 12.38% | 9.90% | -0.12 pp | -2.48 pp |
| calibrated ECE | 8.14% | 11.55% | 8.99% | +0.85 pp | -2.56 pp |
| raw NLL | 0.78229 | 1.05674 | 0.95381 | +0.17152 | -0.10292 |
| calibrated NLL | 0.38299 | 0.57989 | 0.48649 | +0.10350 | -0.09340 |
| raw Summed Brier | 0.20510 | 0.24878 | 0.19646 | -0.00864 | -0.05232 |
| calibrated Summed Brier | 0.18959 | 0.23639 | 0.18939 | -0.00021 | -0.04700 |

## Ordinary confusion matrices

Rows are the reference classes. Columns are the predicted classes.

### EfficientNet-B2

| Reference | Normal | Pneumonia | Support |
|---|---:|---:|---:|
| Normal | 169 | 65 | 234 |
| Pneumonia | 1 | 386 | 387 |

### DenseNet-121

| Reference | Normal | Pneumonia | Support |
|---|---:|---:|---:|
| Normal | 155 | 79 | 234 |
| Pneumonia | 2 | 385 | 387 |

### DenseNet-201

| Reference | Normal | Pneumonia | Support |
|---|---:|---:|---:|
| Normal | 171 | 63 | 234 |
| Pneumonia | 1 | 386 | 387 |

## Paired changes

### DenseNet-201 versus DenseNet-121 at 0.50

cleared false alerts 24, new false alerts 8, newly missed pneumonias 0, recovered pneumonias 1.

- accuracy +2.74 pp (+0.97 to +4.59)
- alert rate -2.42 pp (-4.34 to -0.48)
- sensitivity +0.26 pp (+0.00 to +0.88)
- specificity +6.84 pp (+1.89 to +11.18)

### DenseNet-201 versus DenseNet-121 at the 98% target

cleared false alerts 14, new false alerts 4, newly missed pneumonias 0, recovered pneumonias 1.

- accuracy +1.77 pp (+0.33 to +3.10)
- alert rate -1.45 pp (-2.80 to -0.17)
- sensitivity +0.26 pp (+0.00 to +0.88)
- specificity +4.27 pp (+1.06 to +7.55)

### DenseNet-201 versus EfficientNet-B2 at 0.50

cleared false alerts 19, new false alerts 17, newly missed pneumonias 0, recovered pneumonias 0.

- accuracy +0.32 pp (-1.31 to +2.45)
- alert rate -0.32 pp (-2.45 to +1.31)
- sensitivity +0.00 pp (+0.00 to +0.00)
- specificity +0.85 pp (-4.30 to +6.35)

### DenseNet-201 versus EfficientNet-B2 at the 98% target

cleared false alerts 29, new false alerts 5, newly missed pneumonias 0, recovered pneumonias 2.

- accuracy +4.19 pp (+2.54 to +6.06)
- alert rate -3.54 pp (-5.45 to -1.54)
- sensitivity +0.52 pp (+0.00 to +1.26)
- specificity +10.26 pp (+5.65 to +14.32)


See frozen.json for the exact policies and test.json for full-precision values. Use the project root for the reproduction command.

~~~powershell
python scripts/study_v2/d201_study.py pneumonia
python scripts/study_v2/d201_report.py pneumonia
~~~
