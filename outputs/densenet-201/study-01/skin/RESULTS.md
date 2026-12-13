# HAM10000 skin lesions • DenseNet-201 comparison

Single-seed historical replay on 1117 examples in 1117 groups. All differences use DenseNet-201 minus the named control. Intervals are paired 95% percentile intervals with 300 group resamples and seed 2026. Lower error, miss and false alert metrics are preferable. No change to serving or release status.

calibration 669 (669 groups) | test 1117 (1117 groups) | train 4906 (4906 groups) | val 760 (760 groups)

Selected epoch 8 of 16, validation f1 70.289%.

## Historical replay

| Measure | EfficientNet-B1 | DenseNet-121 | DenseNet-201 | Δ vs EfficientNet-B1 | Δ vs DenseNet-121 |
|---|---:|---:|---:|---:|---:|
| Accuracy | 86.66% | 85.59% | 85.23% | -1.43 pp | -0.36 pp |
| Balanced accuracy | 71.05% | 69.39% | 69.45% | -1.60 pp | +0.06 pp |
| Macro F1 | 72.40% | 69.56% | 68.64% | -3.77 pp | -0.92 pp |
| AUROC | 96.87% | 96.71% | 97.13% | +0.26 pp | +0.42 pp |
| Macro precision | 74.76% | 71.72% | 68.44% | -6.33 pp | -3.29 pp |
| Macro recall | 71.05% | 69.39% | 69.45% | -1.60 pp | +0.06 pp |
| akiec recall | 58.82% | 47.06% | 55.88% | -2.94 pp | +8.82 pp |
| akiec precision | 68.97% | 80.00% | 61.29% | -7.68 pp | -18.71 pp |
| akiec f1 | 63.49% | 59.26% | 58.46% | -5.03 pp | -0.80 pp |
| akiec auroc | 97.45% | 97.30% | 98.22% | +0.77 pp | +0.92 pp |
| akiec average precision | 69.36% | 59.86% | 72.43% | +3.07 pp | +12.57 pp |
| bcc recall | 69.39% | 63.27% | 69.39% | +0.00 pp | +6.12 pp |
| bcc precision | 75.56% | 75.61% | 70.83% | -4.72 pp | -4.78 pp |
| bcc f1 | 72.34% | 68.89% | 70.10% | -2.24 pp | +1.21 pp |
| bcc auroc | 98.04% | 97.91% | 98.48% | +0.44 pp | +0.57 pp |
| bcc average precision | 77.55% | 73.30% | 74.08% | -3.46 pp | +0.78 pp |
| bkl recall | 62.96% | 64.81% | 64.81% | +1.85 pp | +0.00 pp |
| bkl precision | 64.76% | 58.33% | 63.64% | -1.13 pp | +5.30 pp |
| bkl f1 | 63.85% | 61.40% | 64.22% | +0.37 pp | +2.82 pp |
| bkl auroc | 94.84% | 92.45% | 95.63% | +0.80 pp | +3.18 pp |
| bkl average precision | 72.61% | 63.70% | 77.26% | +4.64 pp | +13.56 pp |
| df recall | 72.73% | 63.64% | 63.64% | -9.09 pp | +0.00 pp |
| df precision | 57.14% | 46.67% | 46.67% | -10.48 pp | +0.00 pp |
| df f1 | 64.00% | 53.85% | 53.85% | -10.15 pp | +0.00 pp |
| df auroc | 98.45% | 98.84% | 97.67% | -0.79 pp | -1.18 pp |
| df average precision | 75.63% | 60.54% | 70.49% | -5.14 pp | +9.95 pp |
| mel recall | 65.22% | 73.91% | 66.30% | +1.09 pp | -7.61 pp |
| mel precision | 63.16% | 61.26% | 57.55% | -5.61 pp | -3.71 pp |
| mel f1 | 64.17% | 67.00% | 61.62% | -2.55 pp | -5.38 pp |
| mel auroc | 93.12% | 94.66% | 93.84% | +0.72 pp | -0.82 pp |
| mel average precision | 68.62% | 64.56% | 67.60% | -1.02 pp | +3.04 pp |
| nv recall | 94.93% | 93.07% | 92.82% | -2.10 pp | -0.25 pp |
| nv precision | 93.77% | 94.47% | 94.46% | +0.69 pp | -0.01 pp |
| nv f1 | 94.34% | 93.77% | 93.63% | -0.71 pp | -0.13 pp |
| nv auroc | 96.38% | 96.15% | 96.57% | +0.19 pp | +0.43 pp |
| nv average precision | 98.40% | 98.56% | 98.56% | +0.16 pp | +0.00 pp |
| vasc recall | 73.33% | 80.00% | 73.33% | +0.00 pp | -6.67 pp |
| vasc precision | 100.00% | 85.71% | 84.62% | -15.38 pp | -1.10 pp |
| vasc f1 | 84.62% | 82.76% | 78.57% | -6.04 pp | -4.19 pp |
| vasc auroc | 99.81% | 99.67% | 99.47% | -0.33 pp | -0.20 pp |
| vasc average precision | 93.96% | 88.48% | 87.57% | -6.39 pp | -0.90 pp |
| raw ECE | 12.12% | 10.10% | 9.80% | -2.32 pp | -0.30 pp |
| calibrated ECE | 7.31% | 3.89% | 4.33% | -2.99 pp | +0.44 pp |
| raw NLL | 1.30107 | 0.73665 | 0.53759 | -0.76348 | -0.19905 |
| calibrated NLL | 0.47867 | 0.46663 | 0.41468 | -0.06398 | -0.05194 |
| raw Summed Brier | 0.24976 | 0.25567 | 0.23521 | -0.01455 | -0.02046 |
| calibrated Summed Brier | 0.20569 | 0.22430 | 0.20540 | -0.00030 | -0.01890 |
| Ordinary melanomas detected | 60 | 68 | 61 | +1 | -7 |
| Ordinary misses | 32 | 24 | 31 | -1 | +7 |
| Ordinary false reviews | 35 | 43 | 45 | +10 | +2 |
| Ordinary total reviews | 95 | 111 | 106 | +11 | -5 |
| Four rotations melanomas detected | 77 | 76 | 77 | +0 | +1 |
| Four rotations misses | 15 | 16 | 15 | +0 | -1 |
| Four rotations false reviews | 88 | 88 | 89 | +1 | +1 |
| Four rotations total reviews | 165 | 164 | 166 | +1 | +2 |

### Four rotations • Own ordinary calls

| Measure | EfficientNet-B1 | DenseNet-121 | DenseNet-201 | Δ vs EfficientNet-B1 | Δ vs DenseNet-121 |
|---|---:|---:|---:|---:|---:|
| Referred melanomas | 77 | 76 | 77 | +0 | +1 |
| Missed | 15 | 16 | 15 | +0 | -1 |
| False reviews | 88 | 88 | 89 | +1 | +1 |
| All reviews | 165 | 164 | 166 | +1 | +2 |
| sensitivity | 83.70% | 82.61% | 83.70% | +0.00 pp | +1.09 pp |
| specificity | 91.41% | 91.41% | 91.32% | -0.10 pp | -0.10 pp |
| false per 100 negative | 8.58537 | 8.58537 | 8.68293 | +0.09756 | +0.09756 |
| reviews per 100 | 14.77171 | 14.68218 | 14.86124 | +0.08953 | +0.17905 |

### Four rotations • Also preserve all ordinary B1 calls

| Measure | EfficientNet-B1 | DenseNet-121 | DenseNet-201 | Δ vs EfficientNet-B1 | Δ vs DenseNet-121 |
|---|---:|---:|---:|---:|---:|
| Referred melanomas | 77 | 77 | 76 | -1 | -1 |
| Missed | 15 | 15 | 16 | +1 | +1 |
| False reviews | 88 | 77 | 85 | -3 | +8 |
| All reviews | 165 | 154 | 161 | -4 | +7 |
| sensitivity | 83.70% | 83.70% | 82.61% | -1.09 pp | -1.09 pp |
| specificity | 91.41% | 92.49% | 91.71% | +0.29 pp | -0.78 pp |
| false per 100 negative | 8.58537 | 7.51220 | 8.29268 | -0.29268 | +0.78049 |
| reviews per 100 | 14.77171 | 13.78693 | 14.41361 | -0.35810 | +0.62668 |

Budget ≤10 false reviews per 100 non-melanomas. All rates count lesions once. B1 originally used secondary training views. Both DenseNets used one index view per group.

## Ordinary confusion matrices

Rows are the reference classes. Columns are the predicted classes.

### EfficientNet-B1

| Reference | akiec | bcc | bkl | df | mel | nv | vasc | Support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| akiec | 20 | 3 | 7 | 0 | 4 | 0 | 0 | 34 |
| bcc | 1 | 34 | 2 | 1 | 2 | 9 | 0 | 49 |
| bkl | 5 | 3 | 68 | 1 | 9 | 22 | 0 | 108 |
| df | 1 | 0 | 1 | 8 | 0 | 1 | 0 | 11 |
| mel | 2 | 0 | 10 | 1 | 60 | 19 | 0 | 92 |
| nv | 0 | 5 | 16 | 2 | 18 | 767 | 0 | 808 |
| vasc | 0 | 0 | 1 | 1 | 2 | 0 | 11 | 15 |

### DenseNet-121

| Reference | akiec | bcc | bkl | df | mel | nv | vasc | Support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| akiec | 16 | 2 | 11 | 3 | 2 | 0 | 0 | 34 |
| bcc | 0 | 31 | 9 | 1 | 3 | 5 | 0 | 49 |
| bkl | 1 | 0 | 70 | 2 | 15 | 20 | 0 | 108 |
| df | 2 | 0 | 0 | 7 | 1 | 1 | 0 | 11 |
| mel | 1 | 1 | 4 | 1 | 68 | 17 | 0 | 92 |
| nv | 0 | 7 | 26 | 1 | 20 | 752 | 2 | 808 |
| vasc | 0 | 0 | 0 | 0 | 2 | 1 | 12 | 15 |

### DenseNet-201

| Reference | akiec | bcc | bkl | df | mel | nv | vasc | Support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| akiec | 19 | 5 | 9 | 1 | 0 | 0 | 0 | 34 |
| bcc | 4 | 34 | 4 | 0 | 3 | 4 | 0 | 49 |
| bkl | 4 | 2 | 70 | 2 | 13 | 17 | 0 | 108 |
| df | 1 | 0 | 0 | 7 | 1 | 2 | 0 | 11 |
| mel | 3 | 1 | 7 | 1 | 61 | 19 | 0 | 92 |
| nv | 0 | 5 | 20 | 4 | 27 | 750 | 2 | 808 |
| vasc | 0 | 1 | 0 | 0 | 1 | 2 | 11 | 15 |

## Paired changes

### DenseNet-201 versus DenseNet-121

cleared false 33, new false 34, new misses 5, ordinary corrected 51, ordinary regressed 55, recovered 6.

- accuracy -0.36 pp (-2.15 to +1.48)
- alert rate +0.18 pp (-1.39 to +1.70)
- ece +0.44 pp (-1.74 to +2.22)
- false rate +0.10 pp (-1.52 to +1.67)
- macro f1 -0.92 pp (-5.25 to +3.18)
- target recall +1.09 pp (-5.85 to +8.00)

### DenseNet-201 with B1 calls versus DenseNet-121 with B1 calls

cleared false 19, new false 27, new misses 4, ordinary corrected 51, ordinary regressed 55, recovered 3.

- accuracy -0.36 pp (-2.15 to +1.48)
- alert rate +0.63 pp (-0.72 to +1.97)
- ece +0.44 pp (-1.74 to +2.22)
- false rate +0.78 pp (-0.59 to +2.16)
- macro f1 -0.92 pp (-5.25 to +3.18)
- target recall -1.09 pp (-7.14 to +4.63)

### DenseNet-201 with B1 calls versus EfficientNet-B1

cleared false 36, new false 33, new misses 5, ordinary corrected 56, ordinary regressed 72, recovered 4.

- accuracy -1.43 pp (-3.13 to +0.81)
- alert rate -0.36 pp (-1.79 to +1.16)
- ece -2.99 pp (-4.96 to -1.03)
- false rate -0.29 pp (-1.82 to +1.28)
- macro f1 -3.77 pp (-9.98 to +2.45)
- target recall -1.09 pp (-6.10 to +5.69)

### DenseNet-201 versus EfficientNet-B1

cleared false 45, new false 46, new misses 5, ordinary corrected 56, ordinary regressed 72, recovered 5.

- accuracy -1.43 pp (-3.13 to +0.81)
- alert rate +0.09 pp (-1.84 to +1.79)
- ece -2.99 pp (-4.96 to -1.03)
- false rate +0.10 pp (-1.94 to +1.74)
- macro f1 -3.77 pp (-9.98 to +2.45)
- target recall +0.00 pp (-5.92 to +7.05)


See frozen.json for the exact policies and test.json for full-precision values. Use the project root for the reproduction command.

~~~powershell
python scripts/study_v2/d201_study.py skin
python scripts/study_v2/d201_report.py skin
~~~
