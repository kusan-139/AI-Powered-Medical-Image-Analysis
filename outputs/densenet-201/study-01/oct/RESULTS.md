# Retinal OCT • DenseNet-201 comparison

Single-seed historical replay on 975 examples in 612 groups. All differences use DenseNet-201 minus the named control. Intervals are paired 95% percentile intervals with 300 group resamples and seed 2026. Lower error, miss and false alert metrics are preferable. No change to serving or release status.

calibration 11796 (574 groups) | test 975 (612 groups) | train 77259 (3634 groups) | val 11119 (574 groups)

Selected epoch 5 of 13, validation f1 95.253%.

## Historical replay

| Measure | EfficientNet-B0 | DenseNet-121 | DenseNet-201 | B0 specialist | Δ vs EfficientNet-B0 | Δ vs DenseNet-121 | Δ vs B0 specialist |
|---|---:|---:|---:|---:|---:|---:|---:|
| Accuracy | 87.59% | 89.95% | 92.21% | 90.05% | +4.62 pp | +2.26 pp | +2.15 pp |
| Balanced accuracy | 87.14% | 89.55% | 91.82% | 89.83% | +4.69 pp | +2.27 pp | +1.99 pp |
| Macro F1 | 87.09% | 89.72% | 91.81% | 89.96% | +4.72 pp | +2.10 pp | +1.86 pp |
| AUROC | 98.18% | 99.22% | 99.72% | 98.62% | +1.54 pp | +0.51 pp | +1.11 pp |
| Macro precision | 90.15% | 92.51% | 93.74% | 91.06% | +3.59 pp | +1.23 pp | +2.68 pp |
| Macro recall | 87.14% | 89.55% | 91.82% | 89.83% | +4.69 pp | +2.27 pp | +1.99 pp |
| CNV recall | 99.60% | 99.60% | 99.60% | 98.79% | +0.00 pp | +0.00 pp | +0.81 pp |
| CNV precision | 71.10% | 72.57% | 78.85% | 78.21% | +7.75 pp | +6.28 pp | +0.64 pp |
| CNV f1 | 82.97% | 83.96% | 88.01% | 87.30% | +5.05 pp | +4.06 pp | +0.72 pp |
| CNV auroc | 99.57% | 99.78% | 99.68% | 99.31% | +0.11 pp | -0.10 pp | +0.37 pp |
| CNV average precision | 99.24% | 99.42% | 99.28% | 98.27% | +0.05 pp | -0.14 pp | +1.01 pp |
| DME recall | 93.12% | 92.71% | 97.57% | 93.12% | +4.45 pp | +4.86 pp | +4.45 pp |
| DME precision | 97.87% | 99.57% | 99.59% | 97.87% | +1.71 pp | +0.02 pp | +1.71 pp |
| DME f1 | 95.44% | 96.02% | 98.57% | 95.44% | +3.13 pp | +2.55 pp | +3.13 pp |
| DME auroc | 99.28% | 99.52% | 99.93% | 99.48% | +0.65 pp | +0.41 pp | +0.45 pp |
| DME average precision | 98.65% | 99.08% | 99.84% | 98.93% | +1.19 pp | +0.76 pp | +0.91 pp |
| DRUSEN recall | 61.04% | 67.10% | 70.13% | 76.62% | +9.09 pp | +3.03 pp | -6.49 pp |
| DRUSEN precision | 95.27% | 98.73% | 100.00% | 90.31% | +4.73 pp | +1.27 pp | +9.69 pp |
| DRUSEN f1 | 74.41% | 79.90% | 82.44% | 82.90% | +8.04 pp | +2.55 pp | -0.46 pp |
| DRUSEN auroc | 94.13% | 97.59% | 99.28% | 95.92% | +5.15 pp | +1.70 pp | +3.36 pp |
| DRUSEN average precision | 88.39% | 94.63% | 98.18% | 90.07% | +9.80 pp | +3.55 pp | +8.11 pp |
| NORMAL recall | 94.80% | 98.80% | 100.00% | 90.80% | +5.20 pp | +1.20 pp | +9.20 pp |
| NORMAL precision | 96.34% | 99.20% | 96.53% | 97.84% | +0.18 pp | -2.67 pp | -1.32 pp |
| NORMAL f1 | 95.56% | 99.00% | 98.23% | 94.19% | +2.67 pp | -0.77 pp | +4.04 pp |
| NORMAL auroc | 99.75% | 99.98% | 99.99% | 99.76% | +0.24 pp | +0.02 pp | +0.24 pp |
| NORMAL average precision | 99.14% | 99.94% | 99.98% | 99.16% | +0.84 pp | +0.04 pp | +0.82 pp |
| raw ECE | 10.26% | 9.21% | 7.56% | 5.00% | -2.70 pp | -1.65 pp | +2.56 pp |
| calibrated ECE | 6.27% | 5.02% | 3.71% | 1.57% | -2.55 pp | -1.31 pp | +2.14 pp |
| raw NLL | 0.60552 | 0.58558 | 0.37632 | 0.33821 | -0.22920 | -0.20926 | +0.03810 |
| calibrated NLL | 0.38759 | 0.29787 | 0.23424 | 0.28596 | -0.15335 | -0.06363 | -0.05172 |
| raw Summed Brier | 0.22026 | 0.18456 | 0.15040 | 0.15628 | -0.06986 | -0.03417 | -0.00588 |
| calibrated Summed Brier | 0.20055 | 0.16000 | 0.13091 | 0.15242 | -0.06964 | -0.02908 | -0.02151 |
| DRUSEN → DRUSEN | 141 | 155 | 162 | 177 | +21 | +7 | -15 |
| DRUSEN → CNV | 81 | 74 | 61 | 49 | -20 | -13 | +12 |
| DRUSEN → NORMAL | 8 | 2 | 8 | 4 | +0 | +6 | +4 |
| CNV → DRUSEN | 0 | 0 | 0 | 2 | +0 | +0 | -2 |
| NORMAL → DRUSEN | 7 | 2 | 0 | 17 | -7 | -2 | -17 |
| False DRUSEN calls | 7 | 2 | 0 | 19 | -7 | -2 | -19 |

Historical OCT metrics failed. OCT stays withheld. Full-precision gates use 80% recall per class, 5% ECE, and no increase in NLL or Brier relative to the model’s own raw probabilities.

## Ordinary confusion matrices

Rows are the reference classes. Columns are the predicted classes.

### EfficientNet-B0

| Reference | CNV | DME | DRUSEN | NORMAL | Support |
|---|---:|---:|---:|---:|---:|
| CNV | 246 | 1 | 0 | 0 | 247 |
| DME | 16 | 230 | 0 | 1 | 247 |
| DRUSEN | 81 | 1 | 141 | 8 | 231 |
| NORMAL | 3 | 3 | 7 | 237 | 250 |

### DenseNet-121

| Reference | CNV | DME | DRUSEN | NORMAL | Support |
|---|---:|---:|---:|---:|---:|
| CNV | 246 | 1 | 0 | 0 | 247 |
| DME | 18 | 229 | 0 | 0 | 247 |
| DRUSEN | 74 | 0 | 155 | 2 | 231 |
| NORMAL | 1 | 0 | 2 | 247 | 250 |

### DenseNet-201

| Reference | CNV | DME | DRUSEN | NORMAL | Support |
|---|---:|---:|---:|---:|---:|
| CNV | 246 | 1 | 0 | 0 | 247 |
| DME | 5 | 241 | 0 | 1 | 247 |
| DRUSEN | 61 | 0 | 162 | 8 | 231 |
| NORMAL | 0 | 0 | 0 | 250 | 250 |

### B0 specialist

| Reference | CNV | DME | DRUSEN | NORMAL | Support |
|---|---:|---:|---:|---:|---:|
| CNV | 244 | 1 | 2 | 0 | 247 |
| DME | 16 | 230 | 0 | 1 | 247 |
| DRUSEN | 49 | 1 | 177 | 4 | 231 |
| NORMAL | 3 | 3 | 17 | 227 | 250 |

## Paired changes

### DenseNet-201 versus DenseNet-121

cleared false 2, new false 0, new misses 16, ordinary corrected 40, ordinary regressed 18, recovered 23.

- accuracy +2.26 pp (+0.97 to +3.88)
- alert rate +0.51 pp (-0.70 to +1.81)
- ece -1.31 pp (-2.67 to +0.19)
- false rate -0.27 pp (-0.71 to +0.00)
- macro f1 +2.10 pp (+0.76 to +3.81)
- target recall +3.03 pp (-1.68 to +8.66)

### DenseNet-201 versus B0 specialist

cleared false 19, new false 0, new misses 31, ordinary corrected 54, ordinary regressed 33, recovered 16.

- accuracy +2.15 pp (+0.10 to +4.08)
- alert rate -3.49 pp (-5.01 to -1.86)
- ece +2.14 pp (-0.10 to +3.74)
- false rate -2.55 pp (-3.54 to -1.57)
- macro f1 +1.86 pp (-0.24 to +3.81)
- target recall -6.49 pp (-12.40 to +0.00)

### DenseNet-201 versus EfficientNet-B0

cleared false 7, new false 0, new misses 17, ordinary corrected 64, ordinary regressed 19, recovered 38.

- accuracy +4.62 pp (+2.91 to +6.49)
- alert rate +1.44 pp (-0.05 to +2.98)
- ece -2.55 pp (-4.01 to -0.81)
- false rate -0.94 pp (-1.63 to -0.29)
- macro f1 +4.72 pp (+2.84 to +6.78)
- target recall +9.09 pp (+3.40 to +15.15)


See frozen.json for the exact policies and test.json for full-precision values. Use the project root for the reproduction command.

~~~powershell
python scripts/study_v2/d201_study.py oct
python scripts/study_v2/d201_report.py oct
~~~
