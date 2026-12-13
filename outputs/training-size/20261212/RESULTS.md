# Does more fine-tuning data help?

The ratios count distinct fine-tuning and historical test units. The same test cases served both ratios. Separate validation and calibration cases were excluded from the ratio. Each task used one seed and a fixed number of updates. The networks had previously trained on development data, so the comparison measures diversity during continuation. Test outcomes are historical replay.

## Brain MRI

Starting checkpoint `models\saved\brain_best.pt`. Rate 5e-06. Each continuation used 299 updates and 2,392 sample presentations. Validation ranked **70/30** first among all three sizes. The higher-ranked expanded arm was **70/30**.

| Membership | Images or slices | Patients, lesions or proxy groups |
| --- | --- | --- |
| pool | 2762 | 76 |
| n1024 | 1024 | 76 |
| r70 | 1395 | 76 |
| r80 | 2392 | 76 |
| validation | 314 | 9 |
| calibration | 255 | 8 |
| historical | 598 | 17 |

| Validation model | Mean Dice at 0.50 |
| --- | --- |
| Starting model | 76.78% |
| 1,024 | 76.69% |
| 70/30 | 77.14% |
| 80/20 | 76.77% |

| Historical replay | Mean Dice | P10 Dice | Missed components | Empty positive slices | FP px/scan |
| --- | --- | --- | --- | --- | --- |
| Starting model | 76.75% | 47.60% | 0 | 8 | 2759.7 |
| 1,024 | 76.23% | 45.96% | 1 | 6 | 2522.2 |
| 70/30 | 75.94% | 47.56% | 1 | 8 | 2417.2 |
| 80/20 | 76.61% | 48.23% | 1 | 6 | 2488.2 |

For context, the earlier learning-rate sweep used different training durations. Its validation-selected 1,024-example model scored as follows.

| Earlier study | Mean Dice | P10 Dice | Missed components | Empty positive slices | FP px/scan |
| --- | --- | --- | --- | --- | --- |
| Prior 1,024 | 76.00% | 46.84% | 1 | 7 | 2399.0 |

| Compared with 1,024 | Primary change (pp) | Paired 95% interval (pp) |
| --- | --- | --- |
| 70/30 | -0.29 | -1.34 to +0.71 |
| 80/20 | +0.38 | -0.35 to +1.17 |

All three arms cover the same 76 training patients. Extra slices increase within-patient coverage. The primary change above is mean patient Dice. Component counts determine whether complete misses improved.

## Skin lesions

Starting checkpoint `models\saved\skin_best.pt`. Rate 5e-06. Each continuation used 559 updates and 4,468 sample presentations. Validation ranked **70/30** first among all three sizes. The higher-ranked expanded arm was **70/30**.

| Membership | Images or slices | Patients, lesions or proxy groups |
| --- | --- | --- |
| pool | 4906 | 4906 |
| n1024 | 1024 | 1024 |
| r70 | 2606 | 2606 |
| r80 | 4468 | 4468 |
| validation | 760 | 760 |
| calibration | 669 | 669 |
| historical | 1117 | 1117 |

| Validation model | Melanomas / false flags at validation budget |
| --- | --- |
| Starting model | 51 / 69 |
| 1,024 | 53 / 69 |
| 70/30 | 53 / 69 |
| 80/20 | 52 / 69 |

| Historical replay | TP | FN | TN | FP | Sensitivity | Specificity | All flags/100 | False flags/100 negatives | Ordinary accuracy | Ordinary macro F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Starting model | 77 | 15 | 937 | 88 | 83.70% | 91.41% | 14.77 | 8.59 | 86.66% | 72.40% |
| 1,024 | 73 | 19 | 947 | 78 | 79.35% | 92.39% | 13.52 | 7.61 | 82.09% | 68.82% |
| 70/30 | 68 | 24 | 962 | 63 | 73.91% | 93.85% | 11.73 | 6.15 | 84.96% | 70.01% |
| 80/20 | 74 | 18 | 915 | 110 | 80.43% | 89.27% | 16.47 | 10.73 | 82.01% | 65.73% |

For context, the earlier learning-rate sweep used different training durations. Its validation-selected 1,024-example model scored as follows.

| Earlier study | TP | FN | TN | FP | Sensitivity | Specificity | All flags/100 | False flags/100 negatives | Ordinary accuracy | Ordinary macro F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Prior 1,024 | 71 | 21 | 937 | 88 | 77.17% | 91.41% | 14.23 | 8.59 | 85.32% | 70.21% |

| Compared with 1,024 | Primary change (pp) | Paired 95% interval (pp) |
| --- | --- | --- |
| 70/30 | -5.43 | -12.12 to +1.39 |
| 80/20 | +1.09 | -5.70 to +7.83 |

Sensitivity above is the proportion of 92 melanomas sent to review. The queue includes every ordinary melanoma call. The historical denominator excludes 375 secondary views.

80/20 exceeded the false-review budget on calibration with mandatory ordinary calls alone. Its replay therefore counts the union of the starting and tuned ordinary melanoma calls, with no additional rotation-score referrals.

## Chest X-rays

Starting checkpoint `models\saved\pneumonia_best.pt`. Rate 3e-06. Each continuation used 311 updates and 2,484 sample presentations. Validation ranked **70/30** first among all three sizes. The higher-ranked expanded arm was **70/30**.

| Membership | Images or slices | Patients, lesions or proxy groups |
| --- | --- | --- |
| pool | 3979 | 2014 |
| n1024 | 1024 | 801 |
| r70 | 1449 | 1043 |
| r80 | 2484 | 1529 |
| validation | 623 | 318 |
| calibration | 604 | 318 |
| historical | 621 | 431 |

| Validation model | Specificity at 98% sensitivity |
| --- | --- |
| Starting model | 98.77% |
| 1,024 | 98.15% |
| 70/30 | 98.77% |
| 80/20 | 98.15% |

| Historical replay | TP | FN | TN | FP | Sensitivity | Specificity | All flags/100 | False flags/100 negatives | Ordinary accuracy | Ordinary macro F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Starting model | 383 | 4 | 174 | 60 | 98.97% | 74.36% | 71.34 | 25.64 | 89.37% | 87.89% |
| 1,024 | 383 | 4 | 182 | 52 | 98.97% | 77.78% | 70.05 | 22.22 | 89.86% | 88.52% |
| 70/30 | 383 | 4 | 175 | 59 | 98.97% | 74.79% | 71.18 | 25.21 | 89.69% | 88.26% |
| 80/20 | 383 | 4 | 178 | 56 | 98.97% | 76.07% | 70.69 | 23.93 | 90.34% | 89.16% |

For context, the earlier learning-rate sweep used different training durations. Its validation-selected 1,024-example model scored as follows.

| Earlier study | TP | FN | TN | FP | Sensitivity | Specificity | All flags/100 | False flags/100 negatives | Ordinary accuracy | Ordinary macro F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Prior 1,024 | 383 | 4 | 177 | 57 | 98.97% | 75.64% | 70.85 | 24.36 | 90.34% | 89.16% |

| Compared with 1,024 | Primary change (pp) | Paired 95% interval (pp) |
| --- | --- | --- |
| 70/30 | -2.99 | -5.49 to -1.22 |
| 80/20 | -1.71 | -3.69 to -0.42 |

Specificity above uses each separately calibrated threshold. Of the 621 historical test images, 554 have a decoded hash matching an earlier historical test.

## Retinal OCT

Starting checkpoint `outputs\balanced-finetuning\20261211\oct\control\weights.pt`. Rate 1e-06. Each continuation used 488 updates and 3,900 sample presentations. Validation ranked **1,024** first among all three sizes. The higher-ranked expanded arm was **70/30**.

| Membership | Images or slices | Patients, lesions or proxy groups |
| --- | --- | --- |
| pool | 77259 | 3634 |
| n1024 | 1024 | 736 |
| r70 | 2275 | 1296 |
| r80 | 3900 | 1794 |
| validation | 1536 | 443 |
| calibration | 11796 | 574 |
| historical | 975 | 612 |

| Validation model | Macro F1 |
| --- | --- |
| Starting model | 91.91% |
| 1,024 | 93.33% |
| 70/30 | 93.24% |
| 80/20 | 93.18% |

| Historical replay | Accuracy | Macro F1 | CNV recall | DME recall | DRUSEN recall | NORMAL recall | ECE | NLL | Brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Starting model | 87.59% | 87.09% | 99.60% | 93.12% | 61.04% | 94.80% | 6.27% | 0.3876 | 0.2005 |
| 1,024 | 87.18% | 86.38% | 99.60% | 91.90% | 55.84% | 99.20% | 7.46% | 0.4216 | 0.2180 |
| 70/30 | 87.28% | 86.56% | 99.60% | 91.09% | 57.58% | 98.80% | 7.03% | 0.3842 | 0.2022 |
| 80/20 | 87.28% | 86.52% | 99.60% | 91.50% | 57.14% | 98.80% | 7.09% | 0.3982 | 0.2072 |

For context, the earlier learning-rate sweep used different training durations. Its validation-selected 1,024-example model scored as follows.

| Earlier study | Accuracy | Macro F1 | CNV recall | DME recall | DRUSEN recall | NORMAL recall | ECE | NLL | Brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Prior 1,024 | 87.08% | 86.34% | 99.60% | 92.31% | 57.14% | 97.20% | 6.66% | 0.4114 | 0.2109 |

| Compared with 1,024 | Primary change (pp) | Paired 95% interval (pp) |
| --- | --- | --- |
| 70/30 | +1.73 | +0.40 to +3.58 |
| 80/20 | +1.30 | +0.00 to +2.91 |

Sensitivity above is DRUSEN recall on 231 images. The previous audit left 50 development/test similarity pairs unresolved for capture identity. The candidate calibration and raw metrics, reliability bins and four-class confusion matrices are in oct/historical.json.

The paired intervals use 300 cluster bootstrap draws with seed 2026. MRI uses patients, skin uses lesion groups, and chest and OCT use filename proxies. Intervals cover evaluation sampling only. MRI includes 17 tumor-positive scans and 19 reference components. A reduction in complete misses requires informative baseline misses. Independent participants are needed for confirmation. OCT used fixed-budget stopping and remains withheld.
