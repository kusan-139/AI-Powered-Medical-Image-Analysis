# Conventional learning-rate sweep

Each task started from its retained research checkpoint. Three full-network AdamW continuations received the same 1,024 conventional training examples and identical augmented minibatches. Rate and epoch selection used development data. Only the selected positive rate was evaluated on the historical cohort. The unchanged starting policy provides the paired reference.

## Brain MRI

Training started from `models\saved\brain_best.pt`. Validation selected **5e-6** at epoch 1 on 314 units.

| Validation rate | Epoch | Mean patient Dice | P10 Dice | Missed components | Empty positives | FP pixels/scan |
|---|---|---|---|---|---|---|
| unchanged | — | 76.78% | 59.30% | 0 | 9 | 2777.0 |
| 1e-6 | 2 | 76.68% | 60.66% | 0 | 9 | 2702.7 |
| 3e-6 | 1 | 77.08% | 61.89% | 0 | 10 | 2885.9 |
| 5e-6 | 1 | 77.11% | 61.67% | 0 | 11 | 2781.7 |

| Historical policy | Mean Dice | P10 Dice | Missed / 19 | Empty / 192 | Negative slices marked / 406 | FP pixels/scan |
|---|---|---|---|---|---|---|
| start | 76.75% | 47.60% | 0 | 8 | 50 | 2759.7 |
| threshold_only | 76.57% | 46.91% | 0 | 8 | 50 | 2584.1 |
| tuned | 76.00% | 46.84% | 1 | 7 | 33 | 2399.0 |

Across 17 patients, Dice improved for 9 and fell for 8. On positive slices, 1 previously empty predictions gained foreground and 0 became empty. Start threshold 0.50, threshold-only 0.60, tuned 0.75. All scans were tumor-positive.

With the original 0.50 threshold, the selected network missed 1 components, left 7 positive slices empty, and gave mean Dice 76.47% with 2884.6 false-positive pixels per scan.

**Decision.** Keep the starting reference. The tuned candidate missed the following criteria — mean_patient_dice, p10_patient_dice, missed.

## Skin lesions

Training started from `models\saved\skin_best.pt`. Validation selected **5e-6** at epoch 1 on 760 units.

| Validation rate | Epoch | Melanomas detected / 63 | False reviews / 697 | Ordinary macro F1 |
|---|---|---|---|---|
| unchanged | — | 51 | 69 | 75.31% |
| 1e-6 | 2 | 49 | 69 | 76.12% |
| 3e-6 | 2 | 49 | 67 | 64.91% |
| 5e-6 | 1 | 52 | 64 | 66.64% |

Validation queue counts use a provisional threshold fitted on validation. Historical queue counts use a threshold fitted on separate calibration lesions.

| Historical policy | TP | FN | TN | FP | Sensitivity | Specificity | All flags / 100 | Accuracy | Macro F1 |
|---|---|---|---|---|---|---|---|---|---|
| start | 77 | 15 | 937 | 88 | 83.70% | 91.41% | 14.77 | 86.66% | 72.40% |
| tuned | 71 | 21 | 937 | 88 | 77.17% | 91.41% | 14.23 | 85.32% | 70.21% |

The tuned policy recovered 0 positives, lost 6, cleared 16 false flags and introduced 16 new false flags. Accuracy and macro F1 use ordinary predictions.

The tuned queue used 8.59 false reviews per 100 non-melanomas. Both arms used the first eligible image of each verified lesion group and excluded 375 secondary views.

**Decision.** Keep the starting reference. The tuned candidate missed the following criteria — melanomas detected, ordinary macro F1.

## Chest X-rays

Training started from `models\saved\pneumonia_best.pt`. Validation selected **3e-6** at epoch 2 on 623 units.

| Validation rate | Epoch | Specificity at 98% sensitivity | AUROC | Ordinary accuracy |
|---|---|---|---|---|
| unchanged | — | 98.77% | 0.9972 | 98.23% |
| 1e-6 | 2 | 98.77% | 0.9972 | 97.59% |
| 3e-6 | 2 | 98.77% | 0.9977 | 97.27% |
| 5e-6 | 2 | 98.15% | 0.9975 | 96.47% |

| Historical policy | TP | FN | TN | FP | Sensitivity | Specificity | All flags / 100 | Accuracy | Macro F1 |
|---|---|---|---|---|---|---|---|---|---|
| start | 383 | 4 | 174 | 60 | 98.97% | 74.36% | 71.34 | 89.37% | 87.89% |
| tuned | 383 | 4 | 177 | 57 | 98.97% | 75.64% | 70.85 | 90.34% | 89.16% |

The tuned policy recovered 0 positives, lost 0, cleared 3 false flags and introduced 0 new false flags. Accuracy and macro F1 use ordinary predictions.

The historical logistic head had 383/387 positives and 58 false alerts. The source cohort contains 554 images with decoded hashes also present on an earlier historical test.

At ordinary 0.50, changing only the artificial border flipped 117 starting decisions and 123 tuned decisions out of 621. This is a separate perturbation measurement.

**Decision.** Keep the starting reference. The tuned candidate missed the following criteria — matched validation specificity.

## Retinal OCT

Training started from `outputs\balanced-finetuning\20261211\oct\control\weights.pt`. Validation selected **1e-6** at epoch 1 on 1,536 units.

| Validation rate | Epoch | Macro F1 | CNV | DME | DRUSEN | NORMAL |
|---|---|---|---|---|---|---|
| unchanged | — | 91.91% | 95.41% | 98.77% | 83.64% | 95.82% |
| 1e-6 | 1 | 93.53% | 96.22% | 98.77% | 81.82% | 97.91% |
| 3e-6 | 1 | 93.07% | 96.49% | 98.77% | 76.36% | 98.28% |
| 5e-6 | 1 | 92.63% | 96.49% | 98.77% | 74.55% | 98.15% |

| Historical policy | Accuracy | Macro F1 | CNV | DME | DRUSEN | NORMAL | ECE | NLL | Summed Brier |
|---|---|---|---|---|---|---|---|---|---|
| start | 87.59% | 87.09% | 99.60% | 93.12% | 61.04% | 94.80% | 6.27% | 0.3876 | 0.2005 |
| tuned | 87.08% | 86.34% | 99.60% | 92.31% | 57.14% | 97.20% | 6.66% | 0.4114 | 0.2109 |

| Class | Support | Tuned precision | Recovered | Lost | Recall difference, 95% interval |
|---|---|---|---|---|---|
| CNV | 247 | 70.49% | 0 | 0 | 0.00% to 0.00% |
| DME | 247 | 97.85% | 0 | 2 | -2.31% to 0.00% |
| DRUSEN | 231 | 97.06% | 0 | 9 | -6.44% to -1.72% |
| NORMAL | 250 | 94.55% | 6 | 0 | 0.79% to 4.33% |

Temperature 1.86385 preserved every argmax. Calibration changed ECE from 10.56% to 6.66%, NLL from 0.6576 to 0.4114, and summed Brier from 0.2301 to 0.2109. The highest bin contained 810 images with mean confidence 97.54% and accuracy 91.36%.

**Decision.** Keep the starting reference. The tuned candidate missed the following criteria — DRUSEN recall, DRUSEN detections vs starting model, top-label ECE.

## Reproduction

Use an isolated repository copy with the frozen protocol and source datasets. Run from the project root. Each task directory contains its training membership, per-rate checkpoints and histories, selected policy, and paired predictions or mask-derived scan, slice and component records. The historical cohorts have already informed the research questions. Intervals use 300 paired cluster bootstrap draws, seed 2026. MRI has participant linkage, skin uses lesion groups, and OCT and chest use filename-derived groups.

```powershell
python scripts/study_v2/lr_sweep_train.py brain skin pneumonia oct
python scripts/study_v2/lr_sweep_eval.py brain skin pneumonia oct
python scripts/study_v2/lr_sweep_verify.py paths
python scripts/study_v2/lr_sweep_diagnostics.py brain
python scripts/study_v2/lr_sweep_diagnostics.py skin
python scripts/study_v2/lr_sweep_diagnostics.py pneumonia
python scripts/study_v2/lr_sweep_diagnostics.py oct
python scripts/study_v2/lr_sweep_report.py
python -m unittest discover -s tests -v
python scripts/study_v2/lr_sweep_verify.py results
```

## Independent evaluation

The [cohort intake specification](../../research-v2/COHORT_INTAKE.md) defines the required metadata, reference standards, linkage, exclusions and enrollment rationale. The following commands pin the selected weights and calibration policy. Provide an adjudicated manifest and a new output directory. Development rehearsal scores are engineering checks.

```powershell
python scripts/study_v2/lr_sweep_external.py brain --bundle-sha256 b76de8cf18cde1ad8d8452fc1dec27ee58e4e60ef24dfce17d9914f63be60c2f --manifest "intake/brain.jsonl" --out "outputs/independent-lr/brain"
python scripts/study_v2/lr_sweep_external.py skin --bundle-sha256 196587a5320ec68822b71b4649e27975898871d32ad9eba2672a809bb3ffa708 --manifest "intake/skin.jsonl" --out "outputs/independent-lr/skin"
python scripts/study_v2/lr_sweep_external.py pneumonia --bundle-sha256 db68e0a1facb9fc1b4a7d13e3c88a27a1f441958206f0b12a786e0ea4f6f59d4 --manifest "intake/pneumonia.jsonl" --out "outputs/independent-lr/pneumonia"
python scripts/study_v2/lr_sweep_external.py oct --bundle-sha256 399c0768f7b778dfd85807f3d51231b254533ccd0887307eb1f324b8d251660a --manifest "intake/oct.jsonl" --out "outputs/independent-lr/oct"
```
