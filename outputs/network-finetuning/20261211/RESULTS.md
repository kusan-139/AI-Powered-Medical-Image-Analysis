# Full-network fine-tuning on the three local cohorts

These are paired historical replays. Each continuation updated the encoder, starting from the approved checkpoint. The matched output-layer control received identical example IDs, order, augmentations, loss, learning rate and checkpoint selection. All candidates remain offline.

## Brain MRI

Training used 1,024 of 2,762 eligible training units, for two passes. Epoch 1 was selected. The run updated 24,436,369 trainable parameters. The L2 change in the first encoder convolution was 0.015883. The locked threshold was 0.90000000.

| Policy | Mean Dice | P10 Dice | Empty / 192 positive slices | Missed / 19 components | FP pixels/scan | Negative slices marked / 406 |
|---|---|---|---|---|---|---|
| head | 76.63% | 47.09% | 8 | 0 | 2,635.4 | 50 |
| historical_head | 71.74% | 45.19% | 8 | 0 | 2,119.9 | 27 |
| logistic | 76.49% | 47.32% | 8 | 0 | 2,609.2 | 50 |
| network | 74.10% | 44.95% | 8 | 1 | 2,219.9 | 40 |
| served | 76.75% | 47.60% | 8 | 0 | 2,759.7 | 50 |
| threshold_only | 76.57% | 46.91% | 8 | 0 | 2,584.1 | 50 |

The served center-slice ResNet-34 U-Net supplies the prior overlap reference. The historical head had the lowest previous false-pixel burden. The three-slice comparison used separate development folds. All 17 replay scans contained tumor. Scan specificity and a reduction from zero missed components are unmeasurable.

Against served masks, 7 patients improved and 10 worsened in Dice. On positive slices, 2 formerly empty predictions became nonempty and 2 became empty.

**Decision. Reject this continuation. One previously detected lesion was wholly missed and lower-tail patient Dice fell.**

At the original 0.50 threshold the same fine-tuned weights gave mean Dice 75.38%, tenth-percentile Dice 47.30%, 1 missed components and 3,263.4 FP pixels/scan. This is a threshold diagnostic. The calibration-locked result governs the decision.

## Skin lesions

Training used 1,024 of 4,906 eligible training units, for two passes. Epoch 2 was selected. The run updated 7,173,671 trainable parameters. The L2 change in the first encoder convolution was 0.004408. The locked threshold was 0.20992915.

| Policy | TP | FN | TN | FP | Sensitivity | Specificity | All reviews or alerts / 100 | Ordinary accuracy | Ordinary macro F1 |
|---|---|---|---|---|---|---|---|---|---|
| eight | 73 | 19 | 939 | 86 | 79.35% | 91.61% | 14.23 | 86.66% | 72.40% |
| four | 77 | 15 | 937 | 88 | 83.70% | 91.41% | 14.77 | 86.66% | 72.40% |
| head | 76 | 16 | 937 | 88 | 82.61% | 91.41% | 14.68 | 86.57% | 72.66% |
| logistic | 68 | 24 | 934 | 91 | 73.91% | 91.12% | 14.23 | 86.84% | 73.52% |
| network | 71 | 21 | 947 | 78 | 77.17% | 92.39% | 13.34 | 83.62% | 66.10% |
| score | 67 | 25 | 954 | 71 | 72.83% | 93.07% | 12.35 | 86.66% | 72.40% |
| served | 60 | 32 | 990 | 35 | 65.22% | 96.59% | 8.50 | 86.66% | 72.40% |

Against four, the network recovered 2 positives, lost 8, cleared 31 false alerts and added 21. The 95% paired intervals for sensitivity and specificity differences were -12.89 to +0.00 and -0.25 to +2.24 percentage points.

Skin denominators are 92 melanomas and 1,025 non-melanomas. All policies used 1,117 verified lesion groups and excluded 375 secondary views. The network queue includes the served ordinary calls. Temperature was fitted on 669 separate calibration lesions. Paired intervals cluster by lesion. Participant linkage is unavailable.

**Decision. Reject this continuation for the melanoma review objective. Retain the existing offline four-rotation rule.**

| Ordinary class | Support | Prior logistic-head recall | Network recall |
|---|---|---|---|
| akiec | 34 | 61.76% | 55.88% |
| bcc | 49 | 65.31% | 79.59% |
| bkl | 108 | 62.04% | 62.96% |
| df | 11 | 72.73% | 63.64% |
| mel | 92 | 63.04% | 44.57% |
| nv | 808 | 95.67% | 92.82% |
| vasc | 15 | 73.33% | 66.67% |

| Validation policy | Ordinary macro F1 | Melanomas queued | False reviews |
|---|---|---|---|
| head | 75.31% | 49/63 | 58/697 |
| network | 70.85% | 49/63 | 61/697 |
| served | 75.31% | 49/63 | 58/697 |

| Ordinary one-vs-rest score | AUROC | Average precision |
|---|---|---|
| head | 0.9312 | 0.6879 |
| logistic | 0.9217 | 0.6803 |
| network | 0.9056 | 0.5785 |
| served | 0.9312 | 0.6862 |

## Chest X-rays

Training used 1,024 of 3,979 eligible training units, for two passes. Epoch 2 was selected. The run updated 8,423,939 trainable parameters. The L2 change in the first encoder convolution was 0.008240. The locked threshold was 0.09529286.

| Policy | TP | FN | TN | FP | Sensitivity | Specificity | All reviews or alerts / 100 | Ordinary accuracy | Ordinary macro F1 |
|---|---|---|---|---|---|---|---|---|---|
| head | 383 | 4 | 174 | 60 | 98.97% | 74.36% | 71.34 | 89.37% | 87.89% |
| logistic | 383 | 4 | 176 | 58 | 98.97% | 75.21% | 71.01 | 89.21% | 87.73% |
| network | 384 | 3 | 164 | 70 | 99.22% | 70.09% | 73.11 | 93.08% | 92.43% |
| served | 383 | 4 | 174 | 60 | 98.97% | 74.36% | 71.34 | 89.37% | 87.89% |

Against logistic, the network recovered 1 positives, lost 0, cleared 7 false alerts and added 19. The 95% paired intervals for sensitivity and specificity differences were +0.00 to +0.92 and -9.32 to -0.41 percentage points.

The operating thresholds were fitted on 604 calibration images. The replay includes 387 pneumonia and 234 normal images. Intervals use filename-derived groups. Of these images, 554 share decoded hashes with an earlier test.

**Decision. Reject this continuation for the matched-sensitivity specificity objective.**

| Validation policy | Specificity at matched 98% sensitivity | TP at locked threshold | TN at locked threshold |
|---|---|---|---|
| head | 98.77% | 444/461 | 160/162 |
| network | 96.91% | 449/461 | 158/162 |
| served | 98.77% | 444/461 | 160/162 |

At the separate 0.50 stress operating point, changing only the letterbox border flipped 174/621 network decisions versus 117/621 for the archived served network.

| Ordinary one-vs-rest score | AUROC | Average precision |
|---|---|---|
| head | 0.9858 | 0.9913 |
| logistic | 0.9831 | 0.9874 |
| network | 0.9812 | 0.9874 |
| served | 0.9858 | 0.9913 |

## Reproduction

Use an isolated copy of the repository with the same data, archived models and frozen protocol. These commands use the fixed study path in that copy. The training command also performs a one-batch checkpoint reload for each task. Historical results do not establish performance on new patients. The candidate policy and weights must both match the frozen digests.

```powershell
python scripts/study_v2/finetune_networks.py brain skin pneumonia
python scripts/study_v2/evaluate_networks.py brain skin pneumonia
python scripts/study_v2/network_diagnostics.py brain skin pneumonia
python scripts/study_v2/verify_network_entrypoints.py
python scripts/study_v2/report_networks.py
python -m unittest discover -s tests -v
```

Paired records, all operating-point counts, confidence intervals, membership, training history, calibration policies, checkpoint weights and SHA-256 digests are stored by task. decisions.csv lists historical criteria and observed outcomes. No independent cohort was scored.
