# Measured results

## Chest X-ray v2

Training completed through validation early stopping after 26 epochs. Epoch 18 was selected with 98.41% validation balanced accuracy. The calibrated model is served from `models/saved/pneumonia_efficientnet_b2.pt`. The matching evaluation is in `outputs/reports/pneumonia_eval_provider_v3.json`.

On the 621 image internal provider test, accuracy was 89.37%, balanced accuracy was 85.98%, and macro F1 was 87.89%. Pneumonia sensitivity was 99.74% and specificity was 72.22% at the fixed 0.5 threshold. This test shares 554 decoded images with the previous chest test and the two populations differ.

The Retinal OCT audit and split counts are in the [dataset guide](DATASET_GUIDE.md). Smoke-run results are stored separately from evaluated model results.

## Historical Repair-v3 results

The chest results below are for the retired dataset and checkpoint.

All values below come from saved evaluation/status artifacts. Test labels were not used for checkpoint selection, temperature fitting, or threshold selection. These are repaired internal tests that had previously been inspected, not external clinical validation.

## Training completion

| Task | Completed epochs | Selected epoch | Selected validation metric | Actual stopping reason |
|---|---:|---:|---|---|
| pneumonia | 19 | 11 | balanced_accuracy: 98.59% | validation early stopping |
| skin | 34 | 26 | f1: 72.20% | validation early stopping |
| brain | 25 | 17 | patient_dice: 76.43% | validation early stopping |

Checkpoint replacement and patience reset both require improvement greater than 0.002; the selected checkpoint need not be a tiny higher raw peak within that tolerance. Initial 20-minute operational interruptions were resumed. The initial chest disk-write failure and later skin host-memory allocation failure are preserved in verification logs; neither is reported as convergence.

## Before and after

| Task / metric | Preserved legacy reference | Repair-v3 |
|---|---:|---:|
| pneumonia: accuracy | 85.42% | 84.47% |
| pneumonia: macro F1 | 83.49% | 81.65% |
| pneumonia: AUROC | 87.29% | 96.44% |
| skin: accuracy | 64.66% | 83.38% |
| Skin: melanoma sensitivity | 0.60% | 68.45% |
| skin: macro F1 | 12.79% | 71.27% |
| skin: AUROC | 54.83% | 96.19% |
| MRI: lesion-positive slice Dice, correct pairs | 44.94% | 74.56% |
| MRI: all-slice Dice, correct pairs | 75.63% | 83.47% |

The chest test population changed from 624 to 618 images, and skin from 1,497 to 1,492, after deduplication/group repair. Those percentages are not controlled comparisons on identical test populations. The MRI test remains 598 slices/17 participants, but preprocessing and training were repaired. Its stale 37.26% lesion Dice report is superseded; 44.94% was reproduced for the old weights using correct pairs. The old skin evaluation is affected by confirmed leakage and is only historical context.

## Detection and calibration

| Task | Balanced accuracy | Majority accuracy | Raw NLL → calibrated NLL | Raw ECE → calibrated ECE | Group-bootstrap macro F1 interval |
|---|---:|---:|---|---|---|
| pneumonia | 79.66% | 62.62% | 1.0317 → 0.5478 | 13.89% → 11.99% | 78.52%–85.04% |
| skin | 69.43% | 66.76% | 1.5565 → 0.5617 | 15.19% → 6.78% | 65.16%–75.35% |

Pneumonia sensitivity: 98.71%; specificity: 60.61% at the prespecified 0.5 threshold.


ECE uses ten equal-width top-label probability bins. Brier score, per-class AUROC/average precision, precision/recall/F1/support, confusion matrices, raw/calibrated probability arrays, and reliability diagrams are in each run directory. The 95% intervals resample documented groups; unknown patient linkage limits independence for both classifiers.

## Segmentation

Patient-aggregated Dice: **76.75%**, 95% participant-bootstrap interval **69.80%–83.49%** (17 participants, 300 resamples).
Lesion-positive slice IoU: 64.56%. Empty predictions on positive slices: **8/192**. Negative slices with any false foreground: **50/406**. False-positive pixel fraction on negative slices: 0.07%.
The empty-mask baseline gives patient Dice 0.00%, lesion-slice Dice 0.00%, all-slice Dice 67.89%, and pixel accuracy 99.03%. This is why pixel accuracy is not a headline quality metric.
Both-empty Dice/IoU is 1 and one-empty overlap is 0. Patient masks aggregate all slices before computing overlap. Patient-level distributions are saved in the JSON. No lesion-level matching score or mask confidence claim is made.

## Integrity and execution checks

- Full image/mask hashes, explicit pair geometry/values, label checks, and group/content separation passed.
- Preparation was rerun and reproduced the same immutable manifest bytes.
- All 18 published duplicate pairs were matched; the six original crossings are resolved by transitive group assignment.
- All three GPU smoke runs verified finite gradients, actual weight updates, and exact checkpoint reload; smoke metrics were not published as model quality.
- The focused test suite includes exact uninterrupted-vs-resumed training comparison of weights, optimizer, scheduler, RNG/shuffle state, and stopping state.
- Original checkpoint hashes were checked against the preserved provenance inventory after archival.
- End-to-end inference, source-tensor equality, Flask prediction/report/history endpoints, Grad-CAM/mask images, and invalid uploads were checked.

All 16 focused regression tests passed. API checks used Flask's test client. The server started successfully on localhost, but the in-app browser could not connect, so live browser rendering and interaction are not claimed as verified.

| Task | Eligible source-test images | Blank/low-contrast rejection | Wrong-modality challenge | Pixelated challenge |
|---|---|---|---|---|
| brain | 584/598 | passed | accepted — unresolved OOD limitation | accepted — unresolved degradation limitation |
| pneumonia | 618/618 | passed | abstained | accepted — unresolved degradation limitation |
| skin | 1492/1492 | passed | accepted — unresolved OOD limitation | accepted — unresolved degradation limitation |

Model metrics use the full test population; source-image eligibility is reported separately. The MRI channel-identity rejection was removed after 131 training images were found to have repeated channels; numeric preprocessing was unchanged. Low-contrast peripheral MRI slices can still be rejected by the application. These are limited challenge checks, not a validated general OOD detector. Patient independence is unverified for chest/skin, rare classes and the MRI cohort remain small, pediatric chest generalization is unmeasured, acquisition confounding remains, and 23,364 perceptual-similarity candidates are unreviewed. Clinical/external validation remains absent.

## Implemented files

| Files | Purpose |
|---|---|
| `main.py`, `src/config.yaml`, `src/utils/config.py` | Preparation/calibration/resume CLI, explicit budgets, no default epoch cap, strict configuration loading. |
| `src/data/manifests.py`, `data_loader.py`, `datasets.py` | Versioned grouped splits, hashes, exclusion evidence, strict pairing, manifest-backed loaders. |
| `src/preprocessing/preprocess.py`, `image_io.py` | Shared modality contracts, aspect-aware geometry, joint masks, explicit invalid-input handling. |
| `src/training/trainer.py`, `stopping.py` | Reproducible training, weighted objectives, scheduling, validation stopping, atomic resumable checkpoints. |
| `src/models/cnn_classifier.py`, `unet_segmentation.py`, `checkpoint.py` | Stable classification head, empty-target-aware segmentation objective, strict artifact compatibility. |
| `src/evaluation/evaluator.py`, `validated_metrics.py`, `metrics.py`, `plots.py` | Calibration, complete metrics/baselines/intervals, saved predictions, traceable figures/publication. |
| `src/inference/predictor.py`, `src/explainability/gradcam.py` | Calibrated inference and inverse-letterbox masks/Grad-CAM. |
| `src/dashboard/app.py`, static JS, template | Reject legacy artifacts, trace reports/history, calibrated-score labels, meaningful MRI metrics. |
| `tests/test_pipeline.py`, `scripts/*.py`, `requirements-repair.lock.txt` | Regression, integrity, legacy evidence, inference checks, delivery report, dependency versions. |

## Artifacts and commands

- `pneumonia`: resumable `models/runs/repair-v3/pneumonia/latest.pt`; selected `best.pt`; published `models/saved/pneumonia_efficientnet_b2.pt`; measured `models/runs/repair-v3/pneumonia/evaluation.json`.
- `skin`: resumable `models/runs/repair-v3/skin/latest.pt`; selected `best.pt`; published `models/saved/skin_efficientnet_b1.pt`; measured `models/runs/repair-v3/skin/evaluation.json`.
- `brain`: resumable `models/runs/repair-v3/brain/latest.pt`; selected `best.pt`; published `models/saved/brain_unet_resnet34.pt`; measured `models/runs/repair-v3/brain/evaluation.json`.

## Audited split counts

| Task | Split | Images | Documented groups | Class counts |
|---|---|---:|---:|---|
| pneumonia | train | 3526 | 1799 | Normal: 948, Pneumonia: 2578 |
| pneumonia | val | 667 | 341 | Normal: 180, Pneumonia: 487 |
| pneumonia | calibration | 466 | 246 | Normal: 126, Pneumonia: 340 |
| pneumonia | test | 618 | 403 | Normal: 231, Pneumonia: 387 |
| pneumonia | excluded | 28 | 24 | Normal: 4, Pneumonia: 24 |
| skin | train | 6632 | 4906 | akiec: 216, bcc: 343, bkl: 735, df: 74, mel: 737, nv: 4435, vasc: 92 |
| skin | val | 999 | 760 | akiec: 31, bcc: 49, bkl: 110, df: 12, mel: 118, nv: 664, vasc: 15 |
| skin | calibration | 890 | 669 | akiec: 29, bcc: 45, bkl: 98, df: 7, mel: 90, nv: 608, vasc: 13 |
| skin | test | 1492 | 1117 | akiec: 51, bcc: 77, bkl: 156, df: 22, mel: 168, nv: 996, vasc: 22 |
| skin | excluded | 2 | 2 | nv: 2 |
| brain | train | 2762 | 76 | Background: 1766, Tumor: 996 |
| brain | val | 569 | 17 | Background: 384, Tumor: 185 |
| brain | calibration | 0 | 0 |  |
| brain | test | 598 | 17 | Background: 406, Tumor: 192 |
| brain | excluded | 0 | 0 |  |

Only MRI groups establish known participant separation. Excluded rows remain in the audit; source files are preserved. The 551 earlier chest source exclusions are recorded separately as described in the protocol.

Run the commands in [REPAIR_PROTOCOL.md](REPAIR_PROTOCOL.md) to reproduce preparation, smoke checks, training/resume, calibration, evaluation, and inference. Selected/source/manifest hashes are in the artifacts. Verification evidence is in `outputs/repair-v3-verification/`. Older source/data/model evidence remains in `outputs/legacy_before_repair_v3/`.

No target accuracy or clinical reliability is promised.
