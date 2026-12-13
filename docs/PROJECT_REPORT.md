# Historical project report — superseded

These three-epoch results are retained as historical evidence only. Skin evaluation had confirmed duplicate leakage, and MRI training used mismatched targets. See [the repair protocol](REPAIR_PROTOCOL.md) and [measured repair results](REPAIR_RESULTS.md) for the current pipeline. The DICOM adapter described below is no longer an accepted inference path.

This project trains separate models on public chest X-ray, skin lesion and brain MRI datasets. The dashboard presents test results linked by SHA-256 to the saved model used to compute them.

## Evaluation protocol

- Chest X-ray validation uses filename-derived groups. Possible matches to the source test groups are excluded from the training pool.
- HAM10000 holds out complete lesion IDs. LGG MRI holds out complete patient directories.
- Classification reports include test sample counts, confusion matrices, macro precision, macro recall, macro F1 and AUC-ROC. Brain reports include mean per-slice Dice, IoU and pixel accuracy. Two empty masks receive a perfect overlap score, so brain reports also show Dice restricted to slices with annotated foreground.
- The metrics describe the local held-out splits. The single-frame DICOM adapter changes the input format and has no dedicated model-performance evaluation.

Run `python main.py --mode evaluate --task all` after training to generate the current reports under `outputs/reports/`. Historical reports from earlier revisions lack checkpoint provenance and are skipped by the dashboard.

## Verified baseline

Three-epoch runs produced the following local held-out results.

| Task | Test samples | Results |
| --- | ---: | --- |
| Pneumonia | 624 | Accuracy 85.42%, AUC-ROC 0.8729, macro F1 0.8349 |
| Skin | 1,497 | Accuracy 64.66%, macro F1 0.1279, below the 66.80% majority-class accuracy baseline |
| Brain | 598 | Mean Dice 0.7183 across all slices and 0.3726 across the 192 slices with annotated foreground |

The classifiers used ImageNet initialization. The brain baseline started from random initialization. These runs verify the workflow and expose the limits of the initial models, particularly minority-class recognition for skin and foreground overlap for brain.
