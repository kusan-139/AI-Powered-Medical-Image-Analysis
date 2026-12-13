# MRI threshold and adjacent-slice experiment

The threshold sweep used the published epoch 17 checkpoint and all 17 validation patients, comprising 569 slices. At 0.50 the patient Dice was 76.43% and 12 of 185 annotated slices had empty predictions. False foreground occurred on 43 of 384 negative slices and occupied 0.0351% of negative-slice pixels. The audit uses raster pixel counts because physical spacing is unavailable.

| Threshold | Patient Dice | Empty predictions on positive slices | False foreground on negative slices | Mean false-positive pixels per scan, all slices |
|---:|---:|---:|---:|---:|
| 0.05 | 75.31% | 10/185 | 80/384 | 5,638 |
| 0.45 | 76.44% | 12/185 | 45/384 | 3,873 |
| 0.50 | 76.43% | 12/185 | 43/384 | 3,765 |
| 0.55 | 76.41% | 12/185 | 40/384 | 3,664 |

The 12 misses at 0.50 occurred in six scans. They included 1 of 3 positive slices with 1–99 reference pixels, 4 of 29 with 100–499, and 7 of 153 with 500 or more. By relative position across the entire numeric scan range, misses were 1/7, 8/106, and 3/72 positive slices in the first, middle and last thirds. The saved slice table includes the exact index, size and peak model score.

Of 77 marked components on negative slices, 21 had at most ten pixels. Those small components accounted for 77 of the 8,826 marked pixels. Thirty-nine components were connected to a prediction on another slice under 26-neighbor connectivity. This includes components that may extend an otherwise true prediction onto a negative slice. The largest negative-slice component had 1,055 pixels. No component filtering was applied. Lowering the threshold to 0.05 added two positive slices with foreground, with no implication that the recovered pixels overlap the target. The fixed 0.50 point remains the comparison baseline.

## Adjacent slices and paired development folds

The context U-Net accepts nine channels. It receives the same three source channels used by the baseline for each of the previous, center and next slices. It predicts the center mask. Numeric slice indices are local to a scan folder. A missing immediate neighbor at a gap or boundary is replaced with the current slice. All three slices share the same sampled spatial augmentation, and only the center mask is supervised. The experiment builds on the three-slice input pattern used in adjacent-slice segmentation research. [GDNet study](https://pubmed.ncbi.nlm.nih.gov/42506134/)

The completed three-slice holdout run stopped at epoch 28 and selected epoch 20. Validation patient Dice was 75.89%, with 14 empty predictions on positive slices and 3,202 mean false-positive pixels per scan. The original center-only checkpoint gave 76.43%, 12 empty predictions and 3,765 mean false-positive pixels per scan on the same 17 patients. The holdout result trades lower false foreground for more empty positive slices. The original served checkpoint remains the baseline.

The holdout experiment uses the original training and validation split. Three paired folds rotate the 93 development patients through outer validation. In each fold the models train on the same 50 patients, select checkpoints on the same 12, and are scored on the same 31 outer patients. The 17 internal test participants are excluded. Each fold compares both models at 0.50. A second comparison chooses the context threshold on inner validation to maximize patient Dice within that fold's center-only mean false-positive pixel burden. The outer report records the actual burden, empty masks, and outcomes for patients in the lowest center-only Dice quartile.

The scan review score is one minus the overlap Dice of the two independently trained predictions. A poor mask is defined for this experiment as scan Dice below 0.60. The inner validation set chooses the disagreement threshold under an illustrative 25% review cap. Outer validation reports the fraction of poor masks caught and the fraction of scans reviewed. It also reports complete misses and a variant that explicitly flags both-empty scans. Shared misses can produce no disagreement, and flagging both-empty scans can increase workload beyond the calibrated cap.

```powershell
python scripts/audit_brain_thresholds.py
python scripts/compare_brain_context.py --smoke
python scripts/compare_brain_context.py
python scripts/compare_brain_context.py --all-folds
```

Checkpoints and paired reports are saved under `models/runs/mri-context/`. Interrupted runs resume from their latest checkpoint. Completed folds retain the chosen weights, history and evaluation after releasing their large optimizer checkpoint. Review findings depend on the completed paired runs.

The first fold was interrupted by insufficient disk space on November 15 and resumed on November 22 from its last completed epoch. Training remained finite after resume. All 22 regression tests passed, including exact center-channel agreement, numeric slice indexing, gap handling and joint training geometry. The empty-mask UI was checked with populated and empty API response fixtures and displays “No foreground predicted” for the empty case.

## Completed paired results

All six runs reached validation early stopping. Each of the 93 development patients appears in outer validation once. The 17 internal test patients were excluded throughout this comparison. The table pools the three outer folds, with 1,181 positive slices. Threshold choices of 0.20, 0.65 and 0.35 for the context arm came from the respective inner validation sets.

| Outer-validation result | Center-only at 0.50 | Three-slice at 0.50 | Three-slice with inner-selected thresholds |
|---|---:|---:|---:|
| Mean patient Dice | 76.93% | 78.79% | 78.71% |
| 10th percentile patient Dice | 46.96% | 56.98% | 58.04% |
| Positive slices with empty prediction | 63/1,181 | 72/1,181 | 76/1,181 |
| Mean false-positive pixels per scan | 3,751 | 3,295 | 3,513 |

At 0.50 the three-slice model gained 1.86 percentage points of mean patient Dice. Its descriptive paired patient-bootstrap 95% interval for that gain was 0.37–3.40 points, using 300 resamples. False-positive pixels fell by 12.16%, but empty positive-slice predictions increased by nine. The inner-selected thresholds gained 1.78 points of Dice, with an interval of 0.33–3.29 points, and reduced mean false-positive pixels by 6.36%. They increased the empty-mask count by 13. The false-positive budget matched on inner validation did not transfer to every outer fold.

Among the seven lowest-scoring center-only patients in each fold, the mean Dice rose from 50.03% to 57.06% using inner-selected thresholds. Sixteen of these 21 patients improved. This is a descriptive subset selected by center-only performance on outer validation.

The scan-review experiment defined poor masks as aggregate scan Dice below 0.60 and used an illustrative inner-validation review cap of 25%. Disagreement flagged four of 93 outer scans and caught three of 13 poor masks, giving 23.08% poor-mask recall at 4.30% review workload. Adding the both-empty rule produced the same result. No completely empty positive scan occurred in outer validation, so complete-scan miss detection remains unmeasured. In fold two the inner selection chose a threshold above the possible disagreement range, resulting in zero reviews and zero of five poor masks caught. This is a limitation of the current selection rule and calibration sample.

| Fold | Center selected / stopped epoch | Three-slice selected / stopped epoch |
|---|---|---|
| 1 | 15 / 23 | 27 / 35 |
| 2 | 14 / 22 | 17 / 25 |
| 3 | 12 / 20 | 13 / 21 |

The original dashboard checkpoint and 0.50 threshold are retained. The three-slice study supports better overlap and lower average false foreground in this development cohort, while the intended reduction in empty positive masks was not achieved. The current disagreement review flag has low recall for poor scans. All chosen fold checkpoints have finite weights, matching class maps and fold fingerprints, and epochs consistent with their stopping records. Checkpoint hashes were attached to the already frozen policies without altering their decisions. Original policy and report hashes are retained in `models/runs/mri-context/artifact_verification.json`. Disposable smoke weights were released after verifying their saved reload proof. Final selected weights, histories, and reports remain available.

Measured artifacts are `models/runs/mri-context/paired_folds_summary.json`, each fold's `outer_validation.json`, and `outputs/repair-v3-verification/mri_validation_audit/threshold_audit.json`. The threshold tradeoff plot and positive-miss/negative-false-foreground overlays are in the validation audit directory.

External validation needs independently sourced scans with patient and scan identifiers, known channel order, reliable slice geometry, and expert masks. If the workflow includes scans from people without tumors, include those scans to measure scan-level false alarms and both-empty review workload. Use a locked pipeline and report patient-bootstrap intervals, the lower tail of scan Dice, empty positive masks and false-positive burden. No matching external cohort was available for this experiment.
