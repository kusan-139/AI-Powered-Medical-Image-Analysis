# Four targeted follow-up experiments

Single-seed historical replay. Validation selected each rule independently. Separate calibration groups set its operating policy. Positive paired differences below mean the candidate measured higher.

## Brain MRI — aligned mirror ensemble

| Historical metric | Starting policy | Candidate | Difference |
|---|---:|---:|---:|
| mean_patient_dice | 0.76751 | 0.76646 | -0.0010524 |
| p10_patient_dice | 0.47599 | 0.49202 | +0.016029 |
| missed | 0 | 0 | +0 |
| missed_small | 0 | 0 | +0 |
| empty_positive | 8 | 7 | -1 |
| nonempty_no_overlap | 0 | 0 | +0 |
| negative_fp | 50 | 38 | -12 |
| mean_fp_per_scan | 2759.7 | 2517.9 | -241.82 |

Paired changes with 95% cluster bootstrap intervals

- mean_Dice: -0.11 percentage points (-1.63 to +1.24)
- p10_Dice: +1.60 percentage points (-8.31 to +5.33)

Criteria and case counts

- patients_improved: 10
- patients_worsened: 7
- empty_slices_recovered: 2
- new_empty_slices: 1
- reduce_component_misses: unmeasurable (zero baseline misses)
- preserve_all_detected_components: passed
- no_extra_small_misses: passed
- lower_tail_safeguard: passed
- mean_FP_cap: passed

## HAM10000 — age and site in four-rotation review

| Historical metric | Starting policy | Candidate | Difference |
|---|---:|---:|---:|
| tp | 77 | 78 | +1 |
| fn | 15 | 14 | -1 |
| tn | 937 | 934 | -3 |
| fp | 88 | 91 | +3 |
| sensitivity | 0.83696 | 0.84783 | +0.01087 |
| specificity | 0.91415 | 0.91122 | -0.0029268 |
| false_per_100_negative | 8.5854 | 8.878 | +0.29268 |
| reviews_per_100 | 14.772 | 15.13 | +0.3581 |
| accuracy | 0.86661 | 0.86661 | +0 |
| macro_f1 | 0.72402 | 0.72402 | +0 |
| auroc | 0.9687 | 0.9687 | +0 |
| ece_10_equal_width_top_label | 0.073138 | 0.073138 | +0 |
| nll | 0.47867 | 0.47867 | +0 |
| brier_multiclass_sum | 0.20569 | 0.20569 | +0 |

Paired changes with 95% cluster bootstrap intervals

- accuracy: +0.00 percentage points (+0.00 to +0.00)
- sensitivity: +1.09 percentage points (+0.00 to +3.43)
- specificity: -0.29 percentage points (-0.74 to +0.20)

Criteria and case counts

- cleared_false: 2
- lost: 0
- new_false: 5
- ordinary_corrected: 0
- ordinary_regressed: 0
- recovered: 1
- development_recovery: failed
- development_budget: passed
- replay_recovery: passed
- replay_budget: passed

## Chest X-rays — RBF SVM and original logit

| Historical metric | Starting policy | Candidate | Difference |
|---|---:|---:|---:|
| tp | 383 | 383 | +0 |
| fn | 4 | 4 | +0 |
| tn | 174 | 175 | +1 |
| fp | 60 | 59 | -1 |
| sensitivity | 0.98966 | 0.98966 | +0 |
| specificity | 0.74359 | 0.74786 | +0.0042735 |
| false_per_100_negative | 25.641 | 25.214 | -0.42735 |
| positive_calls_per_100 | 71.337 | 71.176 | -0.16103 |
| accuracy | 0.89372 | 0.89533 | +0.0016103 |
| macro_f1 | 0.87894 | 0.88152 | +0.0025849 |
| auroc | 0.98583 | 0.98108 | -0.0047483 |
| ece_10_equal_width_top_label | 0.081418 | 0.080218 | -0.0011992 |
| nll | 0.38288 | 0.36128 | -0.021598 |
| brier_multiclass_sum | 0.18956 | 0.1794 | -0.010153 |

Paired changes with 95% cluster bootstrap intervals

- accuracy: +0.16 percentage points (-0.50 to +0.94)
- sensitivity: +0.00 percentage points (+0.00 to +0.00)
- specificity: +0.43 percentage points (+0.00 to +1.35)

Criteria and case counts

- cleared_false: 1
- lost: 0
- new_false: 0
- ordinary_corrected: 3
- ordinary_regressed: 2
- recovered: 0
- matched_development_specificity: failed
- replay_sensitivity: passed
- replay_specificity: passed

## Retinal OCT — DRUSEN offset and temperature

| Historical metric | Starting policy | Candidate | Difference |
|---|---:|---:|---:|
| tp | 141 | 165 | +24 |
| fn | 90 | 66 | -24 |
| tn | 737 | 725 | -12 |
| fp | 7 | 19 | +12 |
| sensitivity | 0.61039 | 0.71429 | +0.1039 |
| specificity | 0.99059 | 0.97446 | -0.016129 |
| false_per_100_negative | 0.94086 | 2.5538 | +1.6129 |
| positive_calls_per_100 | 15.179 | 18.872 | +3.6923 |
| accuracy | 0.8759 | 0.88923 | +0.013333 |
| macro_f1 | 0.87094 | 0.8874 | +0.016461 |
| auroc | 0.98182 | 0.98238 | +0.00055869 |
| ece_10_equal_width_top_label | 0.062654 | 0.025841 | -0.036813 |
| nll | 0.38759 | 0.30977 | -0.077824 |
| brier_multiclass_sum | 0.20055 | 0.17319 | -0.027362 |
| CNV_recall | 0.99595 | 0.9919 | -0.0040486 |
| DME_recall | 0.93117 | 0.93117 | +0 |
| DRUSEN_recall | 0.61039 | 0.71429 | +0.1039 |
| NORMAL_recall | 0.948 | 0.908 | -0.04 |
| DRUSEN_to_CNV | 81 | 61 | -20 |
| CNV_to_DRUSEN | 0 | 1 | +1 |
| DRUSEN_to_NORMAL | 8 | 4 | -4 |
| DRUSEN_precision | 0.9527 | 0.89674 | -0.055964 |

Paired changes with 95% cluster bootstrap intervals

- accuracy: +1.33 percentage points (+0.11 to +2.61)
- sensitivity: +10.39 percentage points (+6.52 to +14.29)
- specificity: -1.61 percentage points (-2.65 to -0.71)
- ECE: -3.68 percentage points (-4.91 to -0.70)

Criteria and case counts

- cleared_false: 0
- lost: 0
- new_false: 12
- ordinary_corrected: 24
- ordinary_regressed: 11
- recovered: 24
- development_safeguard: passed
- improved_DRUSEN: passed
- CNV_recall: passed
- DME_recall: passed
- DRUSEN_recall: failed
- NORMAL_recall: passed
- ECE: passed
- nll: passed
- brier_multiclass_sum: passed
- documented_validation_early_stopping: failed

| Candidate calibration metric | Before temperature | After temperature |
|---|---:|---:|
| ece_10_equal_width_top_label | 0.06904 | 0.02584 |
| nll | 0.41540 | 0.30977 |
| brier_multiclass_sum | 0.18471 | 0.17319 |

## Reproduction

Run from the project root with a new output directory.

```powershell
python scripts/study_v2/targeted_followup.py brain skin pneumonia oct --run outputs/targeted-followup/reproduction-01
python scripts/study_v2/report_targeted_followup.py outputs/targeted-followup/reproduction-01
```
