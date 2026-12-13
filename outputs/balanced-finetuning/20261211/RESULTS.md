# Half-rate, balanced full-network fine-tuning

AdamW updated the entire network at 0.00001. Both arms started at identical approved weights (the staged weights for OCT). The control used conventional sampling. The balanced arm changed training exposure while keeping input transforms, losses, optimizer and batch size fixed. All outcomes below are historical replays.

## Brain MRI

Both arms used 1,024 of 2,762 eligible training units per epoch. Validation used 314 units. Training group counts were 76 for control and 76 for balanced sampling. Class counts below follow the manifest class order.

| Training arm | Training class counts | Selected epoch / epochs | Validation selection score |
|---|---|---|---|
| control | 679, 345 | 2 / 2 | 0.76993 |
| balanced | 544, 480 | 1 / 2 | 0.74716 |

The 1,024 control training IDs and their input order matched the prior 0.00002 experiment.

| Policy | Mean patient Dice | 10th percentile | Missed lesions / 19 | Missed small / 1 | Empty positive slices / 192 | FP pixels/scan |
|---|---|---|---|---|---|---|
| balanced | 76.41% | 46.12% | 0 | 0 | 4 | 2,725.2 |
| control | 75.38% | 45.75% | 0 | 0 | 6 | 2,321.1 |
| historical_head | 71.74% | 45.19% | 0 | 0 | 8 | 2,119.9 |
| logistic | 76.49% | 47.32% | 0 | 0 | 8 | 2,609.2 |
| prior_head | 76.63% | 47.09% | 0 | 0 | 8 | 2,635.4 |
| prior_network | 74.10% | 44.95% | 1 | 0 | 8 | 2,219.9 |
| prior_threshold_only | 76.57% | 46.91% | 0 | 0 | 8 | 2,584.1 |
| served | 76.75% | 47.60% | 0 | 0 | 8 | 2,759.7 |
| threshold_only | 76.57% | 46.91% | 0 | 0 | 8 | 2,584.1 |

At the balanced arm's locked threshold of 0.60, 5 patients improved in Dice versus served and 12 worsened. All 17 scans contain tumor, so scan-level specificity is unmeasurable. The threshold-only arm applies the new calibration rule to the original weights. The prior network used a different MRI threshold-selection rule, so its end-to-end difference includes that decision.

On the same positive slices, 4 previously empty predictions acquired foreground and 0 became empty. Foreground on negative slices changed from 50 to 66 of 406.

**Decision. Reject the balanced change for this objective.** Failed criteria include mean patient Dice, tenth percentile patient Dice.

## Skin lesions

Both arms used 1,024 of 4,906 eligible training units per epoch. Validation used 760 units. Training group counts were 1024 for control and 1024 for balanced sampling. Class counts below follow the manifest class order.

| Training arm | Training class counts | Selected epoch / epochs | Validation selection score |
|---|---|---|---|
| control | 31, 45, 99, 10, 84, 741, 14 | 2 / 2 | 0.63230 |
| balanced | 87, 105, 156, 48, 144, 427, 57 | 2 / 2 | 0.72042 |

The 1,024 control training IDs and their input order matched the prior 0.00002 experiment.

| Policy | TP | FN | TN | FP | Sensitivity | Specificity | Flags / 100 | Ordinary accuracy | Ordinary macro F1 |
|---|---|---|---|---|---|---|---|---|---|
| balanced | 73 | 19 | 945 | 80 | 79.35% | 92.20% | 13.70 | 83.89% | 70.64% |
| control | 75 | 17 | 954 | 71 | 81.52% | 93.07% | 13.07 | 84.96% | 65.57% |
| eight | 73 | 19 | 939 | 86 | 79.35% | 91.61% | 14.23 | 86.66% | 72.40% |
| four | 77 | 15 | 937 | 88 | 83.70% | 91.41% | 14.77 | 86.66% | 72.40% |
| logistic | 68 | 24 | 934 | 91 | 73.91% | 91.12% | 14.23 | 86.84% | 73.52% |
| prior_head | 76 | 16 | 937 | 88 | 82.61% | 91.41% | 14.68 | 86.57% | 72.66% |
| prior_network | 71 | 21 | 947 | 78 | 77.17% | 92.39% | 13.34 | 83.62% | 66.10% |
| score | 67 | 25 | 954 | 71 | 72.83% | 93.07% | 12.35 | 86.66% | 72.40% |
| served | 60 | 32 | 990 | 35 | 65.22% | 96.59% | 8.50 | 86.66% | 72.40% |

Reference labels include 92 melanomas and 1,025 non-melanomas. The same 375 secondary views were excluded for all rules. The balanced policy sent 153 lesions to review, with 7.80 false reviews per 100 non-melanomas. Independent clinic workload remains unknown.

Against four, balanced sampling recovered 2 positives, lost 6, cleared 29 false alerts and added 21. Paired 95% sensitivity and specificity change intervals are in results.json. Ordinary argmax and the operating-point counts use different decisions.

**Decision. Reject the balanced change for this objective.** Failed criteria include melanomas detected, ordinary seven-class macro F1, four-view validation detections.

## Chest X-rays

Both arms used 1,024 of 3,979 eligible training units per epoch. Validation used 623 units. Training group counts were 801 for control and 820 for balanced sampling. Class counts below follow the manifest class order.

| Training arm | Training class counts | Selected epoch / epochs | Validation selection score |
|---|---|---|---|
| control | 262, 762 | 2 / 2 | 0.98148 |
| balanced | 379, 645 | 2 / 2 | 0.98148 |

The 1,024 control training IDs and their input order matched the prior 0.00002 experiment.

| Policy | TP | FN | TN | FP | Sensitivity | Specificity | Flags / 100 | Ordinary accuracy | Ordinary macro F1 |
|---|---|---|---|---|---|---|---|---|---|
| balanced | 383 | 4 | 174 | 60 | 98.97% | 74.36% | 71.34 | 88.57% | 86.89% |
| control | 385 | 2 | 175 | 59 | 99.48% | 74.79% | 71.50 | 93.72% | 93.21% |
| logistic | 383 | 4 | 176 | 58 | 98.97% | 75.21% | 71.01 | 89.21% | 87.73% |
| prior_head | 383 | 4 | 174 | 60 | 98.97% | 74.36% | 71.34 | 89.37% | 87.89% |
| prior_network | 384 | 3 | 164 | 70 | 99.22% | 70.09% | 73.11 | 93.08% | 92.43% |
| served | 383 | 4 | 174 | 60 | 98.97% | 74.36% | 71.34 | 89.37% | 87.89% |

The 621 historical images include 387 pneumonia and 234 normals. The 98% sensitivity thresholds were locked on 604 calibration images. The earlier and current historical tests share 554 decoded-image hashes.

Changing the artificial border at the separate ordinary 0.50 threshold flipped 143/621 balanced-arm decisions, 171/621 conventional-arm decisions and 117/621 archived served decisions.

Against logistic, balanced sampling recovered 0 positives, lost 0, cleared 5 false alerts and added 7. Paired 95% sensitivity and specificity change intervals are in results.json. Ordinary argmax and the operating-point counts use different decisions.

**Decision. Reject the balanced change for this objective.** Failed criteria include matched operating-point specificity, ordinary accuracy, matched validation specificity.

## Retinal OCT

Both arms used 1,024 of 77,259 eligible training units per epoch. Validation used 1,536 units. Training group counts were 736 for control and 988 for balanced sampling. Class counts below follow the manifest class order.

| Training arm | Training class counts | Selected epoch / epochs | Validation selection score |
|---|---|---|---|
| control | 331, 101, 80, 512 | 1 / 2 | 0.91914 |
| balanced | 331, 101, 80, 512 | 1 / 2 | 0.91944 |

| Validation policy | DRUSEN recall on the same 1,536 images |
|---|---|
| staged | 80.00% |
| control | 83.64% |
| balanced | 76.36% |

| Policy | Accuracy | Macro F1 | CNV | DME | DRUSEN | NORMAL | Calibrated ECE | NLL | Summed Brier |
|---|---|---|---|---|---|---|---|---|---|
| balanced | 77.64% | 76.61% | 99.60% | 76.11% | 39.39% | 92.80% | 14.80% | 0.7569 | 0.3835 |
| control | 87.59% | 87.09% | 99.60% | 93.12% | 61.04% | 94.80% | 6.27% | 0.3876 | 0.2005 |
| prior_group_head | 84.41% | 83.86% | 99.60% | 85.02% | 54.98% | 96.00% | 7.67% | 0.4480 | 0.2426 |
| staged | 86.77% | 85.84% | 99.60% | 91.90% | 54.11% | 99.20% | 7.24% | 0.4175 | 0.2213 |

| Balanced OCT class | Reference support | Precision | Recall | Corrected vs staged | Regressed vs staged |
|---|---|---|---|---|---|
| CNV | 247 | 55.78% | 99.60% | 0 | 0 |
| DME | 247 | 98.95% | 76.11% | 2 | 41 |
| DRUSEN | 231 | 91.92% | 39.39% | 5 | 39 |
| NORMAL | 250 | 94.69% | 92.80% | 0 | 16 |

The balanced temperature was 1.69497. Raw → calibrated ECE was 18.35% → 14.80%, NLL 1.1585 → 0.7569, and summed Brier 0.4088 → 0.3835. Every argmax was preserved. The highest bin contained 711 images with 97.53% mean confidence and 80.87% accuracy.

The archived prediction writer hashes image IDs. This run hashes manifest paths. Joining through the manifest verified all 975 image IDs, labels and groups before replay. The original MRI evaluator and corrected OCT-aware evaluator are preserved by digest under evaluator-sources. The regression fixture records the failed path-key join, successful image-ID join and rejection of mismatched groups.

**Decision. Reject the balanced change for this objective.** Failed criteria include validation DRUSEN recall improvement, DME recall, DRUSEN recall, DRUSEN improvement, calibrated ECE.

## Interpretation and reproduction

Selection used development data, followed by group-disjoint calibration and hash-verified replay. MRI validation patients had contributed to original checkpoint development. Skin uses verified lesion groups. Chest and OCT use filename-derived grouping where participant linkage is unavailable. Percentile intervals use 300 identical paired resamples with seed 2026. The conventional low-rate control separates the balancing intervention from the common learning rate in this study. The search covered one smaller rate and one balancing rule per task.

For a fresh reproduction use an isolated repository copy containing the protocol, data and archived references. Start with empty per-task output folders in that copy. For byte-identical evaluator provenance on an already frozen run, use the matching evaluator-sources file with scripts/study_v2 on PYTHONPATH.

```powershell
python scripts/study_v2/balanced_train.py brain oct skin pneumonia
python scripts/study_v2/balanced_eval.py brain oct skin pneumonia
python scripts/study_v2/balanced_verify.py paths
python scripts/study_v2/balanced_diagnostics.py brain pneumonia oct
python scripts/study_v2/balanced_report.py
python -m unittest discover -s tests -v
python scripts/study_v2/balanced_verify.py integrity
```

## Independent intake

The [cohort intake specification](../../research-v2/COHORT_INTAKE.md) gives eligibility, exclusions, reference diagnoses, linkage, required metadata and sample-size rationale for each task. The following commands pin the actual trained bundle. Use a new output directory and substitute the curator-adjudicated JSONL path. Historical failures remain recorded when new data are scored.

```powershell
python scripts/study_v2/balanced_score.py brain --bundle-sha256 42daea79738632f27f4a11c4c927766de3fdb51f54ed190d18feb652c49de08e --manifest "intake/brain.jsonl" --out "outputs/independent-balanced/brain"
python scripts/study_v2/balanced_score.py skin --bundle-sha256 7c8b210cfb7092ccf95635b9addc16db658fb3748fc69d013eaa84231a0f3d44 --manifest "intake/skin.jsonl" --out "outputs/independent-balanced/skin"
python scripts/study_v2/balanced_score.py pneumonia --bundle-sha256 f4449106faf9011d8422e6df206a0ac40d8aab1f229984a056c6a5ae150e94ca --manifest "intake/pneumonia.jsonl" --out "outputs/independent-balanced/pneumonia"
python scripts/study_v2/balanced_score.py oct --bundle-sha256 0c87f7899ff0a7fce58bae6a0a6a60d66eed5f172bf439dfc7b1f92e59fc4005 --manifest "intake/oct.jsonl" --out "outputs/independent-balanced/oct"
```

Each task has a development-only rehearsal under its run folder. The runner checks bundle, policy, source and candidate checkpoint digests before inference. The OCT rehearsal uses the staged research weights. Fresh outcomes require an independent cohort.

## Execution record

The initial invocation trained MRI. The first MRI evaluator invocation failed during module import before any scoring. The corrected invocation completed and its source is archived by SHA-256. On continuation MRI already had a frozen result. OCT had a smoke checkpoint and training membership, with no completed epoch or selected weights. Skin, chest and OCT each ran the training command followed by evaluation. OCT restarted from its verified staged checkpoint and seed. The logs are training.log, brain/evaluation.log, brain/evaluation-run.log, continued-training.log and continued-evaluation.log. The baseline and final suite commands were python -m unittest discover -s tests -v. The new OCT archive-key regression accounts for the additional test in the final suite.
