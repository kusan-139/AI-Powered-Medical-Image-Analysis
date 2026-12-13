# Four independent research decisions

Only the four-rotation dermoscopy policy advances to independent data collection. Chest border variation, MRI probability averaging and the OCT sampling change are rejected for the stated objectives. All candidate weights and rules stay offline.

Each percentage-point interval uses paired cluster resampling with 300 draws and seed 2026. Exact engineering checks and counts have their own denominators. Independent rows have no enrolled observations. The OCT calibration rows compare the frozen candidate to its own raw probabilities.

| Task | Criterion | Cohort | Baseline | Candidate | Paired difference | Uncertainty | Required value | Observed outcome | Artifact |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pneumonia | Pixel-preserving border stress at 0.50 | historical replay, 621 images | 65 FP, 1 FN | 18 FP, 59 FN | 117 flips | paired census | reproduce both directions and both classes | passed | [test-replay.csv](pneumonia/20261123-01/test-replay.csv) |
| pneumonia | Historical edge control, matched specificity | historical replay, 234 normals | 174/234 | 133/234 | -17.52 pp | -24.26 to -9.81 pp | increase specificity | failed — 41 fewer normals cleared | [test-replay.json](pneumonia/20261123-01/test-replay.json) |
| pneumonia | Development specificity at matched sensitivity | validation, 162 normals | 160/162 served and control | 160/162 | 0 pp | 0 to 0 pp | strictly exceed both | failed — identical normal decisions | [matched-validation-intervals.json](pneumonia/20261123-01/matched-validation-intervals.json) |
| pneumonia | Calibration-locked sensitivity, ordinary rasters | validation, 461 positives | 444/461 | 444/461 | 0 pp | identical calls | 98% target | failed — both achieved 96.31% on validation | [development.json](pneumonia/20261123-01/development.json) |
| pneumonia | 98% sensitivity | independent pediatric cohort | — | — | — | no independent patients | ≥98% | unmeasurable — no fresh cohort | [frozen.json](pneumonia/20261123-01/frozen.json) |
| pneumonia | Specificity and site flag burden | independent, both outcomes per site | — | — | — | site/protocol missing from replay | above paired served specificity | unmeasurable — no linked site cohort | [linkage.json](pneumonia/20261123-01/linkage.json) |
| skin | v1.1 representative and queue reproduction | 669 calibration groups, 1,117 test lesions | 95 ordinary reviews | 138 score, 159 eight-view | +43, +64 | same 375 secondary test views excluded | unique reviews; preserve all ordinary calls | passed | [test-queues.csv](skin/20261123-01/test-queues.csv) |
| skin | Retain eight-view incremental detections | validation, 63 melanomas | 15 additional with eight | 13 additional with four | −2 melanomas | paired observed counts | ≥80% retained | passed | [val-metrics.json](skin/20261123-01/val-metrics.json) |
| skin | False reviews at selected threshold | validation, 697 non-melanomas | 32/697 ordinary | 58/697 four-view | +26 | paired observed counts | ≤10 per 100 | passed | [val-metrics.json](skin/20261123-01/val-metrics.json) |
| skin | Single-lesion latency p50 | 30 warm paired lesions on RTX 5060 | 114.0 ms | 60.1 ms | -54.0 ms | 30 individual timings saved | lower than eight views | passed | [latency.json](skin/20261123-01/latency.json) |
| skin | Single-lesion latency p95 | 30 warm paired lesions on RTX 5060 | 129.6 ms | 67.7 ms | -61.9 ms | 30 individual timings saved | lower than eight views | passed | [latency.json](skin/20261123-01/latency.json) |
| skin | Melanoma recovery | historical replay, 92 melanomas | 60/92 | 77/92 | +17; +18.48 pp | 10.87 to 27.17 pp | more than ordinary | passed | [test-metrics.json](skin/20261123-01/test-metrics.json) |
| skin | False-review budget | historical replay, 1,025 non-melanomas | 35/1,025 | 88/1,025 | +53 | candidate 6.93 to 10.30 per 100 | ≤10 total false reviews per 100 | passed | [test-metrics.json](skin/20261123-01/test-metrics.json) |
| skin | Flag burden | historical replay, 1,117 lesions | 95 reviews; 8.50/100 | 165 reviews; 14.77/100 | +70; 4.12 per added melanoma | paired census | include ordinary calls and secondary-view exclusions | passed | [test-queues.csv](skin/20261123-01/test-queues.csv) |
| skin | Clinic melanoma recovery | independent consecutive clinic lesions | — | — | — | no patients enrolled | more than ordinary | unmeasurable — no independent clinic cohort | [frozen.json](skin/20261123-01/frozen.json) |
| skin | Clinic false-review budget | independent consecutive clinic lesions | — | — | — | no patients enrolled | ≤10 per 100 non-melanomas | unmeasurable — no independent clinic cohort | [frozen.json](skin/20261123-01/frozen.json) |
| skin | Consecutive clinic workload | independent consecutive clinic lesions | — | — | — | no patients enrolled | report observed reviews per 100 | unmeasurable — no independent clinic cohort | [frozen.json](skin/20261123-01/frozen.json) |
| brain | Archived component/slice/patient replay | historical replay, 17 positive scans | 0/19 missed; 8/192 empty | prior head 0/19; 8/192 | 0, 0 | v1 paired intervals reproduced | reconstruct exact mask-derived counts | passed | [historical.json](brain/20261123-01/historical.json) |
| brain | Complete component misses | development, 22 components | 0/22 | 1/22 | +1 | 0 to 0.15 misses/scan | strict reduction | failed — introduced a miss; no baseline miss to recover | [development/components.csv](brain/20261123-01/development/components.csv) |
| brain | Small component misses | development, 20 scans | 0/0 | 0/0 | — | no small reference component | no increase | unmeasurable — no qualifying small component | [development/components.csv](brain/20261123-01/development/components.csv) |
| brain | Mean FP pixels per scan | development, 20 patients | 5203.45 | 1757.15 | −3446.30 | -4550.30 to -2242.04 pixels | ≤105% of center | passed | [development/results.json](brain/20261123-01/development/results.json) |
| brain | New p10 patient Dice safeguard | development, 20 patients | 71.74% | 60.14% | -11.60 pp | -23.41 to -1.41 pp | at least center p10 Dice | failed — lower tail worsened | [development/paired-intervals.json](brain/20261123-01/development/paired-intervals.json) |
| brain | Empty positive slices | development, 219 positive slices | 2/219 | 37/219 | +35 | +1.50 to +2.00 per scan | reduce misses | failed — more empty positives | [development/slices.csv](brain/20261123-01/development/slices.csv) |
| brain | Complete lesions | independent complete MRI scans | — | — | — | no independent scans | fewer misses | unmeasurable — missing independent scans including negatives | [frozen.json](brain/20261123-01/frozen.json) |
| brain | Small lesions | independent complete MRI scans | — | — | — | no independent scans | no more misses | unmeasurable — missing independent scans including negatives | [frozen.json](brain/20261123-01/frozen.json) |
| brain | False-positive pixels | independent complete MRI scans | — | — | — | no independent scans | ≤105% of paired baseline | unmeasurable — missing independent scans including negatives | [frozen.json](brain/20261123-01/frozen.json) |
| brain | Patient lower tail | independent complete MRI scans | — | — | — | no independent scans | no lower p10 | unmeasurable — missing independent scans including negatives | [frozen.json](brain/20261123-01/frozen.json) |
| brain | False-positive scans | independent complete MRI scans | — | — | — | no independent scans | estimate on genuinely negative scans | unmeasurable — missing independent scans including negatives | [frozen.json](brain/20261123-01/frozen.json) |
| oct | Early stopping, selected by validation macro F1 | 77,259 training, 11,119 validation | control epoch 1 of 13 | candidate epoch 5 of 13 | same patience rule | one matched seed | validation early stopping | passed | [checkpoints/candidate/history.json](oct/20261123-01/checkpoints/candidate/history.json) |
| oct | Development DRUSEN recovery | validation, 793 DRUSEN | 650/793 | 655/793 | +5, 15 corrected and 10 regressed | -0.91 to 2.25 pp | strictly greater than control; all recalls ≥0.80 | passed | [development.json](oct/20261123-01/development.json) |
| oct | Four-class support | historical replay, 975 scans | 247/247/231/250 | 247/247/231/250 | 0 | 612 filename/exact groups | all four positive | passed | [historical-candidate/result.json](oct/20261123-01/historical-candidate/result.json) |
| oct | CNV recall | historical replay, 247 reference images | 246/247 | 246/247 | +0, +0.00 pp | 0.00 to 0.00 pp | ≥0.80 | passed | [historical-candidate/result.json](oct/20261123-01/historical-candidate/result.json) |
| oct | DME recall | historical replay, 247 reference images | 227/247 | 210/247 | -17, -6.88 pp | -11.45 to -2.75 pp | ≥0.80 | passed | [historical-candidate/result.json](oct/20261123-01/historical-candidate/result.json) |
| oct | DRUSEN recall | historical replay, 231 reference images | 125/231 | 127/231 | +2, +0.87 pp | -1.64 to 3.66 pp | ≥0.80 | failed — recall 54.98% | [historical-candidate/result.json](oct/20261123-01/historical-candidate/result.json) |
| oct | NORMAL recall | historical replay, 250 reference images | 248/250 | 240/250 | -8, -3.20 pp | -5.41 to -1.26 pp | ≥0.80 | passed | [historical-candidate/result.json](oct/20261123-01/historical-candidate/result.json) |
| oct | Candidate ECE | historical replay, 975 images | 0.099304 raw | 0.076675 calibrated | -0.022629 | -0.03 to -0.01 | ≤0.05 | failed — exceeds ceiling | [historical-candidate/result.json](oct/20261123-01/historical-candidate/result.json) |
| oct | Candidate NLL | historical replay, 975 images | 0.502499 raw | 0.448045 calibrated | -0.054454 | -0.07 to -0.04 | ≤ own raw | passed | [historical-candidate/result.json](oct/20261123-01/historical-candidate/result.json) |
| oct | Candidate BRIER | historical replay, 975 images | 0.252255 raw | 0.242560 calibrated | -0.009695 | -0.01 to -0.01 | ≤ own raw | passed | [historical-candidate/result.json](oct/20261123-01/historical-candidate/result.json) |
| oct | Temperature leaves decisions invariant | historical replay, 975 rows | raw argmax | calibrated argmax | 0 changes | exact row check | identical every row | passed | [historical-candidate/predictions.csv](oct/20261123-01/historical-candidate/predictions.csv) |
| oct | Withheld behavior | eligible provider raster | CLI / Flask / report / availability | 1 / 503 / 404 / false | as specified | real application entry points | all four states | passed | [entry-points.json](oct/20261123-01/entry-points.json) |
| oct | Support | independent OCT captures | — | — | — | no fresh captures | each class represented | unmeasurable — no untouched OCT cohort | [frozen.json](oct/20261123-01/frozen.json) |
| oct | CNV recall | independent OCT captures | — | — | — | no fresh captures | ≥0.80 | unmeasurable — no untouched OCT cohort | [frozen.json](oct/20261123-01/frozen.json) |
| oct | DME recall | independent OCT captures | — | — | — | no fresh captures | ≥0.80 | unmeasurable — no untouched OCT cohort | [frozen.json](oct/20261123-01/frozen.json) |
| oct | DRUSEN recall | independent OCT captures | — | — | — | no fresh captures | ≥0.80 | unmeasurable — no untouched OCT cohort | [frozen.json](oct/20261123-01/frozen.json) |
| oct | NORMAL recall | independent OCT captures | — | — | — | no fresh captures | ≥0.80 | unmeasurable — no untouched OCT cohort | [frozen.json](oct/20261123-01/frozen.json) |
| oct | Calibrated ECE | independent OCT captures | — | — | — | no fresh captures | ≤0.05 | unmeasurable — no untouched OCT cohort | [frozen.json](oct/20261123-01/frozen.json) |
| oct | Calibrated NLL | independent OCT captures | — | — | — | no fresh captures | ≤ own raw | unmeasurable — no untouched OCT cohort | [frozen.json](oct/20261123-01/frozen.json) |
| oct | Calibrated Brier | independent OCT captures | — | — | — | no fresh captures | ≤ own raw | unmeasurable — no untouched OCT cohort | [frozen.json](oct/20261123-01/frozen.json) |

The four run records include commands, hashes, measurements, limitations and confirmation status. Recruitment definitions and sample-size assumptions are in [cohort intake](COHORT_INTAKE.md).

- [pneumonia run record](pneumonia/20261123-01/RUN.md)
- [skin run record](skin/20261123-01/RUN.md)
- [brain run record](brain/20261123-01/RUN.md)
- [oct run record](oct/20261123-01/RUN.md)
