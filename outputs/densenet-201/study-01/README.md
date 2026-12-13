# DenseNet-201 across four imaging tasks

Single-seed historical replay on the project's existing splits. All checkpoints remain offline for this comparison. The serving configuration and project decisions are unchanged. Each linked report contains the full metric comparison, including paired changes. Intervals below are 95% paired bootstrap intervals in percentage points (300 resamples, seed 2026). They describe case variation within this replay and do not capture training seed variation.

| Task | DenseNet-201 result | Comparison and decision |
|---|---|---|
| [Chest X-ray](pneumonia/RESULTS.md) | 36 false alerts among 234 normals and 385/387 pneumonias detected | Specificity improved by 4.27 points over DenseNet-121 (1.06 to 7.55) and 10.26 over B2 (5.65 to 14.32). Prioritize for independent evaluation. |
| [HAM10000](skin/RESULTS.md) | Four rotations referred 77/92 melanomas and 89/1,025 non-melanomas | Tied B1 on detections with one extra false review. Sensitivity change vs B1 was 0.00 points (−5.92 to 7.05). Retain B1. |
| [Brain MRI](brain/RESULTS.md) | 72.40% mean patient Dice and 2/19 components missed | Mean Dice change vs DenseNet-121 was +0.41 points (−2.42 to 3.38). The current ResNet-34 U-Net missed zero components and reached 76.75%. Retain ResNet-34. |
| [OCT](oct/RESULTS.md) | 92.21% accuracy, 3.71% ECE and 162/231 DRUSEN detections | Accuracy increased 2.26 points over DenseNet-121 (0.97 to 3.88). DRUSEN recall increased 3.03 points (−1.68 to 8.66) but fell 6.49 points below the B0 specialist. Keep withheld. |

## Interpretation

- Chest calibration selected the highest inclusive threshold retaining at least 98% sensitivity for each model. DenseNet-201 used 0.993972299 rounded here. Compared with B2 it cleared 29 false alerts, added five, recovered two positives and lost none. The validation-only comparison tied at 98.77% specificity. The historical cohort has 554 images matching an earlier test.
- Skin uses one index image per lesion group, excluding 375 secondary test views. Each model retains ordinary melanoma calls and adds referrals from mean calibrated melanoma probabilities at 0°, 90°, 180° and 270°. DenseNet-201's threshold was 0.187907189. It recovered five melanomas missed by B1 and lost five others. Both were within the 10 per 100 false review limit. The report also shows the stricter rule preserving B1 calls in both DenseNets.
- MRI uses the same 0.50 cutoff and full-slice U-Net evaluation for all encoders. DenseNet-201 missed one entire scan and the only small component. It had fewer empty predictions than DenseNet-121, but seven positive slices had a nonempty prediction outside the reference. All 17 scans were positive.
- OCT used temperature 2.032133558. Calibration reduced ECE from 7.56% to 3.71%, NLL from 0.37632 to 0.23424 and summed Brier from 0.15040 to 0.13091. All 162 predicted DRUSEN were correct. The 69 misses went to CNV (61) and NORMAL (8). At least 185 detections are needed for 80% recall. The specialist detected 177 with 19 false calls.

## Running the selected models

The [selection manifest](../../../models/research/selection.json) links the DenseNet-201 chest checkpoint, retained EfficientNet-B1 skin policy and ResNet-34 U-Net. The OCT entry identifies a withheld local candidate. Its weights are excluded from the public checkout. After [restoring the data](../../../README.md#quick-start), run the following from the project root.

~~~powershell
python main.py --mode dashboard --offline
python main.py --mode evaluate --task all
~~~

## Reproduction in the full local archive

The public repository includes the selected inference weights, comparison code and aggregate reports. The complete training and comparison commands below require additional local archives including earlier DenseNet-121 predictions, calibration records and initialization files.

See the [frozen protocol](PROTOCOL.md). The three DenseNet-201 classifiers started from ImageNet weights. Existing EfficientNet and DenseNet-121 classifier results use their archived training histories. B1 had access to secondary training views. These are model comparisons and cannot isolate the effect of depth. MRI had no prior matching DenseNet or EfficientNet comparison. We trained U-Nets from scratch with DenseNet-201, DenseNet-121 and EfficientNet-B0 encoders. ResNet-34 is the unchanged fourth MRI comparator.

Use the project Python environment from the repository root with the original data, saved controls, manifests and study initialization file. A completed run skips training. For a fresh fit, use a separate project copy with only PROTOCOL.md and densenet201-c1103571.pth in this study directory. Keep the earlier studies in place.

~~~powershell
python scripts/study_v2/d201_study.py pneumonia skin brain oct
python scripts/study_v2/d201_report.py pneumonia skin brain oct
python -m unittest discover -s tests -v
~~~

The original run prepared pixel caches separately and used the runner's --preparing option. The commands above prepare them inline if needed. Regenerable pixel caches and redundant smoke optimizer states were removed after use. Full training checkpoints, membership files, logs, policies and per-case evidence remain. Each task's frozen.json identifies its models and test.json stores full precision metrics. Chest and OCT group resampling uses filename proxies, skin uses lesion groups and MRI uses patients. These historical results require independent confirmation.
