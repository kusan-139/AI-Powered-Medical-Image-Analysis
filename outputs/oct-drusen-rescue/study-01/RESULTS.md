# OCT DRUSEN recovery

Single-seed historical replay of 975 OCT images in 612 filename-derived groups. OCT remains withheld.

| Metric | Starting model | Offset rule | Pair specialist | Threshold only | Trained correction |
|---|---:|---:|---:|---:|---:|
| accuracy | 87.59% | 88.92% | 90.05% | 90.05% | 90.15% |
| macro_F1 | 87.09% | 88.74% | 89.96% | 89.96% | 89.99% |
| ECE | 6.27% | 2.58% | 1.57% | 1.57% | 1.55% |
| NLL | 0.3876 | 0.3098 | 0.2860 | 0.2860 | 0.2692 |
| Brier | 0.2005 | 0.1732 | 0.1524 | 0.1524 | 0.1475 |
| CNV_recall | 99.60% | 99.19% | 98.79% | 98.79% | 99.19% |
| CNV_precision | 71.10% | 75.62% | 78.21% | 78.21% | 76.80% |
| DME_recall | 93.12% | 93.12% | 93.12% | 93.12% | 93.12% |
| DME_precision | 97.87% | 97.87% | 97.87% | 97.87% | 97.87% |
| DRUSEN_recall | 61.04% | 71.43% | 76.62% | 76.62% | 73.16% |
| DRUSEN_precision | 95.27% | 89.67% | 90.31% | 90.31% | 94.41% |
| NORMAL_recall | 94.80% | 90.80% | 90.80% | 90.80% | 94.00% |
| NORMAL_precision | 96.34% | 97.84% | 97.84% | 97.84% | 97.11% |
| false_DRUSEN_per_100_other | 0.9409 | 2.5538 | 2.5538 | 2.5538 | 1.3441 |
| True DRUSEN classified as CNV | 81 | 61 | 49 | 49 | 55 |
| True DRUSEN classified as DME | 1 | 1 | 1 | 1 | 1 |
| True DRUSEN classified as DRUSEN | 141 | 165 | 177 | 177 | 169 |
| True DRUSEN classified as NORMAL | 8 | 4 | 4 | 4 | 6 |

## Development and calibration

Training used 43208 images from 3634 filename groups. Counts in CNV, DME, DRUSEN, NORMAL order were [24960, 1755, 6068, 10425]. Validation selected epoch 1 of 7.

| Frozen arm | Validation DRUSEN detected | Historical raw → calibrated ECE | Historical raw → calibrated NLL | Historical raw → calibrated Brier |
|---|---:|---:|---:|---:|
| specialist | 733/793 | 5.00% → 1.57% | 0.3382 → 0.2860 | 0.1563 → 0.1524 |
| threshold | 733/793 | 1.57% → 1.57% | 0.2860 → 0.2860 | 0.1524 → 0.1524 |
| residual | 713/793 | 3.56% → 1.55% | 0.2796 → 0.2692 | 0.1503 → 0.1475 |

Calibration cutoffs and temperatures were fitted on separate filename groups. The 50 unresolved development/test similarity pairs and repeated use of this historical cohort limit generalization.

[Decision gates](decision.json) · [Paired 95% intervals](paired-differences.csv) · [Case corrections and regressions](corrections.csv) · [Reliability and confusion](test-metrics.json) · [Frozen policy](frozen.json)

## Reproduction

From the project root using the archived backbone and specialist artifacts, run these commands with a fresh destination.

```powershell
$run = "outputs/oct-drusen-rescue/reproduction-01"
python scripts/study_v2/oct_rescue_features.py $run
python scripts/study_v2/oct_drusen_rescue.py $run
python scripts/study_v2/report_oct_drusen_rescue.py $run
```
