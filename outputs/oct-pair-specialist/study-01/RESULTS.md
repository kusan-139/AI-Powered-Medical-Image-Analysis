# OCT pairwise specialist

Historical replay used 975 images in 612 filename-derived groups. The trained specialist missed the joint point-estimate target. OCT remains withheld.

| Historical metric | Starting model | Offset rule | Cutoff only | Trained specialist |
|---|---:|---:|---:|---:|
| accuracy | 87.59% | 88.92% | 89.23% | 90.05% |
| macro_F1 | 87.09% | 88.74% | 89.07% | 89.96% |
| ECE | 6.27% | 2.58% | 3.12% | 1.57% |
| NLL | 0.3876 | 0.3098 | 0.2973 | 0.2860 |
| Brier | 0.2005 | 0.1732 | 0.1657 | 0.1524 |
| CNV_recall | 99.60% | 99.19% | 99.19% | 98.79% |
| CNV_precision | 71.10% | 75.62% | 76.32% | 78.21% |
| DME_recall | 93.12% | 93.12% | 93.12% | 93.12% |
| DME_precision | 97.87% | 97.87% | 97.87% | 97.87% |
| DRUSEN_recall | 61.04% | 71.43% | 72.73% | 76.62% |
| DRUSEN_precision | 95.27% | 89.67% | 89.84% | 90.31% |
| NORMAL_recall | 94.80% | 90.80% | 90.80% | 90.80% |
| NORMAL_precision | 96.34% | 97.84% | 97.84% | 97.84% |

| Confusion count | Starting model | Offset rule | Cutoff only | Trained specialist |
|---|---:|---:|---:|---:|
| DRUSEN → DRUSEN | 141 | 165 | 168 | 177 |
| DRUSEN → CNV | 81 | 61 | 58 | 49 |
| CNV → DRUSEN | 0 | 1 | 1 | 2 |
| DRUSEN → NORMAL | 8 | 4 | 4 | 4 |
| NORMAL → DRUSEN | 7 | 18 | 18 | 17 |
| CNV → CNV | 246 | 245 | 245 | 244 |

| Role | Images | Filename groups | CNV | DME | DRUSEN | NORMAL |
|---|---:|---:|---:|---:|---:|---:|
| train | 31028 | 973 | 24960 | 0 | 6068 | 0 |
| val | 11119 | 574 | 2679 | 1762 | 793 | 5885 |
| cutoff | 6049 | 287 | 2484 | 653 | 337 | 2575 |
| temperature | 5747 | 287 | 1304 | 855 | 579 | 3009 |
| test | 975 | 612 | 247 | 247 | 231 | 250 |

The head was selected at epoch 1 of 13. The candidate's own temperature fit changed ECE from 5.00% to 1.57%, NLL from 0.3382 to 0.2860 and summed Brier from 0.1563 to 0.1524.

The cutoff-only control uses the same calibration groups and CNV recall constraint as the trained head. The starting model and offset rule keep their frozen policies. Historical outcomes informed the hypothesis. The 50 previously flagged cross-split similarity pairs remain unresolved.

[Absolute intervals](absolute-metrics.csv) · [Paired differences](paired-differences.csv) · [Corrections and regressions](paired-cases-counts.csv) · [Reliability bins and confusion matrices](test-metrics.json)

## Reproduction

Run from the repository root with a new study directory.

```powershell
python scripts/study_v2/oct_pair_features.py outputs/oct-pair-specialist/reproduction-01
python scripts/study_v2/oct_pair_specialist.py outputs/oct-pair-specialist/reproduction-01
python scripts/study_v2/report_oct_pair_specialist.py outputs/oct-pair-specialist/reproduction-01
```
