# Brain MRI • DenseNet-201 comparison

Single-seed historical replay on 598 examples in 17 groups. All differences use DenseNet-201 minus the named control. Intervals are paired 95% percentile intervals with 300 group resamples and seed 2026. Lower error, miss and false alert metrics are preferable. No change to serving or release status.

test 598 (17 groups) | train 2762 (76 groups) | val 569 (17 groups)


| Measure | EfficientNet-B0 | DenseNet-121 | DenseNet-201 | ResNet-34 | Δ vs EfficientNet-B0 | Δ vs DenseNet-121 | Δ vs ResNet-34 |
|---|---:|---:|---:|---:|---:|---:|---:|
| mean patient dice | 71.46% | 71.98% | 72.40% | 76.75% | +0.93 pp | +0.41 pp | -4.36 pp |
| p10 patient dice | 45.36% | 44.10% | 47.18% | 47.60% | +1.82 pp | +3.09 pp | -0.42 pp |
| patient iou | 59.04% | 61.14% | 61.19% | 64.99% | +2.15 pp | +0.05 pp | -3.80 pp |
| Mean slice Dice | 73.25% | 85.73% | 82.77% | 83.47% | +9.52 pp | -2.96 pp | -0.70 pp |
| Mean slice IoU | 70.10% | 82.52% | 79.66% | 80.26% | +9.55 pp | -2.86 pp | -0.60 pp |
| dice foreground | 67.21% | 68.59% | 68.74% | 74.56% | +1.53 pp | +0.15 pp | -5.82 pp |
| iou foreground | 57.41% | 58.57% | 59.03% | 64.56% | +1.63 pp | +0.46 pp | -5.52 pp |
| pixel accuracy | 99.56% | 99.62% | 99.62% | 99.62% | +0.06 pp | +0.00 pp | +0.00 pp |
| negative slice false positive pixel fraction | 0.06% | 0.02% | 0.02% | 0.07% | -0.04 pp | +0.00 pp | -0.05 pp |
| positive slices | 192 | 192 | 192 | 192 | +0 | +0 | +0 |
| empty positive | 13 | 15 | 12 | 8 | -1 | -3 | +4 |
| nonempty no overlap | 2 | 0 | 7 | 0 | +5 | +7 | +7 |
| lesions | 19 | 19 | 19 | 19 | +0 | +0 | +0 |
| small | 1 | 1 | 1 | 1 | +0 | +0 | +0 |
| Wholly missed components | 0 | 2 | 2 | 0 | +2 | +0 | +2 |
| Missed small components | 0 | 0 | 1 | 0 | +1 | +1 | +1 |
| missed scans | 0 | 1 | 1 | 0 | +1 | +0 | +1 |
| Negative slices with foreground | 97 | 25 | 43 | 50 | -54 | +18 | -7 |
| Total false positive pixels | 56915 | 28485 | 32290 | 46915 | -24625 | +3805 | -14625 |
| Mean FP pixels / scan | 3347.94118 | 1675.58824 | 1899.41176 | 2759.70588 | -1448.52941 | +223.82353 | -860.29412 |

Each network is a U-Net with the named encoder, threshold 0.5. Dice and IoU are reported at patient and slice level. The original 17 scans are all positive. No negative-scan false-alarm rate or improvement over zero missed reference components can be established.

### DenseNet-201 versus densenet121

- mean_dice +0.41 pp (-2.42 to +3.38)
- p10_dice +3.09 pp (-8.95 to +12.56)
- Patient Dice improved in 6 and worsened in 10.
- empty positives recovered 8, newly missed 5.
- lesions recovered 1, newly missed 1.

### DenseNet-201 versus efficientnet-b0

- mean_dice +0.93 pp (-2.80 to +4.37)
- p10_dice +1.82 pp (-23.82 to +10.65)
- Patient Dice improved in 11 and worsened in 6.
- empty positives recovered 5, newly missed 4.
- lesions recovered 0, newly missed 2.

### DenseNet-201 versus resnet34

- mean_dice -4.36 pp (-9.88 to +0.40)
- p10_dice -0.42 pp (-44.02 to +4.52)
- Patient Dice improved in 6 and worsened in 11.
- empty positives recovered 1, newly missed 5.
- lesions recovered 0, newly missed 2.


See frozen.json for the exact policies and test.json for full-precision values. Use the project root for the reproduction command.

~~~powershell
python scripts/study_v2/d201_study.py brain
python scripts/study_v2/d201_report.py brain
~~~
