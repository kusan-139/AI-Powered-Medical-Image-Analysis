# Conventional training-set size experiment

For each task, test whether giving the retained network more distinct examples during continuation improves its task endpoint at equal compute. The previous 1,024-example experiment showed mixed effects. The source networks already saw development data during their original training. This experiment measures additional diversity during fine-tuning.

Keep the historical test membership fixed. For N eligible test units, draw round(7N/3) and 4N units from the existing training split, producing approximately 70/30 and 80/20 train-to-test counts. Independent validation and calibration roles are outside those percentages. Do not repurpose unused training rows as test cases. Keep the prior 1,024 training IDs inside both larger arms. Draw additions without replacement in proportion to training class (MRI by participant). Use one image per linked skin lesion. Check group, file and decoded hash separation across the archived roles. Report the number of patients or proxy groups as well as rows.

Use the retained MRI ResNet-34 U-Net, skin EfficientNet-B1 with four rotations, chest EfficientNet-B2, and prior conventional OCT EfficientNet-B0. Use the preceding development-selected rates 5e-6, 5e-6, 3e-6 and 1e-6 respectively. Keep loss, normalization buffers, augmentation, AdamW weight decay 0.0001, batch size eight and seed 2026 fixed. For each of the three arms take exactly 4N sample presentations, cycling through independently shuffled permutations of the arm without replacement. Stop at that budget and use the final weights. This gives all three arms equal updates, including the last partial minibatch. Fixed-budget stopping does not satisfy the OCT validation early-stopping publication condition.

Rank the three frozen sizes on the previous validation rule for each task. For MRI first satisfy the 105% FP cap, then prefer fewer missed components, fewer small misses, higher mean patient Dice and higher tenth-percentile Dice. For skin rank by feasible review budget, more melanomas detected, fewer false alerts and ordinary macro F1. For chest rank by specificity at 98% sensitivity, then AUROC. For OCT rank by macro F1. Prefer smaller training size on exact ties. Report both ratios on historical replay as prespecified comparisons. Do not reselect using test outcomes.

Fit each candidate's policy separately on the prior calibration groups. Compare with the retained, unchanged policy and the compute-matched 1,024 control. Report paired cluster bootstrap changes (300 draws, seed 2026). Keep the historical safety and budget criteria. Patient linkage exists for MRI, skin uses lesion linkage, and chest and OCT use filename proxies. No independent confirmation or deployment is planned.

Run from the repository root with CUDA PyTorch:

```powershell
python scripts/study_v2/training_size.py brain skin pneumonia oct
python scripts/study_v2/training_size_eval.py brain skin pneumonia oct
python scripts/study_v2/training_size_report.py
python -m unittest discover -s tests -v
```
