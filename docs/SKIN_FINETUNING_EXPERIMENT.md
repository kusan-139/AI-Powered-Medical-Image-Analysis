# Dermoscopy fine-tuning experiment

The full fine-tuning baseline is repair-v3, epoch 26. On the existing validation split it reached 72.20% macro F1, with unweighted NLL 1.4415 and melanoma recall 58.47%. At epoch 4 the corresponding values were 67.05%, 0.5105 and 69.49%. The weighted losses for epochs 26 and 4 were 2.3121 and 0.7314. Epoch 26 was the only baseline checkpoint within 0.002 of peak validation macro F1.

The partial holdout run reached validation early stopping at epoch 13 and selected epoch 3. Its selected validation macro F1 was 26.49%, with unweighted NLL 0.9995 and melanoma recall 28.81%. The best macro F1 after unfreezing was 11.66% at epoch 12. Saved weight comparisons verified that only the classifier head changed during the first three epochs, and that only the head and the intended two stages changed after unfreezing. This result supports keeping the full fine-tuning baseline on the original split while the paired folds run.

The partial recipe trains the classifier head at an initial learning rate of 0.0001 for three epochs while keeping the backbone parameters and running statistics frozen. Starting at epoch four it trains the final two EfficientNet-B1 MBConv stages at 0.00001. The final projection and preceding layers stay frozen. The plateau scheduler begins tracking validation scores when the partial recipe first unfreezes the two stages. Both recipes use the existing early-stopping rule. Among checkpoints within 0.002 of peak validation macro F1, lower unweighted validation NLL selects the checkpoint. Epoch logs retain every class's recall, including melanoma.

Three folds stratify the original training and validation lesion groups by class, including verified duplicates within their assigned groups. Each recipe uses the same images and augmentation within a fold. Both recipes compute class weights from that fold's training images using the original weighting formula. The separate calibration and internal test groups are reserved. The lock uses mean paired-fold macro F1 and uses mean validation NLL to break a difference of at most 0.002.

Run these commands from the repository root. Runs save their own checkpoints and resume automatically from the last completed epoch when the same command is repeated. Wait for the completed fold comparisons before locking the recipe. The final command evaluates the lock on the previously inspected internal test, using only the calibration split for temperature fitting. Experiment artifacts live under `models/runs/skin-finetuning/`.

```powershell
python scripts/compare_skin_finetuning.py --recipe partial
python scripts/compare_skin_finetuning.py --all-folds
python scripts/compare_skin_finetuning.py --lock
# If the lock chose full fine-tuning, run its holdout recipe to save the selected snapshot.
python scripts/compare_skin_finetuning.py --recipe full
python scripts/compare_skin_finetuning.py --evaluate-locked
```

The chest epoch 11 calibration sweep used the supplied sensitivity target of 98.71%, drawn from the previously reported baseline operating point. The candidate threshold of 0.6750 achieved 98.82% sensitivity and 96.83% specificity on calibration. The default 0.5 gave 99.12% sensitivity and the same 96.83% specificity on calibration. The threshold remains 0.5. The MRI reference remains the epoch 17 checkpoint.
