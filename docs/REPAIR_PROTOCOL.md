# Repair-v3 reproducibility protocol

This is a research pipeline repair, not a clinical validation. The implementation keeps the existing `main.py`, dataset-loader, trainer, evaluator, predictor, and Flask interfaces. The preserved baseline is in `outputs/legacy_before_repair_v3/`; its model contents are retained there, rather than duplicated in the active model directories. No raw images, masks, or source metadata were modified.

## Evidence and split decisions

`scripts/audit_legacy.py` verifies the three-epoch checkpoints and reproduces the positional MRI pairing failure: 2,326/2,762 train, 467/569 validation, and 498/598 test mismatches. Old checkpoints do not fingerprint their preprocessing or targets. The attribution of incorrect targets to the old training run comes from the prior audit; it cannot be proven from weights alone. All legacy evaluations are superseded, and legacy checkpoints are rejected by inference.

The verified Dermoscopy pairs are transcribed from Figure 5 of [Abhishek et al., Scientific Data, 2025](https://www.nature.com/articles/s41597-025-04382-5). The 18 confirmed pairs are encoded in `src/data/manifests.py`; the six crossings in this repository are saved in `outputs/repair-v3-verification/legacy_evidence.json`. The publication's own split counts are not the counts of this repository. The two tentative Figure 6 pairs are not automatically merged.

Union-find connects lesion IDs, all 18 verified pairs, exact file hashes, and exact decoded RGB pixel hashes, including transitive connections. To minimize changes to the previously inspected evaluation population, connected Dermoscopy groups go to their earliest existing development split (train before validation before test). This preserves the broad original class proportions without reshuffling the test population. Exact redundant decoded images are excluded by lexicographically first path. Class-stratified sampling of **groups** reserves 12% of the remaining classifier training groups for calibration with seed 314159. No test labels determine model hyperparameters, thresholds, or temperatures.

| Task | Train images / groups | Validation images / groups | Calibration images / groups | Test images / groups |
|---|---:|---:|---:|---:|
| Chest X-ray | 3,526 / 1,799 | 667 / 341 | 466 / 246 | 618 / 403 |
| Dermoscopy | 6,632 / 4,906 | 999 / 760 | 890 / 669 | 1,492 / 1,117 |
| Brain MRI | 2,762 / 76 | 569 / 17 | Not fitted | 598 / 17 |

Only MRI groups are verified participants. Dermoscopy lesion/duplicate groups do not establish patient independence. Chest filename groups are conservative proxies, not verified patients. The original chest loader already withheld 551 source training images whose filename proxies collided with the source test boundary; that exclusion is retained and individually hashed in `pneumonia_source_exclusions.json`. Another 28 redundant chest copies and two redundant skin copies are recorded as excluded in the manifests. There is no claim that all visually similar images have been resolved: the dHash distance <=4 candidate list contains 23,364 unverified cross-group pairs and is deliberately not treated as proof.

MRI retains the original 76/17/17 participant allocation and all 110 metadata participants. Every image is matched to its exact sibling `<image_stem>_mask.tif`; missing pairs, orphan masks, invalid mask values, dimension mismatches, duplicate paths, and cross-split groups cause errors. The stored manifests are versioned JSONL with original/current split, class, label, mask, source identities, group identity, hashes, image dimensions/mode, and foreground coverage. Re-preparation must produce identical bytes or fail and require a new version.

All test results were previously inspected. The repaired internal test is not an untouched external validation set. Chest and skin test counts changed, so their old and new percentages are not directly comparable on identical populations.

## Preprocessing contract

`src/preprocessing/preprocess.py` is the only tensor-building contract used by datasets and the predictor. It requires finite 8-bit raster RGB, checks shape and size, preserves native orientation, resizes with aspect-preserving centered zero padding, and raises on decoding failures. There are no black-image fallbacks. Image interpolation is linear; masks use nearest neighbor. No normalization statistics are learned on validation or test data.

- Chest: convert to grayscale and replicate to three channels, followed by fixed ImageNet normalization. Training uses rotations within 5 degrees and mild intensity changes. No flips, elastic deformations, cropping, or CLAHE. Source marks/borders remain: no validated anatomy-preserving artifact removal was demonstrated. The metadata-feature probe remains a warning about acquisition differences, not evidence that the CNN uses metadata.
- Skin: RGB color retained, ImageNet normalization, horizontal flips, rotation within 10 degrees, and small intensity changes during training only. No unvalidated hair removal or lesion cropping.
- MRI: the three source raster channels are kept in their original order; channels can repeat (131 training images have identical channels), so channel identity cannot prove wrong modality. Each channel's nonzero 1st/99th percentiles determine per-image clipping/scaling; this is deterministic per input, not population fitting. Image and mask share the same sampled 10-degree rotation. No flips, elastic transforms, or color augmentation. Positive and negative slices are both retained with natural sampling.

`outputs/repair-v3-verification/*_preprocessing.png` contains original, deterministic, and augmented examples; MRI includes positive and negative overlays. Visual review found the selected masks aligned after augmentation. This is a sample review, not expert annotation adjudication.

The dashboard accepts matching source rasters. DICOM and unsupported bit depths are rejected because conversion was not validated with these models. Blank/very-low-contrast inputs abstain; color inputs to the chest task abstain. An initially overrestrictive MRI channel-identity rejection was removed after checking training-source evidence; repeated MRI channels are accepted. These conservative checks are not a general modality recognizer or OOD detector. Some pixelated or wrong-modality images can pass; challenge results are recorded explicitly.

## Training and resume

Classifiers use the existing ImageNet-pretrained EfficientNet-B2/B1 backbones, with a small-initialized classification head and LayerNorm so a final singleton batch is valid. The encoder learning rate is 2e-5 and head rate 1e-4. MRI uses a fresh ResNet34 U-Net, avoiding the corrupted checkpoint and avoiding assuming ImageNet normalization is appropriate for source MRI sequences. Skip connections provide a straightforward spatial baseline; this does not prove it is the optimal architecture for this small cohort.

AdamW weight decay is 1e-4; gradient norm clipping is 1. BF16 autocast is used on supported CUDA hardware; FP16 uses GradScaler where needed. Validation/inference use FP32. Losses and gradient norms must be finite. Classifiers use moderate square-root inverse-frequency loss weighting, fitted from training counts, without oversampling or combined focal weighting. MRI uses mean per-slice 0.5 BCE + 0.5 soft Dice; the Dice term is zero on empty targets and BCE still penalizes false positives. Training keeps all negative slices and all partial batches.

Primary validation metrics are declared before fitting:

| Task | Primary selection metric | Direction |
|---|---|---|
| Chest | Balanced accuracy at fixed 0.5 threshold | Maximize |
| Skin | Macro F1; melanoma recall also logged | Maximize |
| MRI | Equal-patient mean Dice after aggregating each patient's slices | Maximize |

Early stopping requires improvement **greater than 0.002**, with minimum epoch 6 and patience 8. Before epoch 6, non-improvement does not consume patience. Checkpoint selection uses the same meaningful-improvement criterion; a tiny higher raw metric within min_delta need not replace the selected checkpoint. A meaningful improvement resets the counter. ReduceLROnPlateau uses absolute threshold 0.002, patience 2, and factor 0.5, allowing multiple reductions before stopping. `epochs: null` is the default; there is no three-epoch termination. Validation selection never monitors the test data.

`--epochs` and `--max-minutes` are explicit operational budgets. A budget stop is reported as **interrupted before convergence**. The repair session allocated 20 minutes per task attempt after smoke tests; the initial chest attempt also encountered a disk-write failure. Following continuation, runs were resumed without a time cap to reach validation-based stopping. A later host-memory failure interrupted Skin during overlapping training/evaluation; remaining work was scheduled sequentially and resumed from its last complete epoch. Resource errors and cancellation are distinct from early stopping.

Each `latest.pt` saves model, optimizer, scheduler, scaler, completed epoch, Python/NumPy/Torch/CUDA RNG, shuffle-generator state, early stopping state, training history, class mapping, preprocessing contract, and manifest fingerprint. Resume rejects incompatible configurations. Checkpoints are written atomically with a disk-space check; a partial epoch is replayed from the last complete epoch, with its original RNG/order. This is exact epoch-boundary resume, not mid-minibatch resume. Source snapshots, hashes, dependency versions, device information, pretrained configuration, and effective settings accompany runs. Resume attempts retain their own environment/source records.

## Calibration, evaluation, and publication

`calibrate` restores the best validation checkpoint. A bounded scalar temperature is fit by NLL on the separate classifier calibration groups only; identity temperature is retained if optimization worsens development NLL. Both raw and calibrated scores are retained. Class labels use argmax, and the binary threshold is prespecified at 0.5. MRI uses fixed 0.5; average probability within a predicted region is only a descriptive pixel score, never estimated mask correctness.

Evaluation includes confusion matrices, per-class precision/recall/F1/support, macro F1, balanced accuracy, one-vs-rest AUROC and average precision, melanoma sensitivity, pneumonia sensitivity/specificity, and a training-majority-class baseline. Undefined discrimination metrics are null. Calibration metrics are NLL, multiclass summed Brier score, and top-label ECE with ten equal-width bins; reliability diagrams and all test logits/probabilities are saved.

MRI reports lesion-positive slice Dice/IoU, per-patient aggregate Dice/IoU distributions, negative-slice false positives and false-positive pixel fraction, positive-slice empty predictions, and an empty-mask baseline. Both-empty overlap is 1; one-empty overlap is 0. Pixel accuracy is retained for audit but replaced by patient Dice in the dashboard metric strip. No lesion-level matching metric is claimed. The training MRI curve is mean slice Dice; its validation curve is patient-aggregated Dice and the dashboard labels this difference.

95% percentile bootstrap intervals use 300 resamples of MRI participants or the documented classification groups. Unknown patient linkage limits independence for both classifiers. Calibration is not guaranteed to transfer across the observed acquisition/population shift.

Publication copies an internally evaluated, versioned inference artifact into `models/saved/` and writes reports bound to its SHA256 and manifest fingerprint. Incomplete training remains labeled in the artifact/report/dashboard. Legacy reports cannot match the version check. Training history also carries checkpoint and file hashes. No stale fallback is permitted when a model or calibration is unavailable.

## Commands (PowerShell, repository root)

The measured environment used Python 3.14 on Windows. `requirements-repair.lock.txt` records the exact runtime dependency closure; use the CUDA 12.8 wheel index for the pinned Torch packages before installing that lock file. The broader `requirements.txt` is a convenience setup and does not reproduce exact versions. Full package and hardware records accompany each run.

```powershell
# The preserved original split JSON is an input to this minimal-boundary repair.
python main.py --mode prepare
python scripts/audit_legacy.py
python scripts/verify_data.py
python -m unittest discover -s tests -v
python main.py --mode train --task all --smoke

# Fresh runs stop on sustained validation non-improvement, without an epoch cap.
python main.py --mode train --task all

# Resume an existing interrupted run; omit the time budget to run to early stopping.
python main.py --mode train --task pneumonia --resume models/runs/repair-v3/pneumonia/latest.pt
python main.py --mode train --task skin --resume models/runs/repair-v3/skin/latest.pt
python main.py --mode train --task brain --resume models/runs/repair-v3/brain/latest.pt

python main.py --mode calibrate --task all
python main.py --mode evaluate --task all
python scripts/check_inference.py
python scripts/audit_input_coverage.py
python scripts/write_repair_report.py
python main.py --mode predict --task pneumonia --image path/to/source-xray.jpeg
python main.py --mode dashboard
```

Existing run directories cannot silently be overwritten; use resume. A new experiment needs a new run/version identifier in the source/configuration. Keep test reports fixed while developing any further validation-only changes, and disclose repeated test inspection. The original broad requirements file is supplemented by exact installed dependency records in each run's environment JSON. CUDA/driver and numerical reproducibility across other hardware are not guaranteed.

Remaining limitations include small MRI participant counts, rare skin classes, unknown classifier patient linkage, unreviewed similarity candidates, pediatric-only chest data, acquisition/source confounding, unvalidated general OOD detection, and absence of external or clinical validation. Correct handling does not promise a target accuracy.
