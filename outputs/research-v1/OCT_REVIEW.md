# Retinal OCT release review v1

**Decision: withhold publication.** Training and provider-test evaluation are complete. The calibrated checkpoint failed the prespecified DRUSEN recall floor and top-label ECE ceiling. The tested decision policy is four-class argmax. CLI and Flask prediction remain disabled.

The original trainer stopped after completing epoch 11 without writing a terminal status. The checkpoint and history agreed on epoch 11, selected epoch 7 and four patience epochs. A process check confirmed the trainer had exited. The existing CLI resumed the original run, retaining the manifest, optimizer, scheduler and saved RNG state. Validation early stopping ended the completed run at epoch 15 after eight patience epochs. The selected epoch 7 macro F1 was 0.93543 with a required improvement of 0.002. Epoch 10's slightly larger raw F1 did not clear that margin. The checkpoint contains 72,435 cumulative training steps at the last epoch.

The training, validation and calibration sets contained 77,259, 11,119 and 11,796 images. Temperature scaling fitted T = 1.86852 on the 574 calibration groups. Evaluation included all 975 reserved provider-test images in 612 filename-patient/exact-image groups. The data audit excluded 7,607 redundant images and 553 images with conflicting labels on identical decoded pixels across the source collection. The splits have disjoint active file hashes, decoded-pixel hashes and documented patient identifiers. The similarity screen found 50 test/development pairs within four grayscale dHash bits. The largest 128×128 thumbnail correlation among these was 0.902. These pairs have unresolved capture-level linkage. The report describes this provider population. External validation is pending.

| Class | Support | Precision | Recall (95% grouped interval) | F1 |
| --- | ---: | ---: | ---: | ---: |
| CNV | 247 | 69.69% | 99.60% (98.66–100%) | 82.00% |
| DME | 247 | 99.13% | 91.90% (88.81–95.06%) | 95.38% |
| DRUSEN | 231 | 100% | 54.11% (47.45–61.10%) | 70.22% |
| NORMAL | 250 | 92.54% | 99.20% (97.95–100%) | 95.75% |

Accuracy was 86.77% (84.11–89.25%) and macro F1 was 85.84% (83.36–88.22%). Recall intervals resample groups represented in the reference class. Each cell below gives the raw count followed by the percentage of its reference row.

| Reference / predicted | CNV | DME | DRUSEN | NORMAL |
| --- | ---: | ---: | ---: | ---: |
| CNV | 246 (99.60%) | 1 (0.40%) | 0 | 0 |
| DME | 15 (6.07%) | 227 (91.90%) | 0 | 5 (2.02%) |
| DRUSEN | 90 (38.96%) | 1 (0.43%) | 125 (54.11%) | 15 (6.49%) |
| NORMAL | 2 (0.80%) | 0 | 0 | 248 (99.20%) |

Of 106 missed DRUSEN images, 90 were called CNV. This accounts for 90 of the 107 false CNV calls and explains the low CNV precision despite high CNV recall. The next largest off-diagonal entries each contain 15 images. Temperature scaling preserves the class ordering, so it cannot recover these argmax errors. The confusion matrix does not identify a morphological or acquisition cause.

| Metric | Raw | Calibrated | Prespecified criterion |
| --- | ---: | ---: | --- |
| NLL | 0.66146 | 0.41746 | No increase, passed |
| Multiclass Brier sum | 0.24516 | 0.22133 | No increase, passed |
| Ten-bin top-label ECE | 0.11527 | 0.07238 | At most 0.05, failed |
| Lowest class recall | 0.54113 | 0.54113 | Each class at least 0.80, failed |

The calibrated 0.90–1.00 confidence bin included 784 images. Its mean probability was 97.28% and observed accuracy was 91.96%. The staged evaluation records every bin. [Reliability plots](../../models/runs/provider-v3/oct/reliability.png) · [Complete report](../../models/runs/provider-v3/oct/evaluation.json) · [Similarity screen](oct_test_similarity.json)

| Reviewed artifact | SHA-256 |
| --- | --- |
| Staged report | cc75124fa7e5b368f749dabbd9fcb27dc6fdc994cc9ec79ac6685a0022f99dc4 |
| Calibrated checkpoint | cdd08aec01fd0da854e932b332088f5291ea31bdf0cc2f190821bb15c68266b3 |
| Selected source checkpoint | 8cff0d5a0c8cca5d56c69de1bbf71fb18a7857710393d9c0976553a9e7fd98ca |
| Provider manifest | 2b9caec2460b5ff889eec87a62221edb64ddb7b8e1a2669e3463fb32dc0f9448 |
| Calibration record | 7219b9e4f71be0de093817c2d3a48b9eb0c186f29a4b6ce378bd49dd675b2bd7 |
| Frozen test policy | d1c0433c6b14a5af06e94a677570c398931052f36b8a19343e0d97a78487a3a9 |

Preprocessing was medical-raster-v3 with a 224×224 zero letterbox, replicated grayscale and ImageNet normalization. The [inference check](oct_inference_check.json) exercises an eligible provider image through the staged model offline and records the production CLI and Flask responses. Reproduce it with `python scripts/check_oct_release.py`. The regression suite separately exercises successful publication on fixtures, missing reports, modified reports and mismatched weights.
