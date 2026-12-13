# Research evaluation v1

The operating points are in [the frozen protocol](OPERATING_POINTS_V1.md). Machine-readable results, checkpoint hashes, manifest hashes, preprocessing contracts, threshold policies, grouped intervals and linkage audits are under [outputs/research-v1](../outputs/research-v1/). Confidence intervals are 95% percentile intervals with 300 cluster resamples, seed 2026. Paired differences reuse identical cases in each resample. They describe sampling uncertainty conditional on these cohorts and decisions. They omit training variability, linkage errors and site shift.

## Chest X-ray

The 604-image development calibration partition gave thresholds of 0.785403 for the served baseline and 0.087592 for edge padding with its own fitted temperature. Both targeted 98% sensitivity. In 621 provider test images (387 pneumonia, 234 normal), the baseline detected 383 positives and cleared 174 normals. Sensitivity was 98.97% (97.63–99.75%) and specificity was 74.36% (68.59–80.26%). The original 0.50 reference detected 386 and cleared 169.

The edge-padding experiment preserved every interior letterbox pixel. At the same temperature and threshold of 0.50 it flipped 117/621 decisions, decreased the mean pneumonia score by 0.166 and changed FP/FN counts from 65/1 to 18/59. On 623 validation images there were 86 flips, with mean absolute score change 0.147. This measures sensitivity to artificial padding. The dimensions-only probe addresses a separate question about the predictiveness of metadata.

At matched calibration sensitivity the stress-test arm on internal replay detected 384/387 and cleared 133/234. Its specificity difference was −17.52 percentage points (−24.26 to −9.81). It failed the validation criterion for advancement. All 621 lack case-level site and protocol fields. Provider provenance defines the pediatric research population. Individual age and projection are unavailable for eligibility verification in these manifests. The archive excluded 29 redundant copies and 554 decoded test-image hashes overlap the earlier test images.

## Dermoscopy

The historical 1,492-image replay used archived ordinary probabilities and the original image-calibrated thresholds. Of 53 missed melanomas, 35 were called nevus and 12 benign keratosis-like. Orientation scoring recovered 8 from each of those two categories with 25 and 14 additional non-melanoma images flagged respectively. Across all classes it recovered 19 and added 45 non-melanoma images to review. Fresh batched inference disagreed with the archived ordinary argmax on three images. The historical comparison uses the archived calls. The lesion experiment uses fresh inference in both arms.

For the lesion study, the first image ID per verified lesion/duplicate group produced 669 calibration units from 890 images and 1,117 test lesions from 1,492 images. Three pairs of nominal calibration lesion IDs refer to verified linked groups. Collapsing them changed neither threshold. The [linkage amendment](LESION_LINKAGE_AMENDMENT_V1_1.md) records this correction after replay. The 375 secondary test views were excluded identically across arms. Temperature was 4.11216 from the checkpoint's development calibration. The score rule used threshold 0.121973 and the orientation rule 0.139967, each fitted to the lesion budget. A single review queue counts all ordinary melanoma calls.

| Rule | Melanomas detected / 92 | Still missed | Total reviews / 1,117 | Reviews per 100 lesions | False flags / 1,025 non-melanomas |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 60 | 32 | 95 | 8.50 | 35 (3.41%) |
| Calibrated score | 67 | 25 | 138 | 12.35 | 71 (6.93%) |
| Eight orientations | 73 | 19 | 159 | 14.23 | 86 (8.39%) |

Of the 32 misses, 19 were called nevus and 10 benign keratosis-like. The score rule recovered 3 in each category while adding 21 and 8 non-melanoma lesions. The orientation rule recovered 6 and 7 while adding 25 and 14 respectively. Its paired sensitivity gain was 14.13 points (6.52–21.74). All 1,117 lack patient, device, clinic and documented skin-tone metadata. Intervals cluster on the available lesion/verified duplicate groups. Additional single-image eight-view latency was 132 ms median and 155 ms p95 over 30 warmed RTX 5060 repetitions during concurrent OCT training. Ordinary inference took 15 ms median. The offline classifier and thresholds are in the linked reports.

## Brain MRI

Each fold started with its archived center-slice model, originally trained on 50 patients and selected on 12. The intervention fits only the final segmentation head for one pass over those training patients, doubling the positive-slice Dice term below 100 target pixels. The first and every third sorted patient in the original 31-patient outer set supplied 11 calibration patients. The other 20 supplied paired outcomes. These folds had been inspected in the earlier context study. Thresholds were selected on the distinct calibration subset within a 5% FP cap. Fold 1 was the fixed candidate for comparison to the served checkpoint. The two checkpoints have different training histories.

All three targeted heads selected 0.90. On the 60 paired development patients, 4 of 67 reference components were completely missed by all three arms (center 0.50, threshold-only and targeted head). Both small components were missed. Empty positive slices increased from 50 to 64 with threshold-only and to 66 with the head, out of 747. Mean FP pixels/scan fell from 3,416 to 2,324 and 2,059. The head increased empty positive slices by 0.27 per scan (0.12–0.50). Raster overlap requires one overlapping reference pixel, with adjacent slices joined only across consecutive indices.

| Served vs fold-1 head | Served at 0.50 | Head at 0.90 |
| --- | ---: | ---: |
| Complete misses among 19 components (one small) | 0 | 0 |
| Complete misses among 17 positive scans | 0 | 0 |
| Empty / nonempty with zero overlap on 192 positive slices | 8 / 0 | 8 / 1 |
| Foreground on 406 negative slices | 50 | 27 |
| Mean FP pixels per scan | 2,760 | 2,120 |
| Mean / 10th percentile patient Dice | 76.75% / 47.60% | 71.74% / 45.19% |

The 17-patient internal replay had no baseline whole-lesion misses to recover. The paired difference was −640 FP pixels/scan (−1,318 to −101). Zero event differences in every resample give a degenerate interval for complete misses. This cohort contains no tumor-negative scans. Filenames establish slice order. The TIFFs lack verified physical geometry and independent lesion instance annotations. Results describe raster components. The older disagreement rule caught 3/13 poor scans on previously inspected folds. No review flag was added.

## Independent cohort delivery

Recruit consecutive eligible cases at a documented independent source. Provide source identity, enrollment window, inclusion/exclusion adjudication, diagnosis reference and patient linkage to prior sources. Preserve excluded rows with a reason. Submit UTF-8 JSON Lines, one image or slice per line, with relative paths resolved against the manifest directory. All eligible rows require stable image_id, participant_id, image_path, source, reference and linkage_review set to verified_disjoint after linkage review. Patient and lesion identifiers must be consistently pseudonymized across sources using a documented crosswalk.

- Chest requires a numeric age_years under 18, frontal set to true, class equal to Normal or Pneumonia, site and acquisition protocol. Collect both outcomes per site.
- Skin requires lesion_id and one of the seven exact checkpoint class strings. Supply clinic, device and skin_tone with its measurement method. Recruit representative workloads, including melanoma and nevus/benign keratosis-like alternatives. Use the fixed first-image-ID rule. Capture all views before selection.
- MRI requires scan_id, integer slice_index, mask_path and geometry_verified set to true after checking orientation, sequence order, grid alignment, spacing and slice completeness against source data. Supply matched grayscale binary expert masks named like the image with suffix _mask.tif, and the source three-channel sequence convention. Submit complete volumes including tumor-negative scans. Record geometry and mask-review evidence in the cohort provenance. Report physical volume only with verified spacing.
- Example eligible chest row (illustrative values): `{"image_id":"C001","participant_id":"clinicA-P01","image_path":"images/C001.png","age_years":5,"frontal":true,"class":"Normal","site":"clinicA","protocol":"AP","source":"cohort-v1","reference":"adjudicated radiology read","linkage_review":"verified_disjoint"}`.
- Example exclusion row: `{"image_id":"C002","exclusion_reason":"lateral projection"}`.

The external runner recomputes file, pixel and 64-bit dHash fingerprints and checks available earlier manifests. Adjudicate similarity candidates against the actual source images. Record reviewed distinct matches as an array of prior paths or earlier external image IDs in adjudicated_distinct_from. Exclude confirmed duplicates. Similarity alone cannot establish identity. The within-repository audits link to source-level exclusion counts. Prior skin and brain datasets reuse the same source images. Chest includes a separate historical manifest. OCT has no separate historical OCT source in this workspace. Missing patient linkage in HAM10000 and older chest data limits cross-source independence even after negative image checks.

## Reproduction

Run from the repository root in PowerShell using the locked PyTorch environment. Preserve the prepared versioned manifests, archived fold checkpoints, served models and image-score archives. Model training can take hours. Each script prints or writes its versioned results under outputs/research-v1.

```powershell
foreach ($taskName in 'pneumonia','skin','brain','oct') { python scripts/research_manifest.py $taskName }
python scripts/operating_points.py pneumonia
python scripts/operating_points.py skin
python scripts/operating_points.py skin --nominal-ids
python scripts/skin_image_replay.py
python scripts/mri_misses.py
python -m unittest discover -s tests -v
node --check src/dashboard/static/dashboard.js
```

For a new cohort, supply its actual manifest path. These commands use the frozen policies and heads from the preceding study. Results remain subject to source and reference-standard adjudication.

```powershell
python scripts/operating_points.py pneumonia --external cohort/chest.jsonl
python scripts/operating_points.py skin --external cohort/skin.jsonl
python scripts/mri_misses.py --external cohort/brain.jsonl
```

### OCT training, staging and publication

The completed [OCT release review](../outputs/research-v1/OCT_REVIEW.md) records validation early stopping at epoch 15, the epoch-7 selection, class results, calibration and the decision to withhold publication. The reviewed report and its checkpoint remain in the run directory. The eligible-image check reproduced the staged prediction offline, the CLI exited with code 1, and Flask returned 503. Run `python scripts/check_oct_release.py` to reproduce this check. On a fresh prepared workspace, the original full training invocation was `python -u main.py --mode train --task oct`.

Inspect the live trainer and its latest complete epoch before resuming. The original executable was Python 3.14 with CUDA and no epoch or wall-time cap. For an interrupted original run, the CLI command below restores its optimizer, scheduler, stopping and RNG state. Run it only after confirming that the original trainer has exited.

```powershell
Get-CimInstance Win32_Process -Filter "Name LIKE 'python%'" | Select-Object ProcessId,CommandLine
Get-Content outputs/provider-v3-verification/oct_training.log -Tail 4
python main.py --mode train --task oct --resume models/runs/provider-v3/oct/latest.pt
```

After full validation early stopping, calibrate the selected checkpoint and stage its evaluation under models/runs/provider-v3/oct. Staging writes per-class results, grouped recall intervals, raw and row-normalized confusion matrices, calibration metrics, test predictions and reliability.png. Review evaluation.json, its reliability plot, class support and the identified source artifacts against the frozen protocol. The approved digest argument is the SHA-256 of the exact staged report examined. The same bytes are required by the prediction loader and the dashboard evaluation endpoint.

```powershell
python main.py --mode calibrate --task oct
python main.py --mode evaluate --task oct
Get-FileHash models/runs/provider-v3/oct/evaluation.json
$env:PYTHONPATH = 'src'
python -m evaluation.oct_release --approve-report-sha256 <reviewed-lowercase-sha256>
python main.py --mode predict --task oct --image <eligible-research-image>
```
