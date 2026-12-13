# Melanoma review flag experiment

The published Dermoscopy checkpoint has **83.38% seven-class accuracy** and **68.45% melanoma sensitivity** on the previously inspected internal test. Its argmax detected 115 of 168 melanoma images. Thirty-five of the 53 misses were predicted as melanocytic nevi and 12 as benign keratosis-like lesions.

A separate review flag preserves every existing melanoma call and adds samples whose calibrated melanoma score reaches the chosen threshold. This leaves the seven-class output intact. The experiment counts images and their reviews. The existing dataset can contain several views of a lesion. The workload measured here cannot be converted directly to the number of patients or lesions a clinic would review.

## Calibration and internal replay

The calibration set has 90 melanoma and 800 non-melanoma images. The seven-class melanoma calls already flag 51 melanomas and 48 non-melanomas. Each option below maximizes sensitivity within its total false-flag cap, then prefers the lower workload when sensitivity ties. All workload values are relative to the existing melanoma calls.

| Cap per 100 non-melanomas | Melanomas flagged of 90 | False flags | Added reviews |
|---:|---:|---:|---:|
| 6 | 51 | 48 | 0 |
| 8 | 54 | 58 | 13 |
| 10 | 61 | 80 | 42 |
| 15 | 66 | 114 | 81 |
| 20 | 69 | 155 | 125 |

With no clinic capacity supplied, the experiment froze the **illustrative cap of 10 per 100**. The calibrated melanoma threshold was **0.14980769119111947**. The policy file records the checkpoint, calibration predictions, and manifest hashes. Its internal replay used the same threshold and untouched seven-class predictions.

| Internal test measure | Seven-class call | Call plus review flag |
|---|---:|---:|
| Melanomas flagged | 115/168 | 127/168 |
| Melanomas missed | 53 | 41 |
| Melanoma sensitivity | 68.45% | 75.60% |
| False flags per 100 non-melanomas | 5.06 | 8.84 |
| Total image reviews | 182 | 244 |

The added 62 reviews included 12 melanomas and 50 non-melanomas. The flag recovered seven melanomas called nevi and three called keratosis-like lesions, plus one each called basal cell carcinoma and dermatofibroma. That is 4.16 additional reviews per 100 images in this cohort. Conditional on the frozen threshold, the descriptive 95% lesion-group bootstrap intervals were 66.03%–83.63% for sensitivity and 7.30–10.65 false flags per 100 non-melanoma images. These estimates use lesion groups because patient linkage is unavailable. The internal test was previously inspected. External performance remains unmeasured.

Run `python scripts/audit_melanoma_review.py` from the repository root to reproduce the illustrative experiment. Set `--capacity` and `--output` to freeze a different calibration operating point in a separate directory. The dashboard shows the seven-class accuracy and sensitivity side by side. The review flag is an offline experiment.

## Follow-up at the same review budget

The orientation score averages the melanoma score from four rotations and their horizontal reflections. The ordinary seven-class result still comes from the original image and every ordinary melanoma call still triggers review. The calibration threshold of **0.211515994050603** flagged 65 of 90 melanomas and 78 of 800 non-melanomas. The original review flag, using the same cap of 10 false flags per 100 non-melanoma images, flagged 61 and 80 respectively.

| Rule | Internal melanoma sensitivity | Missed melanomas | False flags | Total reviews |
|---|---:|---:|---:|---:|
| Seven-class melanoma call | 115/168 (68.45%) | 53 | 67 | 182 |
| Original score plus melanoma call | 127/168 (75.60%) | 41 | 117 | 244 |
| Orientation score plus melanoma call | 134/168 (79.76%) | 34 | 112 | 246 |
| Exploratory higher-sensitivity threshold | 157/168 (93.45%) | 11 | 449 | 606 |

The higher-sensitivity threshold uses the original melanoma score and was chosen to reach 90% sensitivity on calibration. It required 424 extra image reviews against the seven-class baseline in the internal replay, including 382 non-melanoma images. The logit margin and validation-fitted reranker did not recover more cases under the original calibration budget. The validation split also selected the original classifier checkpoint, so the fitted reranker remains exploratory. All results are from the previously inspected internal cohort. Independent testing is pending.

Run `python scripts/audit_melanoma_orientation.py` to reproduce the orientation audit or `python scripts/audit_melanoma_orientation.py --image path/to/image.jpg` to apply the frozen policy in an opt-in research session. The command checks the checkpoint and calibration configuration before applying the flag. Eight orientation scores increase inference cost. The experimental flag is separate from the dashboard's standard prediction.

## Development errors and retraining comparison

The calibration confusion review contains 76 images. The 36 melanoma misses in the two target confusions were all marked histopathology in HAM10000. Of the 40 reverse confusions, 33 were marked histopathology, six consensus and one confocal. All 76 images were 600 × 450. The contact sheets show visible variation in hair, magnification, framing, lens borders and markings. This review did not establish an acquisition cause or independently verify the reference diagnoses. Retain the histopathology records and prioritize adjudication of the seven benign references supported by other methods.

For a retraining comparison, add independently sourced, well-labeled melanomas, nevi and keratosis-like lesions to the development pool, with extra dermatofibroma and vascular-lesion support. Keep each patient and confirmed duplicate group together when IDs are available. Use the identical grouped validation folds for both recipes. Estimate each recipe's threshold on a development calibration partition inside the training portion of each fold, at the same prespecified false-flag target. Compare achieved false-flag rates and melanoma sensitivity on the shared validation portions, with paired group bootstrap intervals. Also report macro F1 and per-class recall with uncertainty. Keep final external images separate from adjudication, training and threshold selection.

## External cohort collection and analysis

Collect consecutive eligible dermoscopic lesions from independent clinics and record the recruitment window and device coverage. Ask for pseudonymous patient and lesion IDs, a stable image ID, clinic and device, acquisition date, body site, skin-tone measurement and method, reference diagnosis, and evidence supporting that diagnosis. Record missing fields explicitly. Use a standard skin-tone measurement on nearby non-lesional skin and document the protocol across sites. Audit duplicates and provenance against HAM10000 before scoring. Prespecify one index image per lesion or a fixed rule for combining views. Measure workload on representative clinic recruitment even if a separate rare-class enrichment cohort is needed for precision.

For initial planning, a Wilson 95% interval with at most about ±10 percentage points needs **70 independent melanoma observations per reported subgroup** if sensitivity is around 75%. A false-flag rate around 10% needs **141 independent non-melanoma observations per subgroup** for about ±5 points. With unknown recall, use **93 independent cases per rare class per subgroup** for about ±10 points at the conservative 50% assumption. These are precision planning examples, with no adjustment for site or patient clustering, missing labels, or multiple subgroup comparisons. Increase the recruitment targets for those factors. The current test has 22 images each for dermatofibroma and vascular lesions before any subgroup breakdown.

Apply the locked checkpoint, preprocessing, temperature, and score threshold to the external cohort. Report patient-clustered intervals by skin tone, device and clinic, with positive and negative support and missingness. The MSKCC skin-tone collection documents prospective acquisition and several skin-tone measurement methods. Its lesions were assumed benign, which limits its use for melanoma sensitivity. A full test still requires a suitable independently sourced cohort with melanoma and the target lookalikes. [ISIC MSKCC skin-tone collection](https://api.isic-archive.com/doi/mskcc-skin-tone-labeling-dataset/) · [External validation guidance](https://www.bmj.com/content/384/bmj-2023-074820)
