# Master prompt for repairing retinal OCT classification and calibration

Work in the existing AI-Powered Medical Image Analysis project. Own the OCT investigation from baseline verification through a reproducible research decision. Determine why the current pipeline misses DRUSEN cases, test the smallest change supported by development evidence, and measure whether it improves class recall while producing reliable confidence scores. Keep the existing research publication gate active throughout. A documented negative result or a candidate awaiting fresh data is a valid outcome.

## Start from the verified failure

The provider-v3 EfficientNet-B0 run finished validation early stopping at epoch 15. Epoch 7 was selected under the configured minimum improvement of 0.002. The archived test has 975 images in 612 filename-patient or exact-image groups. Class order is CNV, DME, DRUSEN, NORMAL. Use the following figures as the first reproducibility check. [Release review](../outputs/research-v1/OCT_REVIEW.md) · [Frozen criteria](OPERATING_POINTS_V1.md)

| Measure | Archived result | Requirement |
| --- | --- | --- |
| DRUSEN recall | 125/231 = 54.11%. Of the 106 misses, 90 went to CNV, 15 to NORMAL and 1 to DME. | Recall ≥ 80% for every class with nonzero support in all four classes |
| Other recalls | CNV 246/247, DME 227/247, NORMAL 248/250 | Retain all four floors simultaneously |
| Ten-bin top-label expected calibration error (ECE) | 0.115271 raw, 0.072383 calibrated | Calibrated ECE ≤ 0.05 |
| Negative log likelihood (NLL) | 0.661463 raw, 0.417460 calibrated | Calibrated ≤ raw for the candidate |
| Multiclass Brier score, sum over classes | 0.245160 raw, 0.221334 calibrated | Calibrated ≤ raw for the candidate |

The positive scalar temperature of 1.86852 preserves the argmax. Fixing confidence alone therefore leaves all 106 DRUSEN misses in place. Conversely, directing more predictions to DRUSEN can reduce CNV recall. Track both directions of this confusion and the cases moving into or out of NORMAL.

## 1. Establish a reproducible starting point

1. From the project root, run the commands below. Compare the three hashes to the reviewed artifacts. Record the interpreter, PyTorch version, available device, free disk space and baseline test result before budgeting training time.

   ```powershell
   python -m unittest discover -s tests -v
   Get-FileHash models/runs/provider-v3/oct/evaluation.json
   Get-FileHash models/runs/provider-v3/oct/candidate.pt
   Get-FileHash data/processed/provider-v3/oct.jsonl
   ```

2. Expect the report hash `cc75124fa7e5b368f749dabbd9fcb27dc6fdc994cc9ec79ac6685a0022f99dc4`, candidate hash `cdd08aec01fd0da854e932b332088f5291ea31bdf0cc2f190821bb15c68266b3` and manifest hash `2b9caec2460b5ff889eec87a62221edb64ddb7b8e1a2669e3463fb32dc0f9448`. If they differ, identify the active version and reconcile its provenance before comparing metrics.
3. Read the run's status, history, policy, calibration and prediction archives. Independently reconstruct the four-by-four confusion matrix from labels and argmax predictions and recompute both sets of calibration metrics. Confirm that group IDs and row order agree with the manifest. Reproduce several archived probabilities through the actual decoder, transform and checkpoint loader with a documented numerical tolerance. Use the staged-model replay in [the existing integration check](../scripts/check_oct_release.py) as a reference.
4. Put new outputs in a separate versioned experiment directory. The trainer already accepts `output_dir`. The calibration and full-evaluation functions currently resolve `run_directory(task)` internally. Make the experimental path explicit through those steps before running them on a candidate. Preserve default paths for existing callers and test that an experiment cannot overwrite the reviewed run. Keep other tasks and saved-model directories outside the experiment.

## 2. Localize the failure before choosing an intervention

1. Build a split table with images, groups, images per group and class counts. Check the provider's grouping rules, conflicting-label exclusions and duplicate exclusions. The existing similarity screen lists 50 development/test pairs. Record each pair's evidence and disposition as confirmed duplicate, verified distinct or unresolved. Missing acquisition records justify an unresolved disposition. Preserve the original manifest and denominator. If an actual linkage error changes eligibility, version the corrected manifest and rerun affected stages with group-disjoint partitions.
2. Trace a small deterministic sample from every class through manifest label, image decoding, grayscale replication, aspect-preserving letterboxing, normalization, model output index and display string. Compare the dataset tensor to the inference tensor for the same image in evaluation mode. Check image dimensions, effective retinal image area after padding, aspect ratio, contrast, visible artifacts and how many B-scans each group contributes. Record unavailable device or acquisition metadata explicitly.
3. Use validation examples for error inspection. Produce confusion counts and row-normalized rates, class precision and recall, and the DRUSEN-minus-CNV logit margin. Compare correct and missed DRUSEN examples matched on available dimensions and group contribution. Inspect DRUSEN-to-NORMAL errors as well. The archived calibration logits give 719/916 DRUSEN correct, 94 called CNV, 100 called NORMAL and 3 called DME. The difference from provider-test errors warrants checking case mix and group concentration. It does not establish a labeling or acquisition cause.
4. For each suspected cause, record the observation, a test that could disprove it and the result. A verified class-map or preprocessing defect takes priority over retraining. Route ambiguous reference labels to a qualified data curator with the underlying evidence. Keep unknowns explicit and retain the original labels for historical replay.

## 3. Freeze and run a bounded development experiment

1. Before fitting candidates, save a dated protocol naming eligible groups, baseline, candidate arms, seed, training budget, checkpoint-selection rule, calibration procedure, tie-breaks and advancement criteria. Restrict training to training groups and model selection to validation groups. The provider test has already informed the repair question. Reserve it for a labeled historical comparison after the candidate is frozen.
2. Use the archived selected model as the reference. For a training change, reproduce the control under matched initialization, data order, optimizer, augmentation, scheduler and stopping rule. The current loss already uses normalized inverse-square-root class-frequency weights. Log the actual weights and the sampled class and patient-group frequencies before proposing a weighting change.
3. Start with one falsifiable intervention. For example, if training diagnostics show a few high-volume patients dominate DRUSEN or CNV, compare a group-balanced sampler within each class while holding expected class frequencies and loss weights fixed. Log realized frequencies. If the tensor audit exposes a defect, compare the corrected transform against the original on identical development rows and retrain where the input contract changed. Record the chosen hypothesis and the evidence for it. Avoid stacking sampling, loss and preprocessing changes in the first comparison.
4. Run a smoke pass in the experiment directory. Check finite loss, parameter updates, class coverage, checkpoint round-trip, output paths and resume equivalence. Then run the full matched comparison to validation early stopping. Persist the last complete epoch, best checkpoint and full training configuration. Resume an interrupted experiment only when the prior trainer has exited and the stored configuration matches.
5. Use validation macro F1 for checkpoint selection under the existing stopping rule. For advancing a selected model to calibration, require a development improvement in DRUSEN recall over the matched control and inspect all four class floors. Predeclare how ties and uncertainty will be handled. Publish paired counts of corrected and newly introduced errors, group-bootstrap intervals, and per-class precision alongside recall. If the sole intervention fails its validation criterion, record the result and stop that arm.

## 4. Calibrate the frozen classifier and evaluate once

1. For the selected candidate, fit one positive scalar temperature by NLL on the separate calibration groups. Keep identity temperature as the reference. Save raw logits, labels, group and image identifiers, fitted temperature, calibration partition hash and checkpoint hash. Verify finite probabilities, unit row sums and identical raw and calibrated argmax predictions. Calibration data previously inspected during v1 remain development evidence.
2. Generate raw and calibrated reliability bins with counts, average confidence and observed accuracy. Compute the existing ten equal-width top-label ECE, NLL and summed multiclass Brier score. Report the 0.90–1.00 bin and class-level diagnostics to show where residual error occurs. If calibration misses the development criterion, record the failure. Any additional calibrator or decision rule needs a separately specified development comparison before final evaluation.
3. Freeze the model, transform, class order, calibrator, eligibility rules, metric code and decision policy by hash. For a new confirmation study, use previously untouched, group-disjoint OCT data with all four reference classes. Record source, reference standard, participant/capture linkage, exclusions, class support and uncertainty plan before scoring. Document any unverifiable linkage. If such data are unavailable, finish the engineering checks and historical replay and mark fresh confirmation pending.
4. Score the baseline and candidate on identical eligible rows. For each cohort separately, save the raw and normalized confusion matrices, all per-class counts and metrics, grouped 95% intervals, paired changes and the full calibration table. For comparability, reproduce the v1 grouped bootstrap with 300 resamples and seed 2026. Report how sparse groups affect the intervals. Apply the frozen floors and ceilings to unrounded values. Treat any change after viewing the fresh cohort's outcomes as another development cycle requiring new confirmation.

## 5. Verify the application and deliver the decision

1. Exercise the CLI and Flask with the same eligible raster. In the withheld state, verify a nonzero CLI exit, HTTP 503 on prediction, HTTP 404 for the OCT evaluation route and `trained=false` for OCT model availability. Verify an offline candidate prediction against the archived probability vector for that case. Inspect [the release implementation](../src/evaluation/oct_release.py) and [the route tests](../tests/test_research_points.py) before adding coverage.
2. In an isolated fixture, exercise a valid approved report, a missing report, a modified report, a mismatched checkpoint and a failed metric gate. Check class agreement between CLI and Flask on the success path. Add focused regressions for any confirmed defect and experiment-directory isolation. Re-run the full suite and recheck the v1 hashes. For research publication, stage a new review that binds the exact checkpoint, manifest, decision policy and evaluation to the report digest. Leave publication to explicit review of that candidate.
3. Deliver a concise decision record with the verified cause or competing explanations, exact commands, code changes, run and artifact paths, split and group counts, before/after metrics, test outcomes and a pass/fail row for every frozen criterion. Give one disposition: reject the candidate, retain it pending fresh confirmation, or submit it for research release review. If blocked, name the missing evidence and the smallest action that would resolve it.

Start with the artifact and tensor checks. Spend the first full training run only after a development observation identifies what that run can distinguish.
