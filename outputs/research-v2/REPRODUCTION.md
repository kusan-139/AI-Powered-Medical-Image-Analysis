# Reproducing the offline studies

Run PowerShell commands from the project root with the interpreter and dependencies in environment.json. The host supplied a Windows project snapshot without a .git directory. File SHA-256 digests identify the code and data. The initial suite was `python -m unittest discover -s tests -v` with exit 0 and 31 passing tests. The final command and result are in suite-final.log and suite-final.exit. The JavaScript parse check was `node --check src/dashboard/static/dashboard.js`. The head comparisons used one RTX 5060 for deterministic feature extraction and CPU for the final linear layer. Timing and GPU load are recorded separately for the skin latency experiment. The dependencies and free disk space are measured at baseline.

## Write destinations

| Entry point | Writes and isolation |
|---|---|
| baseline.py | Study environment, protected-file digests, per-task split membership, integrity and parity. The verification mode compares to the pre-run inventory. |
| features.py, heads.py | Versioned feature archives and per-arm smoke, latest, best and optimizer state under the task run. Deterministic eval transformations in both matched arms. Repeat feature extraction checks the recorded digests. Resume verifies data, protocol, code and initialization. |
| classification.py, mri.py, supplement.py, linkage.py, source_audit.py | Task-specific scores, queues, ordered per-slice/component/scan outcomes, fingerprint ledgers, visual inspection and grouped uncertainty. The MRI script directly reloads the archived head; it never invokes the v1 refitter. |
| evaluator.calibrate_task and run_full_evaluation | Accept explicit output_dir. An explicit directory stages evaluation locally. Production defaults retain existing behavior. Experiments here use their separately initialized final layers and offline scorer. |
| check_oct_release.py | The new --output switch directs the withholding check to research-v2. The default remains the v1 location. |
| integration.py | Isolated working directory for default CLI Grad-CAM, mask, model copies and temporary publication fixtures. Real Flask endpoints use the mounted artifacts; study reports go to the per-task run. The repository logger can append to the dated application log. |
| confirm.py | Freezes a policy and verifies all recorded dependency hashes before and after a rehearsal or cohort score. Loads head tensors from the task's frozen run. Refuses to reuse an existing evaluation output directory. No path publishes a candidate. |

Protected files include every file under research-v1, served weights and metadata, reports, active manifests and audits, the original run-level prediction archives, checkpoints, history and policies, and the center-fold checkpoints used here. The historical skin and MRI model metadata contain report locations from a previous absolute project path. The default dashboard found their reports by local filename and verified digests. The source-byte audit verified every current manifest row including exclusions, and paired MRI masks. Historical masks were recomputed from image pixels. Normalized image hashes use decoded RGB and include array shape. Similarity ledgers retain candidates with their split relationship; an unresolved dHash hit was never automatically merged. The study stores pseudonymous path/group hashes and uses the original manifest order and grouping keys for v1 interval reproduction.

## Execution order

The following commands show the computations with logging redirection omitted. Feature caches and head resumes verify provenance on rerun. Use a separate workspace copy for a clean reproduction, with the v1 input tree retained. The final confirmation scorer requires a new, previously nonexistent output directory.

```powershell
python -m unittest discover -s tests -v
python -u scripts/study_v2/baseline.py
foreach ($studyTask in 'skin','pneumonia','oct') { python -u scripts/study_v2/features.py $studyTask val }
python -u scripts/study_v2/mri.py audit
python -u scripts/study_v2/classification.py oct-dev
python -u scripts/study_v2/linkage.py
python -u scripts/study_v2/source_audit.py
foreach ($studyTask in 'oct','pneumonia') { python -u scripts/study_v2/features.py $studyTask train calibration }
python -u scripts/study_v2/features.py skin calibration
python -u scripts/study_v2/mri.py historical
python -u scripts/study_v2/mri.py fit
foreach ($studyTask in 'skin','pneumonia','oct') { python -u scripts/study_v2/features.py $studyTask test }
python -u scripts/study_v2/classification.py oct
python -u scripts/study_v2/classification.py pneumonia
python -u scripts/study_v2/classification.py skin
python -u scripts/study_v2/classification.py latency
python -u scripts/study_v2/heads.py oct
python -u scripts/study_v2/heads.py pneumonia
python -u -c "import sys; from pathlib import Path; sys.path.insert(0,'scripts'); import skin_image_replay as s; s.OUT=Path('outputs/research-v2/skin/20261123-01'); s.main()"
python -u scripts/check_oct_release.py --output outputs/research-v2/oct/20261123-01/withheld.json
python -u scripts/study_v2/integration.py
foreach ($studyTask in 'oct','skin','pneumonia','brain') {
  $runDir="outputs/research-v2/$studyTask/20261123-01"
  python -u scripts/study_v2/confirm.py $studyTask --freeze
  $bundleDigest=(Get-FileHash "$runDir/frozen.json").Hash.ToLowerInvariant()
  python -u scripts/study_v2/confirm.py $studyTask --sha256 $bundleDigest --rehearse --out "$runDir/rehearsal"
  if ($studyTask -eq 'oct') {
    python -u scripts/study_v2/confirm.py oct --sha256 $bundleDigest --historical --out "$runDir/historical-candidate"
  }
}
python -u scripts/study_v2/supplement.py
python -u scripts/study_v2/decision.py
python -m unittest discover -s tests -v
node --check src/dashboard/static/dashboard.js
python -u scripts/study_v2/baseline.py --verify
python -u scripts/study_v2/finalize.py
```

## Confirmed implementation findings

- The former equal-width bin calculation used successive floating-point additions and omitted an exact 0.60 confidence. The focused regression uses [0.60, 0.40] and [0.30, 0.70], with both observations now counted exactly once. The archived OCT ECE reproduced under corrected binning.
- The OCT metric gate previously accepted a fixture with all four observations in a single unspecified reliability bin. A complete ten-bin table with consistent boundaries and recomputed ECE is now required. The regression covers the failing one-bin report, a complete passing fixture, revoked or altered reports, and mismatched model bytes. The actual staged report fails DRUSEN and ECE with either implementation.
- The evaluator formerly resolved the default run even when a separate checkpoint path was given. Explicit output_dir is now supported through calibration and evaluation. The regression makes default-directory resolution raise, successfully evaluates an isolated fixture, and checks the missing isolated status file on calibration. No experimental non-OCT report or checkpoint is promoted by explicit-directory evaluation.
- The MRI gap regression gives map values [0, 1, 0] at slice indices [1, 2, 4] and expects [0.25, 0.75, 0]. Existing tests also check component separation at gaps and distinguish misplaced foreground from empty predictions.
- The same source bytes produced exactly equal dataset and inference tensors. Single-item and archived probabilities sometimes exceeded the declared tolerance (absolute 1e-5, relative 1e-4). Holding the tensor and checkpoint fixed localized the first differing output to model forward batch shape. Replaying the original batch of 16 exactly matched the archived probability vectors on each traced classifier case. Probability and decision handling matched within the same execution shape. This is numerical batch sensitivity, with no evidence of a decoder, channel mapping or class display defect on those examples.

The per-task RUN records document data limitations, histories and dispositions. The independent cohort schema and sample-size rationale are in [cohort intake](COHORT_INTAKE.md). The shared [decision table](DECISIONS.md) distinguishes replay, development and independent endpoints.
