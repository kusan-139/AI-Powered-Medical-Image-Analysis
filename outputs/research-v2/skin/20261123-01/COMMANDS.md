# Run commands

Run from the project root. Shared inventory, linkage, application checks and final verification are in [the reproduction record](../../REPRODUCTION.md). The before and final test logs and exits are attached in this run directory.

```powershell
python -u scripts/study_v2/features.py skin val
python -u scripts/study_v2/features.py skin calibration
python -u scripts/study_v2/features.py skin test
python -u scripts/study_v2/classification.py skin
python -u scripts/study_v2/classification.py latency
```

The frozen bundle and actual loaded-head receipts are in frozen.json and rehearsal/result.json.
Use a new output directory for each scoring invocation. The engineering rehearsal uses development cases.

```powershell
python -u scripts/study_v2/confirm.py skin --sha256 370e7439d52dde9e84e8054eea67d3c15cd3ae4c25045570eb1f7e79c993b68d --rehearse --out outputs/research-v2/skin/20261123-01/repeat-rehearsal
```

After independent curator adjudication, score the pseudonymized consecutive clinic cohort with this exact frozen rule.

```powershell
python -u scripts/study_v2/confirm.py skin --sha256 370e7439d52dde9e84e8054eea67d3c15cd3ae4c25045570eb1f7e79c993b68d --manifest cohort/skin.jsonl --out outputs/research-v2/skin/20261123-01/independent-01
```

Cohort eligibility, reference standards, linkage and sample-size rationale are in [the intake record](../../COHORT_INTAKE.md).
