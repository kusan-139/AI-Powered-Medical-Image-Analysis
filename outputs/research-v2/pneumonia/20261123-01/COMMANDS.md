# Run commands

Run from the project root. Shared inventory, linkage, application checks and final verification are in [the reproduction record](../../REPRODUCTION.md). The before and final test logs and exits are attached in this run directory.

```powershell
python -u scripts/study_v2/features.py pneumonia val
python -u scripts/study_v2/features.py pneumonia train calibration
python -u scripts/study_v2/features.py pneumonia test
python -u scripts/study_v2/classification.py pneumonia
python -u scripts/study_v2/heads.py pneumonia
```

The frozen bundle and actual loaded-head receipts are in frozen.json and rehearsal/result.json.
Use a new output directory for each scoring invocation. The engineering rehearsal uses development cases.

```powershell
python -u scripts/study_v2/confirm.py pneumonia --sha256 984dda3466fa667a999b44acf8e8a515cec134a9d79b10f537d5374a075076a4 --rehearse --out outputs/research-v2/pneumonia/20261123-01/repeat-rehearsal
```

This candidate failed development. The scorer rejects independent confirmation for this version. The intake invocation below identifies the version and its closed gate.

```powershell
python -u scripts/study_v2/confirm.py pneumonia --sha256 984dda3466fa667a999b44acf8e8a515cec134a9d79b10f537d5374a075076a4 --manifest cohort/pneumonia.jsonl --out outputs/research-v2/pneumonia/20261123-01/independent-01
```

Cohort eligibility, reference standards, linkage and sample-size rationale are in [the intake record](../../COHORT_INTAKE.md).
