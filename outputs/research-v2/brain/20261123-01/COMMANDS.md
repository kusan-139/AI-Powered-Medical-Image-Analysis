# Run commands

Run from the project root. Shared inventory, linkage, application checks and final verification are in [the reproduction record](../../REPRODUCTION.md). The before and final test logs and exits are attached in this run directory.

```powershell
python -u scripts/study_v2/mri.py audit
python -u scripts/study_v2/mri.py fit
python -u scripts/study_v2/mri.py historical
```

The frozen bundle and actual loaded-head receipts are in frozen.json and rehearsal/result.json.
Use a new output directory for each scoring invocation. The engineering rehearsal uses development cases.

```powershell
python -u scripts/study_v2/confirm.py brain --sha256 e40794566f209dcaaf8e21337ff558344b5fccdfe9d29628ea2b2e476ebf2d9e --rehearse --out outputs/research-v2/brain/20261123-01/repeat-rehearsal
```

This candidate failed development. The scorer rejects independent confirmation for this version. The intake invocation below identifies the version and its closed gate.

```powershell
python -u scripts/study_v2/confirm.py brain --sha256 e40794566f209dcaaf8e21337ff558344b5fccdfe9d29628ea2b2e476ebf2d9e --manifest cohort/brain.jsonl --out outputs/research-v2/brain/20261123-01/independent-01
```

Cohort eligibility, reference standards, linkage and sample-size rationale are in [the intake record](../../COHORT_INTAKE.md).
