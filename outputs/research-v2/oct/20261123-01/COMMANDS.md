# Run commands

Run from the project root. Shared inventory, linkage, application checks and final verification are in [the reproduction record](../../REPRODUCTION.md). The before and final test logs and exits are attached in this run directory.

```powershell
python -u scripts/study_v2/features.py oct val
python -u scripts/study_v2/classification.py oct-dev
python -u scripts/study_v2/features.py oct train calibration
python -u scripts/study_v2/features.py oct test
python -u scripts/study_v2/classification.py oct
python -u scripts/study_v2/heads.py oct
```

The frozen bundle and actual loaded-head receipts are in frozen.json and rehearsal/result.json.
Use a new output directory for each scoring invocation. The engineering rehearsal uses development cases.

```powershell
python -u scripts/study_v2/confirm.py oct --sha256 590dbe46bd4b5e8f032a432018d408b44f448b0d3a23e66358f979ac000af498 --rehearse --out outputs/research-v2/oct/20261123-01/repeat-rehearsal
```

The candidate-specific external path was exercised with an engineering-only four-class manifest. This version failed the historical gates. The invocation below identifies the frozen scorer for reproducibility; no independent run or publication is recommended for this candidate.

```powershell
python -u scripts/study_v2/confirm.py oct --sha256 590dbe46bd4b5e8f032a432018d408b44f448b0d3a23e66358f979ac000af498 --manifest cohort/oct.jsonl --out outputs/research-v2/oct/20261123-01/independent-01
```

Cohort eligibility, reference standards, linkage and sample-size rationale are in [the intake record](../../COHORT_INTAKE.md).
