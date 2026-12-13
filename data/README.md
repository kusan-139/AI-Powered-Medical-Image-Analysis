# Datasets

## One-command restore on Windows

Run this command from the project root to download all 19 archives, verify their checksums and extract them into `data/`.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\Restore-Datasets.ps1
```

The script downloads and extracts one ZIP at a time. Add `-KeepArchives` to retain the ZIP files. [PowerShell script](../scripts/Restore-Datasets.ps1)

Download the [research dataset release](https://github.com/kusan-139/AI-Powered-Medical-Image-Analysis/releases/tag/datasets-20261213) for the original chest X-rays, retinal OCT, HAM10000, brain MRI and project split manifests.

The release provides independently extractable ZIP parts, SHA-256 checksums, source attribution, and dataset licenses. Download all parts for a dataset and extract them into the project root. The archives contain the original `data/` paths. Extract the split-manifest archive to reproduce the recorded train, validation, calibration and test assignments.

See the [dataset guide](../docs/DATASET_GUIDE.md) for the expected layout.
