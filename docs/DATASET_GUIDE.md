# Dataset layout

## Restore the project data on Windows

From the project root, run this one command to download and extract all 19 ZIP archives, including the split manifests.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\Restore-Datasets.ps1
```

The script checks SHA-256 before extraction and restores each archive under the checkout's `data/` directory. It checks existing files against the archive and stops if it finds a conflicting file. By default, it removes each temporary ZIP after extracting it. Allow about 14 GiB of free disk space. Add `-KeepArchives` to retain the ZIP files under `.dataset-downloads/` and allow about 25 GiB. The public release includes source credits and dataset licenses. [GitHub dataset release](https://github.com/kusan-139/AI-Powered-Medical-Image-Analysis/releases/tag/datasets-20261213)

Run from the project root. Keep extracted files under the paths below. Repair-v3 manifests use repository-relative paths; changing a YAML data_path alone does not rewrite a manifest. A relocation or split change requires explicit re-preparation and a new version if content changes.

| Task | Dataset | Expected contents |
| --- | --- | --- |
| Pneumonia | [Kermany Chest X-Ray](https://data.mendeley.com/datasets/rscbjbr9sj/3) | `data/raw/chest_xray_v2/{train,test}/{NORMAL,PNEUMONIA}/*` |
| Retinal OCT | [Kermany retinal OCT](https://data.mendeley.com/datasets/rscbjbr9sj/3) | `data/raw/OCT/{train,test}/{CNV,DME,DRUSEN,NORMAL}/*` |
| Skin | [HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) | `data/raw/skin_lesion/HAM10000_metadata.csv` and the `HAM10000_images_part_1` and `HAM10000_images_part_2` directories |
| Brain | [LGG MRI Segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) | `data/raw/brain_mri/TCGA_*/`, with each slice named `*.tif` and paired with a matching `*_mask.tif` |

Chest X-ray v2 and OCT reserve the supplied test partition. The manifest builder groups by the numeric source patient identifier across labels and also links exact image matches. Training groups touching the test partition are excluded. Validation and calibration are drawn from the remaining training groups. The original chest dataset is retired to `data/legacy/chest_xray` once its replacement passes preparation. The supplied `data/raw/code` directory is reference code for the original TensorFlow workflow. This project uses its PyTorch pipeline. Repair-v3 additionally merges verified published duplicate groups for HAM10000, removes redundant exact classifier copies, and reserves separate calibration groups. LGG MRI preserves verified participant separation. See [the repair protocol](REPAIR_PROTOCOL.md) for exact counts and limitations.

Run `python main.py --mode prepare --task pneumonia` and `python main.py --mode prepare --task oct` for the new data. Run `python scripts/verify_data.py` to reproduce and verify the manifests before training. See the original dataset pages for citation and usage terms.

## Provider-v3 audit

| Dataset | Train | Validation | Calibration | Test | Excluded |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chest X-ray v2 | 3,979 | 623 | 604 | 621 | 29 |
| Retinal OCT | 77,259 | 11,119 | 11,796 | 975 | 8,160 |

The active splits passed source patient-ID, file-hash, and decoded-pixel-hash separation checks. Chest X-ray excluded 29 redundant copies. OCT excluded 7,607 redundant copies and all 553 images in exact-pixel groups with conflicting labels. Excluded files remain in the raw source folders and are recorded in the manifests.

Chest X-ray v2 shares 554 exact decoded test images with the previous internal test. Width, height, aspect ratio, color mode, and EXIF presence alone reached 98.22% validation balanced accuracy and 60.96% test balanced accuracy. These features can carry acquisition shortcuts, and the image model was not tested for reliance on them. The replacement test is internal.

The per-class and per-split counts, source paths, manifest fingerprints, and exclusion reasons are recorded in the audit JSON files under `data/processed/provider-v3/`. The old-vs-new comparison is in `outputs/provider-v3-verification/pneumonia_release_comparison.json`.
