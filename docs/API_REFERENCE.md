# Dashboard API

Launch with `python main.py --mode dashboard`. Tasks are `pneumonia`, `skin`, `brain`, and `oct`. Chest X-ray uses the v2 source manifest and OCT uses its own four-class model.

| Method and path | Result |
| --- | --- |
| `GET /` | Dashboard HTML |
| `GET /api/status` | Framework, CUDA status and model inventory |
| `GET /api/models` | Saved checkpoint status and training metadata per task |
| `GET /api/datasets` | Dataset descriptions |
| `GET /api/evaluate/<task>` | Held-out report matching the current checkpoint SHA-256. Returns 404 if a fresh report is required. |
| `GET /api/history/<task>` | Finite training and validation history, if available |
| `POST /api/predict` | Multipart fields `file` and `task`. Task defaults to `pneumonia`. |

Classification responses include `task`, `class`, `class_id`, `confidence` and `model`. When Grad-CAM succeeds, `gradcam_b64` contains a PNG. Brain responses include `task`, `model`, `foreground_fraction` and a base64-encoded `mask_b64` PNG at the input image resolution.

Errors return an `error` field. Invalid tasks and unreadable images return 400. Upload requests above 16 MB return 413. Missing or invalid model artifacts return 503 on prediction.

```powershell
curl.exe -F "task=pneumonia" -F "file=@path/to/chest-image.jpeg" http://127.0.0.1:5000/api/predict
```


## Repair-v3 changes

Only matching repair-v3 artifacts are served. Missing, legacy, wrong-class-map, wrong-manifest, or uncalibrated classifier artifacts are unavailable; they never fall back to older models. Invalid/blank/incompatible source input returns 400; unavailable models return 503. DICOM conversion is unavailable for these raster-trained contracts.

Classification retains `confidence` for API compatibility, but it now means the selected class's development-temperature-scaled probability, not diagnostic certainty. Responses additionally include `raw_score`, `probabilities`, `raw_probabilities`, and `score_type`. MRI `mean_foreground_score` is the mean sigmoid value on predicted model-grid foreground pixels, or null when no foreground exists; it is not a confidence estimate. Masks and Grad-CAM are mapped back through the inverse letterbox to the uploaded image geometry.

`/api/evaluate/<task>` requires checkpoint, pipeline, and manifest fingerprints. Results contain `training_status`, distinguishing validation early stopping from interrupted-before-convergence budgets. `/api/history/<task>` requires a matching checkpoint/file provenance sidecar. `/api/sample/<task>` draws random images from the repaired internal test manifest; `exclude` avoids repeating the previous example.
