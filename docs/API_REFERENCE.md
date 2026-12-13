# Dashboard API

Launch with `python main.py --mode dashboard --offline` for the selected research models or `python main.py --mode dashboard` for the published profile. Tasks are `pneumonia`, `skin`, `brain`, and `oct`. Chest X-ray uses the v2 source manifest. OCT is restricted to local comparison with the original research weights.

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


## Offline comparison

`POST /api/compare` accepts multipart fields `task` and `file` in offline mode only. Use the local dashboard or a loopback client. Browser requests must come from the dashboard origin. The published profile returns 404. The existing 16 MB request limit and image quality checks apply.

```powershell
curl.exe -F "task=pneumonia" -F "file=@path/to/chest-image.jpeg" http://127.0.0.1:5000/api/compare
```

The response contains `task`, `status` set to `offline_only`, and exactly three `results` in [manifest order](../models/research/comparison.json). Each includes the model name, checkpoint hash, operating policy and its own output. Classification returns `class`, `confidence`, `probabilities`, `gradcam_b64`, `cam_target` and `has_activation`. A heatmap without positive activation displays the original image. Skin adds the rotation mean and review flag. Chest adds the alert flag. MRI returns `mask_b64`, `foreground_fraction` and `mean_foreground_score`. Images are PNGs mapped to the input geometry. Comparison responses use `Cache-Control: no-store`.

On CUDA, offline single-image classification and comparison use repeated copies of the input to match the study’s inference batch shapes (16 chest, 8 skin and OCT). Only the first output is used. This limits score drift from batch-dependent GPU kernels. Skin still averages the four distinct orientations within each model.

Missing or mismatched weights return 503 for the whole comparison. OCT requires both DenseNet checkpoints, the fine-tuned B0 weights and the specialist head from the local archive. The specialist applies the frozen offset and routes CNV/DRUSEN calls through its calibrated pair classifier. OCT remains unavailable through `/api/predict` and `/api/evaluate/oct`.

## Selected research profile

Run `python main.py --mode dashboard --offline` for the localhost-only research interface. The profile is fixed at server startup. A request cannot switch checkpoints. The default server continues to use the published research checkpoints.

- `GET /api/status` includes `offline`. In offline mode `GET /api/models` includes the backbone, parameter count, input size, status and available policy. The [selection manifest](../models/research/selection.json) supplies exact values.
- `POST /api/predict` returns the ordinary classifier output, `checkpoint_sha256`, `status` and `policy`. Chest uses DenseNet-201 and adds `pneumonia_alert` from the calibrated positive probability at the inclusive threshold. A Pneumonia argmax can be below the alert threshold. Grad-CAM targets the ordinary class.
- Skin uses EfficientNet-B1. Its `rotation_mean` averages the melanoma scores for 0°, 90°, 180° and 270°. A positive ordinary call or a mean at or above the threshold sets the single `melanoma_review` flag. MRI uses a ResNet-34 U-Net with a 0.50 cutoff.
- `GET /api/evaluate/pneumonia` and `GET /api/evaluate/skin` expose ordinary metrics and a separate `operating` object for the historical alert or review counts. The chest dashboard matrix uses alert decisions. Skin shows the seven ordinary classes.
- The OCT research candidate remains withheld. Its weights are excluded from GitHub. Eligible OCT requests return HTTP 503 for prediction and 404 for evaluation. Model availability is false.

## Repair-v3 changes

Only matching repair-v3 artifacts are served. Missing, legacy, wrong-class-map, wrong-manifest, or uncalibrated classifier artifacts are unavailable; they never fall back to older models. Invalid/blank/incompatible source input returns 400; unavailable models return 503. DICOM conversion is unavailable for these raster-trained contracts.

Classification retains `confidence` for API compatibility, but it now means the selected class's development-temperature-scaled probability, not diagnostic certainty. Responses additionally include `raw_score`, `probabilities`, `raw_probabilities`, and `score_type`. MRI `mean_foreground_score` is the mean sigmoid value on predicted model-grid foreground pixels, or null when no foreground exists; it is not a confidence estimate. Masks and Grad-CAM are mapped back through the inverse letterbox to the uploaded image geometry.

`/api/evaluate/<task>` requires checkpoint, pipeline, and manifest fingerprints. Results contain `training_status`, distinguishing validation early stopping from interrupted-before-convergence budgets. `/api/history/<task>` requires a matching checkpoint/file provenance sidecar. `/api/sample/<task>` draws random images from the repaired internal test manifest; `exclude` avoids repeating the previous example.
