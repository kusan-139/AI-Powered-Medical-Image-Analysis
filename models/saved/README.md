# Saved research models

Use [the setup instructions](../../README.md#quick-start) to restore the dataset manifests. Start the dashboard with `python main.py --mode dashboard --offline` and choose **Compare models** to run the three comparison models for a task. These checkpoints are for research only.

| Task | Model | Weights | Role |
|---|---|---|---|
| Chest X-ray | DenseNet-201 | [pneumonia_densenet201.pt](pneumonia_densenet201.pt) | Offline selection |
| Chest X-ray | DenseNet-121 | [pneumonia_densenet121.pt](pneumonia_densenet121.pt) | Comparison |
| Chest X-ray | EfficientNet-B2 | [pneumonia_best.pt](pneumonia_best.pt) | Original dashboard and comparison |
| Skin | EfficientNet-B1 | [skin_best.pt](skin_best.pt) | Offline selection with four-rotation review |
| Skin | DenseNet-121 | [skin_densenet121.pt](skin_densenet121.pt) | Comparison |
| Skin | DenseNet-201 | [skin_densenet201.pt](skin_densenet201.pt) | Comparison |
| Brain MRI | U-Net / ResNet-34 | [brain_best.pt](brain_best.pt) | Offline selection |
| Brain MRI | U-Net / DenseNet-201 | [Part 1](brain_unet_densenet201.pt.part01) · [Part 2](brain_unet_densenet201.pt.part02) · [Part 3](brain_unet_densenet201.pt.part03) | Comparison, assembled in memory |
| Brain MRI | U-Net / EfficientNet-B0 | [brain_unet_efficientnet_b0.pt](brain_unet_efficientnet_b0.pt) | Comparison |
| Brain MRI | U-Net / DenseNet-121 | [brain_unet_densenet121.pt](brain_unet_densenet121.pt) | Additional study checkpoint |
| Retinal OCT | DenseNet-201 | [oct_densenet201.pt](oct_densenet201.pt) | Comparison and calibration experiments |
| Retinal OCT | DenseNet-121 | [oct_densenet121.pt](oct_densenet121.pt) | Comparison |
| Retinal OCT | EfficientNet-B0 | [oct_efficientnet_b0.pt](oct_efficientnet_b0.pt) + [CNV/DRUSEN head](oct_efficientnet_b0_cnv_drusen_head.pt) | Comparison |
| Retinal OCT | DenseNet-201 specialist | [CNV/DRUSEN head](oct_densenet201_cnv_drusen_head.pt) | Separate experiment using the DenseNet-201 weights |

The original `*_best.pt` filenames support the earlier dashboard. The [selection manifest](../research/selection.json) identifies the offline choices. The [comparison manifest](../research/comparison.json) records model order, SHA-256 digests, MRI part order and operating policies. The MRI digest covers all three parts concatenated in order.

## OCT experiments

The [additional research settings](research_extras.json) include the MRI DenseNet-121 digest and two separate OCT DenseNet-201 experiments. Both reuse the same base checkpoint. The dashboard keeps the original three-way comparison for reproducibility.

- **Recalibrated cutoff** uses the adjusted DRUSEN minus CNV logit margin. It does not use a specialist head.
- **Specialist** uses the DenseNet-201 head with its own normalization, cutoff and temperature. Pair each head with the backbone in its filename.

Both policies add the DRUSEN offset first. If CNV or DRUSEN leads, the margin must exceed the cutoff to choose DRUSEN. The winning logit stays at the pair maximum and the losing logit falls by the absolute distance from the cutoff. Apply temperature scaling after routing. Independent validation is pending. Single-model OCT prediction and evaluation remain disabled.
