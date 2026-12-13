# DenseNet-201 versus retained models

Single-seed offline historical replay. Do not change published models, decisions
or availability. Test the new backbone separately in each task, without using
any test data for selection. Use seed 42, all eligible training examples,
shuffled minibatches, the original loss, AdamW, gradient clipping, BF16
training, a factor 0.5 plateau scheduler and validation early stopping with
patience 8 from epoch 6 and minimum improvement 0.002. Run one full fit per
new encoder after smoke training and reload. Reuse archived classifiers and
their policies. Comparisons include differences in pretraining and prior
fine-tuning. Freeze weights and policies before paired historical replay.
Use 300 paired group bootstrap replicates with seed 2026.

Classifiers use torchvision ImageNet DenseNet-201, the same 512-unit head,
batch 16, 224px repository raster transforms, 2e-5 backbone and 1e-4 head.
Fit positive temperature on calibration only. Membership is identical to
the previous DenseNet-121 comparisons. Preserve test order.

* Chest: test for fewer false positives than both B2 and D121 at the highest
  inclusive calibration threshold keeping 98% sensitivity. Require observed
  sensitivity >=98%. Report ordinary 0.50 separately. Validation balanced
  accuracy selects weights. Report validation specificity at 98% sensitivity.
* HAM10000: use one lexicographically first view per lesion/duplicate group on
  all splits. Validate by ordinary macro F1. Test for more melanoma referrals
  at <=10 false reviews per 100 non-melanomas. Four rotations, mandatory
  ordinary calls, calibration tie breaks by fewer false reviews then higher
  threshold. Also compare the policy that preserves B1 calls in each arm.
* OCT: validate by macro F1. Compare DRUSEN recall against current B0,
  D121 and the B0 specialist. Require all recalls >=80%, ten-bin ECE <=5%,
  no NLL/Brier degradation from own raw outputs, positive support and
  validation early stopping. Keep withheld pending independent review.
* MRI: run matched U-Nets with DenseNet-201, DenseNet-121 and EfficientNet-B0
  encoders from scratch like the existing ResNet-34 U-Net. Batch 8, 256px,
  1e-4, BCE plus Dice. Select by mean validation patient Dice. Use the
  original full validation split and fixed inclusive 0.50 mask cutoff,
  since this manifest has no separate calibration group. Require fewer
  wholly missed components, no increase in small misses, FP pixels/scan
  <=105% of baseline, and report any decline in mean and P10 patient Dice.
  No reduction is establishable against zero baseline misses. No negative
  scans are available. Preserve numeric ordering, gaps and raster endpoints.
