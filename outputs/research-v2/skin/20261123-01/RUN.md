# Lesion review decision

**Retain the four-rotation policy offline pending independent clinic evidence.** At a calibration-selected threshold of 0.13486378, four rotations detected 77/92 melanomas and missed 15 on historical replay. Ordinary inference detected 60 and missed 32. The paired gain was 18.48 percentage points (95% lesion-cluster interval 10.87 to 27.17). The proposed rule retained every ordinary melanoma call. It added 17 melanomas and 53 non-melanomas, or 4.12 additional reviews per additional melanoma. Its 88 false reviews among 1,025 non-melanomas were 8.59 per 100. Its 165 reviews among 1,117 eligible lesions were 14.77 per 100. Actual consecutive clinic workload remains unmeasured.

| Historical rule | Detected / 92 | Missed | All reviews | False reviews / 1,025 |
|---|---:|---:|---:|---:|
| Ordinary | 60 | 32 | 95 | 35 |
| Calibrated score | 67 | 25 | 138 | 71 |
| Eight views | 73 | 19 | 159 | 86 |
| Four unmirrored rotations | 77 | 15 | 165 | 88 |

Against eight views, four recovered four melanomas and lost none, newly flagged nine non-melanomas and cleared seven. Six additional reviews yielded four additional melanoma detections (1.50 per net gain). Against the score rule it recovered 11 melanomas and lost one, newly flagged 35 non-melanomas and cleared 18. The net was 2.70 extra reviews per extra melanoma. The linked calibration and test denominators were 669/890 and 1,117/1,492; 221 and 375 secondary views were excluded identically. The earlier 1,492-image comparison used archived argmax calls, three of which differed from fresh batch-eight inference. Its counts are in skin_image_replay.json. Both sides of the lesion comparison used fresh inference. The 300-resample intervals cluster by verified lesion/duplicate group. Patient, clinic, device and documented skin tone were unavailable for all 1,117.

On 760 validation lesions ordinary missed 27 melanomas, 19 called nevus and six benign keratosis-like. Per-orientation scores by lesion and error stratum are in the validation files. At their locked thresholds four views recovered 13 of the 15 eight-view incremental detections and produced 58 false reviews among 697 non-melanomas. The four-view run took 60.1 ms median and 67.7 ms p95 versus 114.0 and 129.6 ms for eight views, including decode and synchronized scores. Ordinary took 20.2 and 22.6 ms. Thirty lesion-matched repetitions followed five warmups with rotating arm order and a resident RTX 5060 model. Acquisition differences and effects by documented skin tone require a linked clinic cohort. The historical test was already inspected during v1. It cannot establish this queue's performance in practice.
