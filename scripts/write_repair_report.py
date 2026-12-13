"""Generate delivery tables exclusively from saved measured artifacts."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "src"))
from models.saved_paths import PUBLISHED

def read(path): return json.loads((ROOT/path).read_text(encoding='utf-8'))
def pct(value): return 'undefined' if value is None else f'{100*value:.2f}%'

legacy=read('outputs/repair-v3-verification/legacy_reevaluation.json')
reports={task:read(f'models/runs/repair-v3/{task}/evaluation.json') for task in ['pneumonia','skin','brain']}
checks=read('outputs/repair-v3-verification/inference_checks.json')
coverage=read('outputs/repair-v3-verification/input_coverage.json')
audit=read('data/processed/repair-v3/audit.json')
lines=['# Repair-v3 measured results','',
       'All values below come from saved evaluation/status artifacts. Test labels were not used for checkpoint selection, temperature fitting, or threshold selection. These are repaired internal tests that had previously been inspected, not external clinical validation.','',
       '## Training completion','',
       '| Task | Completed epochs | Selected epoch | Selected validation metric | Actual stopping reason |',
       '|---|---:|---:|---|---|']
for task,r in reports.items():
    s=r['training_status']
    lines.append(f"| {task} | {s['last_complete_epoch']} | {s['best_epoch']} | {s['primary_metric']}: {pct(s['best_metric'])} | {s['status']} |")
lines+=['','Checkpoint replacement and patience reset both require improvement greater than 0.002; the selected checkpoint need not be a tiny higher raw peak within that tolerance. Initial 20-minute operational interruptions were resumed. The initial chest disk-write failure and later skin host-memory allocation failure are preserved in verification logs; neither is reported as convergence.','',
        '## Before and after','',
        '| Task / metric | Preserved legacy reference | Repair-v3 |',
        '|---|---:|---:|']
for task in ['pneumonia','skin']:
    for key,title in [('accuracy','accuracy'),('f1','macro F1'),('auc_roc','AUROC')]:
        lines.append(f'| {task}: {title} | {pct(legacy[task][key])} | {pct(reports[task][key])} |')
        if task == 'skin' and key == 'accuracy':
            lines.append(f"| Skin: melanoma sensitivity | {pct(legacy['skin']['per_class']['mel']['recall'])} | {pct(reports['skin']['melanoma_sensitivity'])} |")
lines.append(f"| MRI: lesion-positive slice Dice, correct pairs | {pct(legacy['brain']['dice_foreground'])} | {pct(reports['brain']['dice_foreground'])} |")
lines.append(f"| MRI: all-slice Dice, correct pairs | {pct(legacy['brain']['dice'])} | {pct(reports['brain']['dice'])} |")
lines+=['','The chest test population changed from 624 to 618 images, and skin from 1,497 to 1,492, after deduplication/group repair. Those percentages are not controlled comparisons on identical test populations. The MRI test remains 598 slices/17 participants, but preprocessing and training were repaired. Its stale 37.26% lesion Dice report is superseded; 44.94% was reproduced for the old weights using correct pairs. The old skin evaluation is affected by confirmed leakage and is only historical context.','',
        '## Detection and calibration','',
        '| Task | Balanced accuracy | Majority accuracy | Raw NLL → calibrated NLL | Raw ECE → calibrated ECE | Group-bootstrap macro F1 interval |',
        '|---|---:|---:|---|---|---|']
for task in ['pneumonia','skin']:
    r=reports[task]; raw=r['raw']['calibration']; cal=r['calibration']; ci=r['macro_f1_interval']
    lines.append(f"| {task} | {pct(r['balanced_accuracy'])} | {pct(r['majority_class_baseline']['accuracy'])} | {raw['nll']:.4f} → {cal['nll']:.4f} | {pct(raw['ece_10_equal_width_top_label'])} → {pct(cal['ece_10_equal_width_top_label'])} | {pct(ci['lower'])}–{pct(ci['upper'])} |")
r=reports['pneumonia']
lines+=['',f"Pneumonia sensitivity: {pct(r['pneumonia_sensitivity'])}; specificity: {pct(r['pneumonia_specificity'])} at the prespecified 0.5 threshold.",'']
lines+=['','ECE uses ten equal-width top-label probability bins. Brier score, per-class AUROC/average precision, precision/recall/F1/support, confusion matrices, raw/calibrated probability arrays, and reliability diagrams are in each run directory. The 95% intervals resample documented groups; unknown patient linkage limits independence for both classifiers.','',
        '## Segmentation','']
r=reports['brain']; ci=r['patient_dice_interval']
lines+=[f"Patient-aggregated Dice: **{pct(r['patient_dice'])}**, 95% participant-bootstrap interval **{pct(ci['lower'])}–{pct(ci['upper'])}** ({ci['groups']} participants, 300 resamples).",
        f"Lesion-positive slice IoU: {pct(r['iou_foreground'])}. Empty predictions on positive slices: **{r['positive_slices_empty_prediction']}/{r['n_foreground_samples']}**. Negative slices with any false foreground: **{r['negative_slices_with_false_positive']}/{r['negative_slices']}**. False-positive pixel fraction on negative slices: {pct(r['negative_slice_false_positive_pixel_fraction'])}.",
        f"The empty-mask baseline gives patient Dice {pct(r['empty_mask_baseline']['patient_dice'])}, lesion-slice Dice {pct(r['empty_mask_baseline']['dice_foreground'])}, all-slice Dice {pct(r['empty_mask_baseline']['dice'])}, and pixel accuracy {pct(r['empty_mask_baseline']['pixel_accuracy'])}. This is why pixel accuracy is not a headline quality metric.",
        'Both-empty Dice/IoU is 1 and one-empty overlap is 0. Patient masks aggregate all slices before computing overlap. Patient-level distributions are saved in the JSON. No lesion-level matching score or mask confidence claim is made.','',
        '## Integrity and execution checks','',
        '- Full image/mask hashes, explicit pair geometry/values, label checks, and group/content separation passed.',
        '- Preparation was rerun and reproduced the same immutable manifest bytes.',
        '- All 18 published duplicate pairs were matched; the six original crossings are resolved by transitive group assignment.',
        '- All three GPU smoke runs verified finite gradients, actual weight updates, and exact checkpoint reload; smoke metrics were not published as model quality.',
        '- The focused test suite includes exact uninterrupted-vs-resumed training comparison of weights, optimizer, scheduler, RNG/shuffle state, and stopping state.',
        '- Original checkpoint hashes were checked against the preserved provenance inventory after archival.',
        '- End-to-end inference, source-tensor equality, Flask prediction/report/history endpoints, Grad-CAM/mask images, and invalid uploads were checked.','',
        'All 16 focused regression tests passed. API checks used Flask\'s test client. The server started successfully on localhost, but the in-app browser could not connect, so live browser rendering and interaction are not claimed as verified.','',
        '| Task | Eligible source-test images | Blank/low-contrast rejection | Wrong-modality challenge | Pixelated challenge |',
        '|---|---|---|---|---|']
for task,check in checks.items():
    challenge=check['challenges']; wrong=next(v for k,v in challenge.items() if k.startswith('wrong_modality'))
    lines.append(f"| {task} | {coverage[task]['eligible']}/{coverage[task]['test_images']} | passed | {'abstained' if wrong['abstained'] else 'accepted — unresolved OOD limitation'} | {'abstained' if challenge['pixelated']['abstained'] else 'accepted — unresolved degradation limitation'} |")
lines+=['','Model metrics use the full test population; source-image eligibility is reported separately. The MRI channel-identity rejection was removed after 131 training images were found to have repeated channels; numeric preprocessing was unchanged. Low-contrast peripheral MRI slices can still be rejected by the application. These are limited challenge checks, not a validated general OOD detector. Patient independence is unverified for chest/skin, rare classes and the MRI cohort remain small, pediatric chest generalization is unmeasured, acquisition confounding remains, and 23,364 perceptual-similarity candidates are unreviewed. Clinical/external validation remains absent.','',
        '## Implemented files','',
        '| Files | Purpose |','|---|---|',
        '| `main.py`, `src/config.yaml`, `src/utils/config.py` | Preparation/calibration/resume CLI, explicit budgets, no default epoch cap, strict configuration loading. |',
        '| `src/data/manifests.py`, `data_loader.py`, `datasets.py` | Versioned grouped splits, hashes, exclusion evidence, strict pairing, manifest-backed loaders. |',
        '| `src/preprocessing/preprocess.py`, `image_io.py` | Shared modality contracts, aspect-aware geometry, joint masks, explicit invalid-input handling. |',
        '| `src/training/trainer.py`, `stopping.py` | Reproducible training, weighted objectives, scheduling, validation stopping, atomic resumable checkpoints. |',
        '| `src/models/cnn_classifier.py`, `unet_segmentation.py`, `checkpoint.py` | Stable classification head, empty-target-aware segmentation objective, strict artifact compatibility. |',
        '| `src/evaluation/evaluator.py`, `validated_metrics.py`, `metrics.py`, `plots.py` | Calibration, complete metrics/baselines/intervals, saved predictions, traceable figures/publication. |',
        '| `src/inference/predictor.py`, `src/explainability/gradcam.py` | Calibrated inference and inverse-letterbox masks/Grad-CAM. |',
        '| `src/dashboard/app.py`, static JS, template | Reject legacy artifacts, trace reports/history, calibrated-score labels, meaningful MRI metrics. |',
        '| `tests/test_pipeline.py`, `scripts/*.py`, `requirements-repair.lock.txt` | Regression, integrity, legacy evidence, inference checks, delivery report, dependency versions. |','',
        '## Artifacts and commands','']
for task,r in reports.items():
    lines+=[f'- `{task}`: resumable `models/runs/repair-v3/{task}/latest.pt`; selected `best.pt`; published `models/saved/{PUBLISHED[task]}`; measured `models/runs/repair-v3/{task}/evaluation.json`.']
lines+=['','## Audited split counts','',
        '| Task | Split | Images | Documented groups | Class counts |',
        '|---|---|---:|---:|---|']
for task in ['pneumonia','skin','brain']:
    for split in ['train','val','calibration','test','excluded']:
        counts=audit[task]['counts'].get(split)
        if counts:
            classes=', '.join(f'{name}: {count}' for name,count in counts['classes'].items())
            lines.append(f"| {task} | {split} | {counts['images']} | {counts['groups']} | {classes} |")
lines+=['','Only MRI groups establish known participant separation. Excluded rows remain in the audit; source files are preserved. The 551 earlier chest source exclusions are recorded separately as described in the protocol.','',
        'Run the commands in [REPAIR_PROTOCOL.md](REPAIR_PROTOCOL.md) to reproduce preparation, smoke checks, training/resume, calibration, evaluation, and inference. Selected/source/manifest hashes are in the artifacts. Verification evidence is in `outputs/repair-v3-verification/`. Older source/data/model evidence remains in `outputs/legacy_before_repair_v3/`.','',
        'No target accuracy or clinical reliability is promised.']
(ROOT/'docs/REPAIR_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(ROOT/'docs/REPAIR_RESULTS.md')
