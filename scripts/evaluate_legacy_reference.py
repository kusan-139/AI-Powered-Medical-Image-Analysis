"""Isolated historical evaluation. Never publishes legacy models to the dashboard."""
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
ARCHIVE=ROOT/'outputs/legacy_before_repair_v3'
sys.path.insert(0,str(ARCHIVE/'src'))
import torch
torch.set_num_threads(4)
from evaluation.evaluator import run_full_evaluation

results={}
for task in ['pneumonia','skin','brain']:
    result=run_full_evaluation(task,model_path=str(ARCHIVE/'models/saved'/f'{task}_best.pt'),save_report=False)
    if 'error' in result: raise RuntimeError(result['error'])
    result['status']='LEGACY reference only; skin has confirmed split leakage; MRI trained with bad targets'
    result['code_snapshot']=str(ARCHIVE/'src')
    result['mri_pairing_note']='Snapshot loader uses explicit sibling masks, so this re-evaluation corrects target pairing without retraining legacy weights.' if task=='brain' else None
    results[task]=result
    (ROOT/'outputs/repair-v3-verification/legacy_reevaluation.json').write_text(json.dumps(results,indent=2,allow_nan=False),encoding='utf-8')
    print(task,{key:result.get(key) for key in ['accuracy','f1','dice','dice_foreground']},flush=True)
