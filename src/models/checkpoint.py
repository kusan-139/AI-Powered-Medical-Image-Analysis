"""Strict repaired-artifact loading. Legacy weights are never a fallback."""
from pathlib import Path
import math
import torch
from data.manifests import VERSION,CLASSES,load_manifest,load_manifest_audit,digest
from preprocessing.preprocess import contract

def checkpoint_digest(path): return digest(path)
def validate_config(task,checkpoint,require_calibration=True):
    if checkpoint.get('pipeline_version')!=VERSION or checkpoint.get('task')!=task:
        raise ValueError('Legacy or incompatible model. Run corrected training and evaluation before serving it.')
    cfg=checkpoint['task_config']
    if cfg.get('class_names')!=CLASSES[task]: raise ValueError('Checkpoint class mapping mismatch')
    if cfg.get('preprocessing')!=contract(task,cfg['input_size']): raise ValueError('Checkpoint preprocessing mismatch')
    audit = load_manifest(task)[1] if task == 'skin' else load_manifest_audit(task)
    if cfg.get('manifest_sha256')!=audit['sha256']: raise ValueError('Checkpoint dataset manifest mismatch')
    if cfg.get('threshold')!=.5: raise ValueError('Unsupported threshold; baseline prespecifies 0.5')
    if task!='brain' and require_calibration:
        calibration=cfg.get('calibration',{})
        temperature=calibration.get('temperature',0)
        if not math.isfinite(temperature) or temperature<=0 or calibration.get('split')!='calibration' or calibration.get('manifest_sha256')!=audit['sha256']:
            raise ValueError('Matching development calibration is unavailable')
        source=checkpoint.get('source_checkpoint_sha256')
        if not isinstance(source,str) or len(source)!=64 or calibration.get('source_checkpoint_sha256')!=source:
            raise ValueError('Calibration was fitted to a different source checkpoint')
    return cfg

def load_model(task,path,device,require_calibration=True,require_published=False,*,expected_sha256=None):
    source = Path(path)
    # Frozen studies still record the original dashboard filenames.
    root = Path(__file__).resolve().parents[2]
    if source.parent == root / 'models/saved' and not source.exists():
        from models.saved_paths import study_path
        source = study_path(root, source.relative_to(root))
    if expected_sha256 is not None:
        import hashlib
        from io import BytesIO
        if require_published and task == 'oct':
            raise ValueError('OCT requires the reviewed publication path')
        blob = source.read_bytes()
        if hashlib.sha256(blob).hexdigest() != expected_sha256:
            raise ValueError('Selected checkpoint digest mismatch')
        source = BytesIO(blob)
    if require_published and task == 'oct':
        import hashlib
        from io import BytesIO
        from evaluation.oct_release import reviewed_report
        approved = reviewed_report(source)
        blob = source.read_bytes()
        if hashlib.sha256(blob).hexdigest() != approved['checkpoint_sha256']:
            raise ValueError('OCT checkpoint changed during release verification')
        source = BytesIO(blob)
    checkpoint=torch.load(source,map_location='cpu',weights_only=True)
    return model_from_checkpoint(task,checkpoint,device,require_calibration,require_published)


def model_from_checkpoint(task,checkpoint,device,require_calibration=True,require_published=False):
    """Build from an already verified, deserialized checkpoint."""
    cfg=validate_config(task,checkpoint,require_calibration)
    if require_published and task != 'oct' and checkpoint.get('evaluation_status')!='evaluated_internal_test':
        raise ValueError('Model is not published by the repaired calibration/evaluation pipeline')
    state=checkpoint['model_state_dict']
    if not all(torch.isfinite(v).all().item() for v in state.values()): raise ValueError('Nonfinite checkpoint weights')
    from training.trainer import build_model
    model=build_model(task,cfg,False)
    model.load_state_dict(state,strict=True)
    return model.to(device).eval(),cfg
