"""Tie the repair to preserved evidence without modifying legacy artifacts."""
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import torch
from data.manifests import load_manifest,write_json,inspect_image,CLASSES,PAIR_SOURCE,PAIRS

base=ROOT/'outputs/legacy_before_repair_v3'
splits=json.loads((base/'split_manifests.json').read_text(encoding='utf-8'))
report={'duplicate_source':PAIR_SOURCE,'legacy_status':'superseded','tasks':{}}
for task in ['pneumonia','skin','brain']:
    ck=torch.load(base/'models/checkpoints'/f'{task}_latest.pt',map_location='cpu',weights_only=True)
    report['tasks'][task]={'checkpoint_keys':list(ck),'last_epoch':ck.get('epoch'),'task_config':ck.get('task_config'),
                           'finite_weights':all(torch.isfinite(v).all().item() for v in ck['model_state_dict'].values()),
                           'has_versioned_preprocessing':'preprocessing' in ck.get('task_config',{})}
rows,_=load_manifest('skin'); lookup={r['image_id']:r for r in rows}
report['published_pairs_crossing_original_split']=[{'a':'ISIC_'+a,'b':'ISIC_'+b,'original_splits':[lookup['ISIC_'+a]['original_split'],lookup['ISIC_'+b]['original_split']],
                                                  'repaired_group':lookup['ISIC_'+a]['group_id']} for a,b in PAIRS if lookup['ISIC_'+a]['original_split']!=lookup['ISIC_'+b]['original_split']]
report['old_positional_pairing_simulation']={}
for split in ['train','val','test']:
    paths=[Path(p) for p in splits['brain'][split]['images']]
    mismatches=0
    for parent in sorted({p.parent for p in paths}):
        images=sorted([p for p in paths if p.parent==parent])
        masks=sorted(parent.glob('*_mask.tif'))
        mismatches+=sum(mask.name!=image.stem+'_mask.tif' for image,mask in zip(images,masks))
    report['old_positional_pairing_simulation'][split]={'images':len(paths),'mismatches':mismatches}
report['mri_training_provenance_limit']='Positional pairing failure reproduced; old checkpoint does not store targets or preprocessing fingerprints. Attribution of that code to the old run relies on prior audit evidence, not weights alone.'
rows,audit=load_manifest('pneumonia')
excluded=[]
for name in audit['source_files_excluded_by_legacy_filename_boundary']:
    p=ROOT/name
    excluded.append({'image_path':name,'split':'excluded','reason':'conservative legacy filename-group test boundary; proxy is not verified patient identity',
                     'class':p.parent.name,'label':int(p.parent.name=='PNEUMONIA'),**inspect_image(p)})
out=ROOT/'outputs/repair-v3-verification'
write_json(out/'pneumonia_source_exclusions.json',excluded)
report['chest_source_exclusions']=len(excluded)
write_json(out/'legacy_evidence.json',report)
print(json.dumps({'legacy_epochs':{t:r['last_epoch'] for t,r in report['tasks'].items()},'crossing_skin_pairs':len(report['published_pairs_crossing_original_split']),
                  'positional_mask_mismatches':report['old_positional_pairing_simulation'],'source_exclusions':len(excluded)},indent=2))
