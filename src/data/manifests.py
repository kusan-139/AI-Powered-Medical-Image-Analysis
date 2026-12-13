"""Versioned, auditable dataset preparation. Raw data is never changed."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
VERSION = 'repair-v3'
DIRECTORY = ROOT / 'data/processed' / VERSION
def manifest_directory(task):
    if task in {'pneumonia', 'oct'}:
        return ROOT / 'data/processed/provider-v3'
    return DIRECTORY


CLASSES = {'oct': ['CNV', 'DME', 'DRUSEN', 'NORMAL'], 'pneumonia': ['Normal', 'Pneumonia'], 'skin': ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'], 'brain': ['Background', 'Tumor']}
# Confirmed pairs, Fig. 5 (a-r); tentative pairs in Fig. 6 are NOT joined.
PAIR_SOURCE = 'https://www.nature.com/articles/s41597-025-04382-5'
PAIRS = [('0033481','0033421'),('0033556','0032634'),('0029152','0033173'),('0029036','0027027'),('0027820','0028209'),('0027689','0032647'),('0030906','0024879'),('0033391','0034186'),('0025226','0030074'),('0026087','0025664'),('0024736','0029748'),('0024770','0027811'),('0027162','0029061'),('0024602','0032283'),('0029625','0024629'),('0030000','0031392'),('0024437','0031299'),('0033374','0033417')]

def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False), encoding='utf-8')

class UnionFind:
    def __init__(self, keys): self.parent = {k: k for k in keys}
    def find(self, key):
        if self.parent[key] != key: self.parent[key] = self.find(self.parent[key])
        return self.parent[key]
    def join(self, a, b):
        a, b = self.find(a), self.find(b)
        self.parent[max(a,b)] = min(a,b)

def inspect_image(path):
    with Image.open(path) as im:
        im.load()
        arr = np.asarray(im.convert('RGB'))
        small = np.asarray(im.convert('L').resize((9,8)))
        info = {'width': im.width, 'height': im.height, 'mode': im.mode,
                'has_exif': bool(im.getexif())}
    if min(arr.shape[:2]) < 32: raise ValueError(f'Image too small: {path}')
    info.update(sha256=digest(path), pixel_sha256=hashlib.sha256(str(arr.shape).encode()+arr.tobytes()).hexdigest(),
                dhash=f'{int.from_bytes(np.packbits(small[:,1:] > small[:,:-1]).tobytes(), "big"):016x}')
    return info

def validate_rows(rows, task):
    active = [r for r in rows if r['split'] != 'excluded']
    split_fields = ['group_id', 'sha256', 'pixel_sha256']
    if task in {'pneumonia', 'oct'}:
        if any(not row.get('participant_id') for row in active):
            raise ValueError(f'Missing source participant ID in {task}')
        split_fields.append('participant_id')
    if task == 'skin':
        by_image = {r['image_id']: r for r in rows}
        if len(by_image) != len(rows) or not all(by_image):
            raise ValueError('Missing or repeated Dermoscopy image_id')
        if any(not r['lesion_id'] for r in rows):
            raise ValueError('Missing Dermoscopy lesion_id')
        split_fields.append('lesion_id')
        for a, b in PAIRS:
            first, second = by_image.get(f'ISIC_{a}'), by_image.get(f'ISIC_{b}')
            if first is None or second is None or first['group_id'] != second['group_id']:
                raise ValueError(f'Unlinked published Dermoscopy duplicate: ISIC_{a}, ISIC_{b}')
    for field in split_fields:
        seen = {}
        for r in active:
            old = seen.setdefault(r[field], r['split'])
            if old != r['split']: raise ValueError(f'{field} crosses splits: {r["image_path"]}')
    if len({r['image_path'] for r in rows}) != len(rows): raise ValueError('Repeated image path')
    for r in active:
        if r['label'] not in range(len(CLASSES[task])): raise ValueError('Invalid label')
        if task == 'brain':
            image, mask = ROOT / r['image_path'], ROOT / r['mask_path']
            if mask.name != image.stem + '_mask.tif' or mask.parent != image.parent:
                raise ValueError(f'Ambiguous MRI pair: {image}')
            with Image.open(image) as im, Image.open(mask) as ma:
                target = np.asarray(ma)
                if im.size != ma.size or target.ndim != 2: raise ValueError(f'Mask geometry: {mask}')
                if not set(np.unique(target)).issubset({0,1,255}): raise ValueError(f'Nonbinary mask: {mask}')
            if r['participant_id'] != '_'.join(image.parent.name.split('_')[:3]): raise ValueError('Participant mismatch')
    for split in ['train','val','test'] + ([] if task == 'brain' else ['calibration']):
        subset = [r for r in active if r['split'] == split]
        if not subset: raise ValueError(f'Empty {task}/{split}')
        if task != 'brain' and {r['label'] for r in subset} != set(range(len(CLASSES[task]))):
            raise ValueError(f'Missing class in {task}/{split}')

def prepare(task='all'):
    from data.provider_sources import prepare_source

    if task in {'pneumonia', 'oct'}:
        return prepare_source(task)
    baseline = json.loads((ROOT/'outputs/legacy_before_repair_v3/split_manifests.json').read_text(encoding='utf-8'))
    meta = {r['image_id']: r for r in csv.DictReader((ROOT/'data/raw/skin_lesion/HAM10000_metadata.csv').open())}
    participants = {r['Patient'] for r in csv.DictReader((ROOT/'data/raw/brain_mri/data.csv').open())}
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    reports = {}
    requested = task
    for legacy_task, data in baseline.items():
        if legacy_task not in {'skin', 'brain'} or requested not in {'all', legacy_task}:
            continue
        if (DIRECTORY / f'{legacy_task}.jsonl').is_file():
            _, reports[legacy_task] = load_manifest(legacy_task)
            continue
        legacy_root = 'C:/Users/kusan/Desktop/AI-Powered Medical Image Analysis/'
        for partition in data.values():
            if isinstance(partition, dict) and 'images' in partition:
                partition['images'] = [str(path).replace('\\', '/').removeprefix(legacy_root)
                                       for path in partition['images']]
        task = legacy_task
        rows = []
        for split in ['train','val','test']:
            for path in data[split]['images']:
                p = Path(path)
                p = p if p.is_absolute() else ROOT/p
                r = dict(image_path=p.relative_to(ROOT).as_posix(), original_split=split, split=split,
                         image_id=p.stem, participant_id=None, lesion_id=None, mask_path=None,
                         mask_sha256=None, exclusion_reason=None, **inspect_image(p))
                if task == 'brain':
                    r['participant_id'] = '_'.join(p.parent.name.split('_')[:3])
                    if r['participant_id'] not in participants: raise ValueError('Unknown participant')
                    mask = p.with_name(p.stem+'_mask.tif')
                    with Image.open(mask) as im: foreground = float((np.asarray(im)>0).mean())
                    r.update(mask_path=mask.relative_to(ROOT).as_posix(), mask_sha256=digest(mask),
                             foreground_fraction=foreground, label=int(foreground>0), group_id=r['participant_id'], group_type='verified_participant')
                else:
                    m = meta[p.stem]
                    r.update(label=CLASSES[task].index(m['dx']), lesion_id=m['lesion_id'], group_id=m['lesion_id'], group_type='lesion_and_verified_duplicate')
                r['class'] = CLASSES[task][r['label']]
                rows.append(r)
        # Preserve original MRI participant split exactly; detect orphan masks too.
        if task == 'brain':
            actual = set((ROOT/'data/raw/brain_mri').glob('TCGA_*/*_mask.tif'))
            expected = {ROOT/r['mask_path'] for r in rows}
            if actual != expected: raise ValueError('Missing or orphan MRI masks')
        uf = UnionFind([r['image_id'] for r in rows])
        for field in ['group_id','sha256','pixel_sha256']:
            seen = {}
            for r in rows:
                key = r[field]
                if key in seen: uf.join(r['image_id'], seen[key])
                seen[key] = r['image_id']
        pair_audit=[]
        if task == 'skin':
            lookup = {r['image_id']:r for r in rows}
            for a,b in PAIRS:
                a,b='ISIC_'+a,'ISIC_'+b
                uf.join(a,b)
                pair_audit.append({'a':a,'b':b,'original_splits':[lookup[a]['split'],lookup[b]['split']]})
        groups=defaultdict(list)
        for r in rows:
            r['group_id']=uf.find(r['image_id']); r['duplicate_group_id']=r['group_id']
            groups[r['group_id']].append(r)
        order={'train':0,'val':1,'test':2}
        for members in groups.values():
            labels={r['label'] for r in members}
            if task!='brain' and len(labels)>1: raise ValueError('Conflicting verified-group labels')
            splits={r['split'] for r in members}
            if len(splits)>1 and task!='skin': raise ValueError('Source boundary conflict requires review')
            # Minimal documented repair: all connected lesions go to earliest development split.
            chosen=min(splits,key=order.get)
            for r in members: r['split']=chosen
        # Remove only redundant exact decoded copies, deterministically. Keep evidence rows.
        if task != 'brain':
            seen={}
            for r in sorted(rows,key=lambda r:r['image_path']):
                key=r['pixel_sha256']
                if key in seen:
                    r.update(split='excluded', exclusion_reason='exact_pixel_duplicate', retained_image=seen[key])
                else: seen[key]=r['image_path']
            train_groups=sorted({r['group_id'] for r in rows if r['split']=='train'})
            labels={r['group_id']:r['label'] for r in rows if r['split']=='train'}
            _, calibration=train_test_split(train_groups,test_size=.12,random_state=314159,stratify=[labels[g] for g in train_groups])
            calibration=set(calibration)
            for r in rows:
                if r['split']=='train' and r['group_id'] in calibration: r['split']='calibration'
        validate_rows(rows,task)
        rows.sort(key=lambda r:r['image_path'])
        content=''.join(json.dumps(r,sort_keys=True,separators=(',',':'))+'\n' for r in rows)
        path=DIRECTORY/f'{task}.jsonl'
        if path.exists() and path.read_text(encoding='utf-8')!=content: raise ValueError('Version already exists with different content; bump version')
        path.write_text(content,encoding='utf-8',newline='\n')
        report={'version':VERSION,'sha256':digest(path),'classes':CLASSES[task], 'pair_source':PAIR_SOURCE if task=='skin' else None,
                'published_pairs':pair_audit, 'counts':{}, 'test_previously_inspected':True,
                'split_policy':'Preserve prior boundaries; skin connected groups move to train before val before test; classifiers reserve 12% of remaining train groups for calibration.',
                'patient_identity':'verified' if task=='brain' else 'unavailable; groups are not proven patients'}
        for split in ['train','val','calibration','test','excluded']:
            sub=[r for r in rows if r['split']==split]
            report['counts'][split]={'images':len(sub),'groups':len({r['group_id'] for r in sub}),'classes':dict(Counter(r['class'] for r in sub)),
                                    'participants':len({r['participant_id'] for r in sub if r['participant_id']})}
        # dHash similarity is candidate evidence ONLY, never an automatic merge.
        if task=='skin':
            candidates=[]
            vals=[int(r['dhash'],16) for r in rows]
            for i,a in enumerate(rows):
                for j in range(i):
                    if a['group_id']!=rows[j]['group_id'] and (vals[i]^vals[j]).bit_count()<=4:
                        candidates.append({'a':a['image_id'],'b':rows[j]['image_id'],'distance':(vals[i]^vals[j]).bit_count(),'status':'unverified_candidate'})
            write_json(DIRECTORY/'skin_similarity_candidates.json',candidates)
            report['unverified_similarity_candidates']=len(candidates)
        write_json(DIRECTORY/f'{task}_audit.json',report)
        reports[task]=report
        print(task,report['counts'],flush=True)
    if requested == 'all':
        for provider_task in ('pneumonia', 'oct'):
            reports[provider_task] = prepare_source(provider_task)
    return reports

def load_manifest_audit(task):
    directory = manifest_directory(task)
    report = json.loads((directory / f'{task}_audit.json').read_text(encoding='utf-8'))
    if digest(directory / f'{task}.jsonl') != report.get('sha256'):
        raise ValueError('Manifest fingerprint mismatch')
    return report


def load_manifest(task):
    report = load_manifest_audit(task)
    path = manifest_directory(task) / f'{task}.jsonl'
    with path.open(encoding='utf-8') as records:
        rows = [json.loads(line) for line in records]
    if task == 'skin':
        validate_rows(rows, task)
    return rows,report

def load_data(task):
    rows,report=load_manifest(task)
    result={'class_names':CLASSES[task], 'num_classes':1 if task=='brain' else len(CLASSES[task]), 'manifest_sha256':report['sha256'], 'version':VERSION}
    for split in ['train','val','calibration','test']:
        sub=[r for r in rows if r['split']==split]
        result[split]={'images':[str(ROOT/r['image_path']) for r in sub], 'labels':[r['label'] for r in sub],
                       'masks':[str(ROOT/r['mask_path']) for r in sub] if task=='brain' else [], 'groups':[r['group_id'] for r in sub], 'rows':sub}
    if task!='brain':
        counts=np.bincount(result['train']['labels'],minlength=len(CLASSES[task]))
        weights=np.sqrt(counts.sum()/(len(counts)*counts))
        result['class_weights']=(weights/weights.mean()).tolist()
    return result

if __name__=='__main__': prepare()
