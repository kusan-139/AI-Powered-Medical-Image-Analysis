"""Full integrity recheck, preprocessing contact sheets, and acquisition probe."""
import json
from pathlib import Path
import random
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data.manifests import load_manifest,validate_rows,digest,write_json,manifest_directory
from preprocessing.preprocess import decode,transform,denormalize_torch

def main():
    out=ROOT/'outputs/provider-v3-verification'; out.mkdir(parents=True,exist_ok=True)
    checks={}
    for task in ['pneumonia','skin','brain','oct']:
        rows,audit=load_manifest(task); validate_rows(rows,task)
        for row in rows:
            if digest(ROOT/row['image_path'])!=row['sha256']: raise ValueError('Changed image content')
            if row['mask_path'] and digest(ROOT/row['mask_path'])!=row['mask_sha256']: raise ValueError('Changed mask content')
        active=[r for r in rows if r['split']=='train']
        labels=sorted({r['label'] for r in active})
        sample=[next(r for r in active if r['label']==label) for label in labels]
        fig,axes=plt.subplots(len(sample),3,figsize=(10,3*len(sample)),squeeze=False)
        for i,row in enumerate(sample):
            image=decode(ROOT/row['image_path']); mask=None
            if task=='brain':
                with Image.open(ROOT/row['mask_path']) as im: mask=np.array(im)
            axes[i,0].imshow(image); axes[i,0].set_title(row['image_id']+' / '+row['class'],fontsize=8)
            for j,training in enumerate([False,True],1):
                random.seed(100+i); result=transform(image,task,(256,256) if task=='brain' else (224,224),training,mask)
                axes[i,j].imshow(denormalize_torch(result['image'],task).transpose(1,2,0))
                if mask is not None:
                    overlay=result['mask'][0].numpy()
                    axes[i,j].imshow(np.ma.masked_where(overlay==0,overlay),cmap='autumn',alpha=.4,vmin=0,vmax=1)
                axes[i,j].set_title('After augmentation' if training else 'Deterministic input')
            if mask is not None: axes[i,0].imshow(np.ma.masked_where(mask==0,mask),cmap='autumn',alpha=.4,vmin=0,vmax=255)
            for ax in axes[i]: ax.axis('off')
        fig.tight_layout(); fig.savefig(out/f'{task}_preprocessing.png',dpi=140); plt.close(fig)
        checks[task]={'manifest_sha256':digest(manifest_directory(task)/f'{task}.jsonl'),'hashed_images':len(rows),'paired_masks':len(rows) if task=='brain' else 0,
                      'counts':audit['counts'],'assertions':'group/content separation, labels, all pairs and geometry passed'}
        if task=='pneumonia':
            from sklearn.ensemble import RandomForestClassifier
            from sklearn.metrics import balanced_accuracy_score,roc_auc_score
            def features(split):
                sub=[r for r in rows if r['split']==split]
                return [[r['width'],r['height'],r['width']/r['height'],int(r['mode']=='RGB'),int(r['has_exif'])] for r in sub],[r['label'] for r in sub]
            x,y=features('train'); probe=RandomForestClassifier(n_estimators=100,max_depth=6,random_state=42,n_jobs=2).fit(x,y)
            checks[task]['acquisition_probe']={}
            for split in ['val','test']:
                x,y=features(split); p=probe.predict_proba(x)[:,1]
                checks[task]['acquisition_probe'][split]={'balanced_accuracy':balanced_accuracy_score(y,p>=.5),'auroc':roc_auc_score(y,p)}
            checks[task]['acquisition_probe']['interpretation']='Source artifacts predict labels; this does not establish that CNN uses them. No crop or border removal adopted.'
        print(task,'integrity verified',flush=True)
    write_json(out/'data_integrity.json',checks)

if __name__=='__main__': main()
