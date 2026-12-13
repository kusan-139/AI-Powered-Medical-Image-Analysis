"""Check physical source files and masks against the immutable active manifests."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
from common import *
from data.manifests import inspect_image,load_manifest


def check(row):
    path=ROOT/row['image_path']
    try:
        facts=inspect_image(path)
        wrong=[k for k in facts if facts[k]!=row[k]]
        if row.get('mask_path'):
            mask=ROOT/row['mask_path']
            if digest(mask)!=row['mask_sha256'] or mask!=path.with_name(path.stem+'_mask.tif'):
                wrong.append('mask fingerprint/pair')
            with Image.open(mask) as im:
                m=np.asarray(im)
            if m.shape!=(row['height'],row['width']) or not set(np.unique(m))<={0,1,255}:
                wrong.append('binary mask geometry')
        return wrong
    except (ValueError,OSError) as error:
        return [type(error).__name__]


if __name__=='__main__':
    for task in TASKS:
        rows,_=load_manifest(task)
        errors=[]
        verified=Counter()
        with ThreadPoolExecutor(max_workers=6) as pool:
            for r,problem in zip(rows,pool.map(check,rows,buffersize=48)):
                if problem:
                    errors.append(dict(id=token(r['image_path']),split=r['split'],fields=problem))
                else:
                    verified[r['split']]+=1
        write_json(run(task)/'source-integrity.json',dict(verified=verified,discrepancies=errors,
            checked='file bytes, decoded RGB, dHash, mode, EXIF presence, dimensions and paired mask bytes/geometry'))
        print(task,verified,len(errors),flush=True)
