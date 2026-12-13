"""Replay ordered MRI volumes, retaining slice, component and scan measurements."""
import argparse
from collections import defaultdict
from PIL import Image, ImageDraw
import numpy as np
import torch
from common import *
from mri_misses import GRID, targets3d, measure, summary, paired, restore, scan_scores, select, loader
from compare_brain_context import development_fold, split_partition, slice_key
from audit_brain_thresholds import collect_masks
from data.manifests import load_data
from models.checkpoint import load_model
from evaluation.validated_metrics import bootstrap_groups


def volumes(model,cfg,rows,device):
    grouped=defaultdict(list)
    for row in rows:
        scan,index=(row['scan_id'],row['slice_index']) if 'scan_id' in row else slice_key(row['image_path'])
        grouped[row['participant_id'],str(scan)].append((index,row))
    for (patient,scan),numbered in grouped.items():
        numbered.sort(key=lambda item:item[0])
        numbers=np.array([n for n,r in numbered])
        assert np.all(np.diff(numbers)>0)
        records=[r for n,r in numbered]
        subset=dict(images=[str(ROOT/r['image_path']) for r in records],masks=[str(ROOT/r['mask_path']) for r in records])
        p,y=collect_masks(model,loader(subset,'val',cfg),device)
        yield token(patient),token(scan),numbers,records,p,y


def smooth(p,n):
    # Replicate the center at a gap or boundary. Both neighbors use the original map.
    a=p.copy()
    b=p.copy()
    i=np.flatnonzero(np.diff(n)==1)
    a[i+1]=p[i]
    b[i]=p[i+1]
    return .25*a+.50*p+.25*b


def evaluate(vols,arms,out=None,overlays=False):
    table={name:[] for name in arms}
    slices,lesions,representatives=[],[],[]
    for patient,scan,n,rows,p,y in vols:
        ids,sizes=targets3d(y,n)
        maps={'ordinary':p}
        if any(method=='smooth' for method,t in arms.values()):
            maps['smooth']=smooth(p,n)
        for name,(method,t) in arms.items():
            pred=maps[method]>=t
            m=measure(pred,y,ids,sizes)
            table[name].append(dict(patient=patient,scan=scan,**m))
            if out is None:
                continue
            for j,r in enumerate(rows):
                slices.append(dict(arm=name,patient=patient,scan=scan,id=token(r['image_path']),index=int(n[j]),
                    gap_before=int(n[j]-n[j-1]-1) if j else 0,target=int(y[j].sum()),pred=int(pred[j].sum()),
                    overlap=int((y[j]&pred[j]).sum()),fp=int((pred[j]&~y[j]).sum()),peak=float(maps[method][j].max())))
            hit=np.bincount(ids[pred],minlength=len(sizes)+1)
            lesions.extend(dict(arm=name,patient=patient,scan=scan,component=i+1,size=int(size),
                small=bool(size<100),overlap=int(hit[i+1])) for i,size in enumerate(sizes))
            if overlays and name=='ordinary' and y.any():
                j=int(np.argmax((y & ~pred).sum((1,2))))
                with Image.open(ROOT/rows[j]['image_path']) as source:
                    image=np.array(source.convert('RGB').resize((256,256))).astype(float)
                image[y[j]]=.6*image[y[j]]+.4*np.array([0,255,0])
                image[pred[j]]=.6*image[pred[j]]+.4*np.array([255,0,0])
                representatives.append((2*m['intersection']/max(m['denominator'],1),patient,scan,int(n[j]),Image.fromarray(image.astype('uint8')),int(y.sum())))
    if out:
        out.mkdir(parents=True,exist_ok=True)
        csv_out(out/'slices.csv',slices)
        csv_out(out/'components.csv',lesions)
        if overlays and representatives:
            ranked=sorted(representatives)
            typical=ranked[len(ranked)//2:]
            sheet=Image.new('RGB',(512,3*284),'white')
            draw=ImageDraw.Draw(sheet)
            for i,item in enumerate(ranked[:3]):
                match=min(typical,key=lambda other:abs(other[-1]-item[-1]))
                for k,(dice,patient,scan,index,img,area) in enumerate((item,match)):
                    sheet.paste(img,(256*k,284*i))
                    draw.text((256*k+2,284*i+258),f'{patient[:8]}  slice {index}  Dice {dice:.3f}',fill='black')
            sheet.save(out/'audit.png')
        write_json(out/'results.json',dict(scans=table,summaries={k:summary(v) for k,v in table.items()},
            paired={k:paired(next(iter(table.values())),v) for k,v in table.items()}))
    return table


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['audit','fit','historical'])
    phase=parser.parse_args().phase
    data=load_data('brain')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(3)
    out=run('brain')
    source=ROOT/'models/runs/mri-context/fold-1/center/best.pt'
    model,cfg=restore(source,device)
    fold,outer=development_fold(data,1)
    assert cfg['manifest_sha256']==fold['manifest_sha256']
    if phase=='audit':
        evaluate(volumes(model,cfg,fold['val']['rows'],device),{'ordinary':('ordinary',.5)},out/'audit',True)
        return
    if phase=='historical':
        served,config=load_model('brain',checkpoint('brain'),device,require_published=True)
        rows=data['test']['rows']
        a=evaluate(volumes(served,config,rows,device),{'ordinary':('ordinary',.5)},out/'served-replay')['ordinary']
        policy=read(V1/'mri/fold_1_policy.json')
        head=V1/'mri/fold_1_head.pt'
        assert (digest(source),digest(head))==(policy['source_sha256'],policy['head_sha256'])
        model.model.segmentation_head.load_state_dict(torch.load(head,weights_only=True))
        b=evaluate(volumes(model,cfg,rows,device),{'head':('ordinary',policy['head_threshold'])},out/'head-replay')['head']
        old=read(V1/'mri/internal_replay.json')
        for key,table in [('baseline',a),('candidate',b)]:
            for metric,value in summary(table).items():
                np.testing.assert_allclose(value,old[key][metric],rtol=0,atol=1e-12)
        write_json(out/'historical.json',dict(baseline=summary(a),head=summary(b),paired=paired(a,b)))
        return
    patients=sorted(set(outer['groups']))
    cal=split_partition(outer['rows'],set(patients[::3]))
    held=split_partition(outer['rows'],set(patients)-set(cal['groups']))
    grids={f'{m}_{t}':(m,t) for m in ('ordinary','smooth') for t in GRID}
    table=evaluate(volumes(model,cfg,cal['rows'],device),grids)
    cap=1.05*summary(table['ordinary_0.5'])['mean_fp_per_scan']
    arms={'ordinary':('ordinary',.5)}
    for name,m in [('threshold','ordinary'),('candidate','smooth')]:
        selected=select({t:table[f'{m}_{t}'] for t in GRID},cap)
        arms[name]=(m,selected)
    write_json(out/'calibration.json',dict(ids=sorted({token(g) for g in cal['groups']}),
        grid={k:summary(v) for k,v in table.items()},cap=cap))
    policy=dict(base=str(source.relative_to(ROOT)),sha256=digest(source),arms=arms,protocol=digest(out/'protocol.md'),
                calibration=digest(out/'calibration.json'))
    write_json(out/'checkpoints/policy.json',policy)
    test=evaluate(volumes(model,cfg,held['rows'],device),arms,out/'development')
    for k,values in test.items():
        print(k,summary(values),flush=True)

if __name__=='__main__':
    main()
