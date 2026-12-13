"""Compute paired interval tables, localize errors, and exercise external intake in a fixture."""
from collections import Counter
import tempfile
import numpy as np
from PIL import Image,ImageDraw,ImageOps
import torch
from common import *
from data.manifests import load_data
from evaluation.validated_metrics import calibration_metrics, probabilities
from operating_points import chest_threshold
from mri_misses import paired
from confirm import verify,classification
from research_manifest import external_rows


def read_rows(path):
    with path.open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))


def intervals(groups,fn):
    groups=np.asarray(groups)
    unique=np.unique(groups)
    positions=[np.flatnonzero(groups==g) for g in unique]
    rng=np.random.default_rng(2026)
    stats=np.array([fn(np.concatenate([positions[j] for j in rng.integers(len(unique),size=len(unique))])) for _ in range(300)])
    return np.quantile(stats,[.025,.975],axis=0).T.tolist()


def oct_more():
    out=run('oct')
    data=load_data('oct')
    rows=read_rows(out/'historical-candidate/predictions.csv')
    names=data['class_names']
    y=np.array([int(r['label']) for r in rows])
    np.testing.assert_array_equal(y,data['test']['labels'])
    for i,row in enumerate(data['test']['rows']):
        assert rows[i]['id']==token(row['image_id'])
    stats={}
    def matrix(arm,field):
        return np.array([[float(r[f'{arm}_{field}_{n}']) for n in names] for r in rows])
    raw=probabilities(matrix('candidate','logit'))
    p=matrix('candidate','p')
    old=matrix('archived','p')
    def values(pp,idx):
        c=calibration_metrics(y[idx],pp[idx])
        return np.array([c['ece_10_equal_width_top_label'],c['nll'],c['brier_multiclass_sum'],np.mean(pp[idx].argmax(1)==y[idx])])
    fields=['ece','nll','brier','accuracy']
    for key,other in [('candidate_minus_own_raw',raw),('candidate_minus_archived',old)]:
        def compute(idx):
            return values(p,idx)-values(other,idx)
        stats[key]=dict(zip(fields,intervals(data['test']['groups'],compute)))
    stats['candidate']=dict(zip(fields,intervals(data['test']['groups'],lambda i:values(p,i))))
    write_json(out/'calibration-intervals.json',stats)
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,scores,title in zip(axes,[raw,p],['Frozen classifier, raw','Frozen classifier, calibrated']):
        bins=calibration_metrics(y,scores)['reliability_bins']
        ax.plot([0,1],[0,1],'--',color='gray')
        used=[b for b in bins if b['count']]
        ax.plot([b['mean_probability'] for b in used],[b['accuracy'] for b in used],'o-',color='#226693')
        ax.set(xlim=(0,1),ylim=(0,1),title=title,xlabel='Mean confidence',ylabel='Observed accuracy')
    fig.savefig(out/'historical-candidate/reliability.png',dpi=140)
    plt.close(fig)
    idx={token(r['image_path']):r for r in data['val']['rows']}
    matches=read_rows(out/'matched-drusen.csv')
    selection=[r for cls in ['CNV','NORMAL'] for r in [e for e in matches if e['confusion']==cls][:3]]
    sheet=Image.new('RGB',(512,6*158),'white')
    draw=ImageDraw.Draw(sheet)
    inspection=[]
    for i,pair in enumerate(selection):
        for k,key in enumerate(['missed','matched_correct']):
            r=idx[pair[key]]
            with Image.open(ROOT/r['image_path']) as im:
                a=np.array(im.convert('L'))
                tile=ImageOps.contain(im.convert('RGB'),(256,132))
            sheet.paste(tile,(k*256,i*158))
            draw.text((k*256+2,i*158+132),f"{pair[key][:8]}  {pair['confusion'] if k==0 else 'DRUSEN'}",fill='black')
            inspection.append(dict(id=pair[key],width=r['width'],height=r['height'],std=float(a.std()),p1=float(np.percentile(a,1)),
                                   p99=float(np.percentile(a,99)),saturated_fraction=float(np.mean((a==0)|(a==255)))))
    sheet.save(out/'matched-validation.png')
    csv_out(out/'visible-contrast.csv',inspection)
    # Exercise external_rows with truly nonhistorical file bytes, then score the pinned head.
    bundle=out/'frozen.json'
    h=digest(bundle)
    spec=verify(bundle,h)
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        rr=[]
        rng=np.random.default_rng(2026)
        for i,name in enumerate(names):
            pth=folder/f'raster-{i}.png'
            Image.fromarray(rng.integers(0,256,(128,160),dtype='uint8')).save(pth)
            rr.append(dict(image_id=str(i),image_path=pth.name,participant_id=f'fixture-{i}',capture_id=f'capture-{i}',site='fixture',
                device='fixture',source='synthetic engineering',reference='fixture only',linkage_review='verified_disjoint',**{'class':name}))
        cohort=folder/'manifest.jsonl'
        cohort.write_text(''.join(json.dumps(r)+'\n' for r in rr))
        eligible=external_rows('oct',cohort)
        fixture=classification('oct',eligible,spec,read(ROOT/spec['policy']),torch.device('cuda' if torch.cuda.is_available() else 'cpu'),folder)
        assert fixture['eligible']==4 and fixture['candidate_temperature_fitted']
        try:
            verify(bundle,'0'*64)
        except ValueError:
            pass
        else:
            raise AssertionError('Wrong digest accepted')
        write_json(out/'external-fixture.json',dict(role='synthetic engineering only',accepted_rows=len(eligible),
            rejected_wrong_digest=True,loaded_head_sha256=read(ROOT/spec['policy'])['weights']['candidate'],bundle_sha256=h))


def mri_more():
    out=run('brain')
    test=load_data('brain')['test']['rows']
    names={token(r['participant_id']):r['participant_id'] for r in test}
    arms=[read(out/p/'results.json')['scans'][arm] for p,arm in [('served-replay','ordinary'),('head-replay','head')]]
    for table in arms:
        for r in table:
            r['patient']=names[r['patient']]
    v1=paired(*arms)
    assert v1==read(V1/'mri/internal_replay.json')['paired']
    write_json(out/'archived-interval-reproduction.json',v1)
    for directory in ['audit','development']:
        scans=read(out/directory/'results.json')['scans']
        rows=read_rows(out/directory/'slices.csv')
        burden=[]
        for arm,grouped in scans.items():
            for r in grouped:
                sub=[s for s in rows if s['arm']==arm and s['patient']==r['patient']]
                positive=[s for s in sub if int(s['target'])>0]
                burden.append(dict(arm=arm,patient=r['patient'],scan=r['scan'],dice=2*r['intersection']/max(1,r['denominator']),
                    empty_missed_pixels=sum(int(s['target']) for s in positive if int(s['pred'])==0),
                    misplaced_missed_pixels=sum(int(s['target']) for s in positive if int(s['pred'])>0 and int(s['overlap'])==0),
                    partial_missed_pixels=sum(int(s['target'])-int(s['overlap']) for s in positive if int(s['overlap'])>0),
                    small_target_slices=sum(1 for s in positive if int(s['target'])<100),false_positive_pixels=r['fp']))
        csv_out(out/directory/'patient-errors.csv',burden)
    endpoint={}
    table=read(out/'development/results.json')['scans']
    for name in ('threshold','candidate'):
        a,b=table['ordinary'],table[name]
        assert [(r['patient'],r['scan']) for r in a]==[(r['patient'],r['scan']) for r in b]
        dice=lambda table:np.array([2*r['intersection']/r['denominator'] for r in table])
        da,db=dice(a),dice(b)
        deltafp=np.array([v['fp']-r['fp'] for r,v in zip(a,b)])
        stats=intervals([r['patient'] for r in a],lambda i:[np.mean(db[i]-da[i]),np.quantile(db[i],.1)-np.quantile(da[i],.1),np.mean(deltafp[i])])
        endpoint[name]=dict(zip(['mean_dice','p10_dice','mean_fp_pixels'],stats))
    write_json(out/'development/paired-intervals.json',endpoint)


def chest_more():
    out=run('pneumonia')
    data=load_data('pneumonia')
    d=np.load(out/'val.npz')
    zz={'archived':d['z']}
    for k in ('control','candidate'):
        ck=torch.load(out/'checkpoints'/k/'best.pt',weights_only=True)
        zz[k]=torch.nn.functional.linear(torch.from_numpy(d['features']),ck['weight'],ck['bias']).numpy()
    flags={}
    for k,z in zz.items():
        p=probabilities(z)[:,1]
        flags[k]=p>=chest_threshold(d['y'],p)
    g=np.array(data['val']['groups'])
    n=d['y']==0
    stats={}
    for k in ['control','archived']:
        delta=(flags[k].astype(int)-flags['candidate'].astype(int))[n]
        stats[k]=dict(paired_interval=intervals(g[n],lambda i:delta[i].mean()),normals=int(n.sum()),
                      cleared=int(sum(n&flags[k]&~flags['candidate'])),new_false=int(sum(n&~flags[k]&flags['candidate'])))
    write_json(out/'matched-validation-intervals.json',stats)


if __name__=='__main__':
    import matplotlib
    matplotlib.use('Agg')
    torch.set_num_threads(2)
    chest_more()
    mri_more()
    oct_more()
