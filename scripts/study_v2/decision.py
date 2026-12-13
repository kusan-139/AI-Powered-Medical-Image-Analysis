"""Write the joint decision table from completed task artifacts without refitting."""
import shutil
import numpy as np
from common import *
from data.manifests import load_data
from operating_points import index_lesions
from classification import skin_arms


def pct(x):
    return f'{100*x:.2f}%'


def points(x):
    return f'{100*x:+.2f} pp'


def interval(v,scale=100):
    if isinstance(v,dict):
        v=[v['lower'],v['upper']]
    return ' to '.join(f'{x*scale:.2f}' for x in v)


def reports():
    table=[]
    def add(task,criterion,cohort,base,cand,diff,ci,required,outcome,artifact):
        path=run(task)/artifact
        assert path.exists(),path
        table.append([task,criterion,cohort,base,cand,diff,ci,required,outcome,f'[{artifact}]({path.relative_to(STUDY).as_posix()})'])
    t='pneumonia'
    cp=read(run(t)/'test-replay.json')
    dev=read(run(t)/'development.json')
    add(t,'Pixel-preserving border stress at 0.50','historical replay, 621 images','65 FP, 1 FN','18 FP, 59 FN','117 flips','paired census','reproduce both directions and both classes','passed','test-replay.csv')
    diff=cp['matched']['specificity']['paired_difference']
    add(t,'Historical edge control, matched specificity','historical replay, 234 normals','174/234','133/234',points(diff['value']),interval(diff)+' pp','increase specificity','failed — 41 fewer normals cleared','test-replay.json')
    add(t,'Development specificity at matched sensitivity','validation, 162 normals','160/162 served and control','160/162','0 pp','0 to 0 pp','strictly exceed both','failed — identical normal decisions','matched-validation-intervals.json')
    add(t,'Calibration-locked sensitivity, ordinary rasters','validation, 461 positives','444/461','444/461','0 pp','identical calls','98% target','failed — both achieved 96.31% on validation','development.json')
    add(t,'98% sensitivity','independent pediatric cohort','—','—','—','no independent patients','≥98%','unmeasurable — no fresh cohort','frozen.json')
    add(t,'Specificity and site flag burden','independent, both outcomes per site','—','—','—','site/protocol missing from replay','above paired served specificity','unmeasurable — no linked site cohort','linkage.json')

    t='skin'
    sv,st=[read(run(t)/(s+'-metrics.json')) for s in ('val','test')]
    timing=read(run(t)/'latency.json')['statistics']
    add(t,'v1.1 representative and queue reproduction','669 calibration groups, 1,117 test lesions','95 ordinary reviews','138 score, 159 eight-view','+43, +64','same 375 secondary test views excluded','unique reviews; preserve all ordinary calls','passed','test-queues.csv')
    add(t,'Retain eight-view incremental detections','validation, 63 melanomas','15 additional with eight','13 additional with four','−2 melanomas','paired observed counts','≥80% retained','passed','val-metrics.json')
    add(t,'False reviews at selected threshold','validation, 697 non-melanomas','32/697 ordinary','58/697 four-view','+26','paired observed counts','≤10 per 100','passed','val-metrics.json')
    for k in ('p50','p95'):
        a,b=timing['eight'][k],timing['four'][k]
        add(t,'Single-lesion latency '+k,'30 warm paired lesions on RTX 5060',f'{a:.1f} ms',f'{b:.1f} ms',f'{b-a:+.1f} ms','30 individual timings saved','lower than eight views','passed','latency.json')
    arm=st['four']
    add(t,'Melanoma recovery','historical replay, 92 melanomas','60/92','77/92','+17; +18.48 pp',interval(arm['sensitivity']['paired_difference'])+' pp','more than ordinary','passed','test-metrics.json')
    sp=arm['specificity']['policy']
    add(t,'False-review budget','historical replay, 1,025 non-melanomas','35/1,025','88/1,025','+53','candidate '+interval([1-sp['upper'],1-sp['lower']])+' per 100','≤10 total false reviews per 100','passed','test-metrics.json')
    add(t,'Flag burden','historical replay, 1,117 lesions','95 reviews; 8.50/100','165 reviews; 14.77/100','+70; 4.12 per added melanoma','paired census','include ordinary calls and secondary-view exclusions','passed','test-queues.csv')
    for criterion,required in [('Clinic melanoma recovery','more than ordinary'),('Clinic false-review budget','≤10 per 100 non-melanomas'),('Consecutive clinic workload','report observed reviews per 100')]:
        add(t,criterion,'independent consecutive clinic lesions','—','—','—','no patients enrolled',required,'unmeasurable — no independent clinic cohort','frozen.json')

    t='brain'
    m=read(run(t)/'development/results.json')
    a,b=m['summaries']['ordinary'],m['summaries']['candidate']
    add(t,'Archived component/slice/patient replay','historical replay, 17 positive scans','0/19 missed; 8/192 empty','prior head 0/19; 8/192','0, 0','v1 paired intervals reproduced','reconstruct exact mask-derived counts','passed','historical.json')
    add(t,'Complete component misses','development, 22 components','0/22','1/22','+1','0 to 0.15 misses/scan','strict reduction','failed — introduced a miss; no baseline miss to recover','development/components.csv')
    add(t,'Small component misses','development, 20 scans','0/0','0/0','—','no small reference component','no increase','unmeasurable — no qualifying small component','development/components.csv')
    ci=read(run(t)/'development/paired-intervals.json')['candidate']
    add(t,'Mean FP pixels per scan','development, 20 patients',f"{a['mean_fp_per_scan']:.2f}",f"{b['mean_fp_per_scan']:.2f}",'−3446.30',interval(ci['mean_fp_pixels'],1)+' pixels','≤105% of center','passed','development/results.json')
    add(t,'New p10 patient Dice safeguard','development, 20 patients',pct(a['p10_patient_dice']),pct(b['p10_patient_dice']),points(b['p10_patient_dice']-a['p10_patient_dice']),interval(ci['p10_dice'])+' pp','at least center p10 Dice','failed — lower tail worsened','development/paired-intervals.json')
    add(t,'Empty positive slices','development, 219 positive slices','2/219','37/219','+35','+1.50 to +2.00 per scan','reduce misses','failed — more empty positives','development/slices.csv')
    for criterion,required in [('Complete lesions','fewer misses'),('Small lesions','no more misses'),('False-positive pixels','≤105% of paired baseline'),('Patient lower tail','no lower p10'),('False-positive scans','estimate on genuinely negative scans')]:
        add(t,criterion,'independent complete MRI scans','—','—','—','no independent scans',required,'unmeasurable — missing independent scans including negatives','frozen.json')

    t='oct'
    dev=read(run(t)/'development.json')
    r=read(run(t)/'historical-candidate/result.json')['results']
    c=r['candidate']
    a=r['archived']
    ci=read(run(t)/'calibration-intervals.json')
    add(t,'Early stopping, selected by validation macro F1','77,259 training, 11,119 validation','control epoch 1 of 13','candidate epoch 5 of 13','same patience rule','one matched seed','validation early stopping','passed','checkpoints/candidate/history.json')
    add(t,'Development DRUSEN recovery','validation, 793 DRUSEN','650/793','655/793','+5, 15 corrected and 10 regressed',interval(dev['paired']['DRUSEN']['interval'])+' pp','strictly greater than control; all recalls ≥0.80','passed','development.json')
    add(t,'Four-class support','historical replay, 975 scans','247/247/231/250','247/247/231/250','0','612 filename/exact groups','all four positive','passed','historical-candidate/result.json')
    for i,name in enumerate(('CNV','DME','DRUSEN','NORMAL')):
        n=c['per_class'][name]['support']
        aa=a['confusion_matrix'][i][i]
        bb=c['confusion_matrix'][i][i]
        d=r['paired'][name]['sensitivity']['paired_difference']
        add(t,name+' recall',f'historical replay, {n} reference images',f'{aa}/{n}',f'{bb}/{n}',f'{bb-aa:+d}, '+points(d['value']),
            interval(d)+' pp','≥0.80','passed' if bb/n>=.8 else 'failed — recall '+pct(bb/n),'historical-candidate/result.json')
    for key,short,req in [('ece_10_equal_width_top_label','ece','≤0.05'),('nll','nll','≤ own raw'),('brier_multiclass_sum','brier','≤ own raw')]:
        raw,cal=c['raw'][key],c['calibration'][key]
        good=cal<=.05 if short=='ece' else cal<=raw
        add(t,'Candidate '+short.upper(),'historical replay, 975 images',f'{raw:.6f} raw',f'{cal:.6f} calibrated',f'{cal-raw:+.6f}',
            interval(ci['candidate_minus_own_raw'][short],1),req,'passed' if good else 'failed — exceeds ceiling','historical-candidate/result.json')
    add(t,'Temperature leaves decisions invariant','historical replay, 975 rows','raw argmax','calibrated argmax','0 changes','exact row check','identical every row','passed','historical-candidate/predictions.csv')
    add(t,'Withheld behavior','eligible provider raster','CLI / Flask / report / availability','1 / 503 / 404 / false','as specified','real application entry points','all four states','passed','entry-points.json')
    for k,v in [('Support','each class represented'),('CNV recall','≥0.80'),('DME recall','≥0.80'),('DRUSEN recall','≥0.80'),('NORMAL recall','≥0.80'),
                ('Calibrated ECE','≤0.05'),('Calibrated NLL','≤ own raw'),('Calibrated Brier','≤ own raw')]:
        add(t,k,'independent OCT captures','—','—','—','no fresh captures',v,'unmeasurable — no untouched OCT cohort','frozen.json')

    header=['Task','Criterion','Cohort','Baseline','Candidate','Paired difference','Uncertainty','Required value','Observed outcome','Artifact']
    lines=['# Four independent research decisions','',
           'Only the four-rotation dermoscopy policy advances to independent data collection. Chest border variation, MRI probability averaging and the OCT sampling change are rejected for the stated objectives. All candidate weights and rules stay offline.','',
           'Each percentage-point interval uses paired cluster resampling with 300 draws and seed 2026. Exact engineering checks and counts have their own denominators. Independent rows have no enrolled observations. The OCT calibration rows compare the frozen candidate to its own raw probabilities.','',
           '| '+' | '.join(header)+' |','| '+' | '.join(['---']*len(header))+' |']
    lines+=['| '+' | '.join(row)+' |' for row in table]
    lines+=['','The four run records include commands, hashes, measurements, limitations and confirmation status. Recruitment definitions and sample-size assumptions are in [cohort intake](COHORT_INTAKE.md).','']
    for task in TASKS:
        link=(run(task)/'RUN.md').relative_to(STUDY).as_posix()
        lines.append(f'- [{task} run record]({link})')
    (STUDY/'DECISIONS.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


def skin_cal_ledger():
    data=load_data('skin')
    rows=data['calibration']['rows']
    selected={r['image_id'] for r in index_lesions(rows)}
    csv_out(run('skin')/'calibration-selection.csv',(dict(id=token(r['image_path']),cluster=token(r['group_id']),
              included=r['image_id'] in selected,reason='' if r['image_id'] in selected else 'secondary verified group view') for r in rows))
    d=np.load(run('skin')/'val.npz')
    ordinary=d['z'].argmax(1)
    thresholds=read(run('skin')/'checkpoints/policy.json')['thresholds']
    flag=d['alt'].mean(1)>=thresholds['eight']
    inspect=[]
    for label,mask in [('recovered melanoma',(d['y']==4)&(ordinary!=4)&flag),('persistent miss',(d['y']==4)&(ordinary!=4)&~flag),
            ('new false review',(d['y']!=4)&(ordinary!=4)&flag)]:
        for j in range(8):
            inspect.append(dict(stratum=label,view=j,lesions=int(mask.sum()),mean=float(d['alt'][mask,j].mean()),median=float(np.median(d['alt'][mask,j]))))
    csv_out(run('skin')/'validation-view-errors.csv',inspect)


if __name__=='__main__':
    skin_cal_ledger()
    reports()
