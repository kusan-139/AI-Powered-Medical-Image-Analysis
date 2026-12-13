"""Fixed-policy diagnostics. These measurements never enter checkpoint selection."""
import argparse

import cv2
import numpy as np
import torch
from sklearn.metrics import f1_score

from common import ROOT,V1,checkpoint,csv_out,digest,read,run,token,write_json
from data.manifests import load_data
from evaluate_networks import skin_scores,weights
from evaluation.validated_metrics import probabilities
from finetune_networks import DEVICE,OUT,logits,partitions,subset
from heads import cached
from mri_misses import scan_scores,summary
from operating_points import chest_threshold,edge_image
from preprocessing.preprocess import decode,transform


def diagnostic(task):
    data=load_data(task)
    val,_=partitions(data,task)
    out=OUT/task
    reference=read(out/'frozen.json')
    report={}
    for arm in ('served','network','head'):
        model,cfg=weights(task,arm)
        if arm!='served':
            folder=out/arm
            policy=read(folder/'policy.json')
            assert reference[arm]==digest(folder/'policy.json') and policy['weights']==digest(folder/'weights.pt')
        if task=='brain':
            report[arm]={'validation_at_half':summary(scan_scores(model,cfg,val,DEVICE,[.5])[.5])}
            if arm=='network':
                rows=scan_scores(model,cfg,data['test'],DEVICE,[.5])[.5]
                report[arm]['historical_at_half']=summary(rows)
            continue
        y=np.array(val['labels'])
        nview=4 if task=='skin' else 1
        z=logits(task,model,val,cfg,nview)
        if arm=='served':
            temperature=cfg['calibration']['temperature']
            threshold=(read(run(task)/'checkpoints/policy.json')['thresholds']['four'] if task=='skin'
                       else read(V1/'pneumonia_policy.json')['thresholds'][0])
        else:
            temperature,threshold=policy['temperature'],policy['threshold']
        p=probabilities(z[:,0],temperature)
        if task=='skin':
            archive=cached(task,'val')
            np.testing.assert_array_equal(archive['id'],[token(r['image_path']) for r in val['rows']])
            flag=(archive['z'].argmax(1)==4)|(p.argmax(1)==4)|(skin_scores(z,temperature)>=threshold)
            report[arm]=dict(validation_macro_f1=f1_score(y,p.argmax(1),average='macro'),
                             validation_detected=int(sum(flag&(y==4))),validation_positive=int(sum(y==4)),
                             validation_false=int(sum(flag&(y!=4))),validation_negative=int(sum(y!=4)))
        else:
            empirical=chest_threshold(y,p[:,1])
            flag=p[:,1]>=threshold
            report[arm]=dict(validation_matched_specificity=float(np.mean(p[y==0,1]<empirical)),
                             validation_locked_tp=int(sum(flag&(y==1))),validation_locked_tn=int(sum(~flag&(y==0))),
                             validation_positive=int(sum(y==1)),validation_negative=int(sum(y==0)))
            if arm!='network':
                continue
            # Paired change of artificial border, measured independently of the primary comparison.
            rows=data['test']['rows']
            original=logits(task,model,subset(rows,task),cfg)[:,0]
            edge=[]
            with torch.inference_mode():
                for start in range(0,len(rows),8):
                    batch=[transform(edge_image(decode(ROOT/r['image_path']),cfg['input_size']),task,cfg['input_size'])['image']
                           for r in rows[start:start+8]]
                    edge.extend(model(torch.stack(batch).to(DEVICE)).cpu().numpy())
            a,b=(probabilities(v,temperature)[:,1] for v in (original,np.array(edge)))
            ytest=np.array([r['label'] for r in rows])
            report[arm]['historical_border']={}
            for cut in (.5,threshold):
                aa,bb=a>=cut,b>=cut
                report[arm]['historical_border'][str(cut)]=dict(flips=int(sum(aa!=bb)),
                    lost_positives=int(sum((ytest==1)&aa&~bb)),gained_positives=int(sum((ytest==1)&~aa&bb)),
                    cleared_false=int(sum((ytest==0)&aa&~bb)),added_false=int(sum((ytest==0)&~aa&bb)))
            csv_out(out/'border-stress.csv',[dict(id=token(r['image_path']),label=r['label'],original=a[j],edge=b[j])
                                             for j,r in enumerate(rows)])
    write_json(out/'diagnostics.json',report)


if __name__=='__main__':
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    parser=argparse.ArgumentParser()
    parser.add_argument('tasks',nargs='+',choices=['brain','pneumonia','skin'])
    for task in parser.parse_args().tasks:
        diagnostic(task)
