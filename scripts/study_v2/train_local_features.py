"""Fit offline regularized heads to fixed features of the three local models."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, confusion_matrix, accuracy_score, roc_auc_score, average_precision_score
from threadpoolctl import threadpool_limits
from common import ROOT, checkpoint, digest, manifest, token, write_json, read, csv_out, V1
from heads import cached
from data.manifests import load_data
from models.checkpoint import load_model
from preprocessing.preprocess import decode, transform
from evaluation.validated_metrics import probabilities
from operating_points import index_lesions, chest_threshold
from improve_melanoma_review import sweep
from audit_melanoma_review import choose_threshold

OUT=ROOT/'outputs/local-feature-training/20261211'
GRID=(.001,.01,.1,1.)
DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def fit_head(x,y,c):
    head=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=1000,random_state=2026))
    head.fit(x,y)
    return head


@torch.inference_mode()
def skin_features(rows,model,cfg):
    def prepare(r):
        return transform(decode(ROOT/r['image_path']),'skin',cfg['input_size'])['image']
    features,logits=[],[]
    with ThreadPoolExecutor(4) as pool:
        for i in range(0,len(rows),8):
            x=torch.stack(list(pool.map(prepare,rows[i:i+8]))).to(DEVICE)
            f=model.classifier[:-1](model.backbone(x))
            features.append(f.cpu().numpy())
            logits.append(model.classifier[-1](f).cpu().numpy())
    return dict(features=np.concatenate(features),z=np.concatenate(logits),y=np.array([r['label'] for r in rows]),
                id=np.array([token(r['image_path']) for r in rows]))


def classifier(task):
    out=OUT/task
    out.mkdir(parents=True,exist_ok=True)
    data=load_data(task)
    model,cfg=load_model(task,checkpoint(task),DEVICE)
    def split(name):
        if task=='pneumonia':
            return cached(task,name)
        rows=index_lesions(data[name]['rows'])
        d=skin_features(rows,model,cfg)
        np.savez(out/(name+'.npz'),**d)
        return d
    train,val=split('train'),split('val')
    trial=[]
    for c in GRID:
        head=fit_head(train['features'],train['y'],c)
        p=head.predict_proba(val['features'])
        if task=='skin':
            score=f1_score(val['y'],p.argmax(1),average='macro')
        else:
            score=np.mean(p[val['y']==0,1]<chest_threshold(val['y'],p[:,1]))
        trial.append(float(score))
    best=GRID[np.argmax(trial)]
    head=fit_head(train['features'],train['y'],best)
    joblib.dump(head,out/'head.joblib')
    head=joblib.load(out/'head.joblib')
    cal=split('calibration')
    target=4 if task=='skin' else 1
    cp=head.predict_proba(cal['features'])
    if task=='skin':
        ordinary=cal['z'].argmax(1)
        calls=np.where(cp.argmax(1)==target,target,ordinary)
        threshold=choose_threshold(sweep(cal['y'],calls,cp[:,target],target),10)['threshold']
    else:
        threshold=chest_threshold(cal['y'],cp[:,target])
    policy=dict(grid=GRID,validation_scores=trial,selected_C=best,threshold=threshold,classes=cfg['class_names'],
                base=digest(checkpoint(task)),manifest=digest(manifest(task)),head=digest(out/'head.joblib'),
                train=len(train['y']),validation=len(val['y']),calibration=len(cal['y']))
    write_json(out/'policy.json',policy)
    test=split('test')
    p=head.predict_proba(test['features'])
    y=test['y']
    base=probabilities(test['z'],cfg['calibration']['temperature'])
    results={}
    calls_by_arm={}
    for name,prob in [('baseline',base),('trained',p)]:
        pred=prob.argmax(1)
        if task=='skin':
            flag=(base.argmax(1)==target)
            if name=='trained':
                flag=flag|(pred==target)|(prob[:,target]>=threshold)
        else:
            t=read(V1/'pneumonia_policy.json')['thresholds'][0] if name=='baseline' else threshold
            flag=prob[:,target]>=t
        tn,fp,fn,tp=confusion_matrix(y==target,flag,labels=[False,True]).ravel().tolist()
        results[name]=dict(accuracy=accuracy_score(y,pred),macro_f1=f1_score(y,pred,average='macro'),
            confusion=confusion_matrix(y,pred).tolist(),target_auc=roc_auc_score(y==target,prob[:,target]),
            target_average_precision=average_precision_score(y==target,prob[:,target]),tp=tp,fn=fn,tn=tn,fp=fp,
            sensitivity=tp/(tp+fn),specificity=tn/(tn+fp),precision=tp/(tp+fp),flags=int(flag.sum()),n=len(y))
        calls_by_arm[name]=flag
    csv_out(out/'paired.csv',(dict(id=id,label=int(label),baseline=int(calls_by_arm['baseline'][i]),
        trained=int(calls_by_arm['trained'][i]),score=p[i,target],trained_class=int(p[i].argmax()),base_class=int(base[i].argmax())) for i,(id,label) in enumerate(zip(test['id'],y))))
    write_json(out/'results.json',results)
    print(task,results,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('task',choices=['pneumonia','skin'])
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        classifier(parser.parse_args().task)
