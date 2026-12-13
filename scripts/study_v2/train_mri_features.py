"""Train a spatial logistic head on frozen LGG U-Net decoder activations."""
import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from train_local_features import OUT,GRID,DEVICE,fit_head
from common import checkpoint,digest,manifest,token,write_json
from data.manifests import load_data
from models.checkpoint import load_model
from mri_misses import loader,scan_scores,summary,paired
from compare_brain_context import split_partition


def spatial_features(decoder,logits):
    return torch.cat([decoder,logits],dim=1)


def test_head(model,cfg,subset,head,thresholds):
    scaler,lr=head.steps[0][1],head.steps[1][1]
    weight=lr.coef_[0]/scaler.scale_
    bias=float(lr.intercept_[0]-weight@scaler.mean_)
    w=torch.tensor(weight,device=DEVICE,dtype=torch.float32)[None,:,None,None]
    def predict(module,inputs,z):
        return torch.nn.functional.conv2d(spatial_features(inputs[0],z),w)+bias
    with model.model.segmentation_head.register_forward_hook(predict):
        return scan_scores(model,cfg,subset,DEVICE,thresholds)


def main():
    out=OUT/'brain'
    out.mkdir(exist_ok=True,parents=True)
    data=load_data('brain')
    model,cfg=load_model('brain',checkpoint('brain'),DEVICE)
    xdata,ydata=[],[]
    rng=np.random.default_rng(2026)
    activation=[]
    def capture(module,inputs,z):
        activation.append(spatial_features(inputs[0],z))
    with torch.inference_mode(),model.model.segmentation_head.register_forward_hook(capture):
        for x,y in loader(data['train'],'val',cfg):
            model(x.to(DEVICE))
            f=activation.pop().flatten(2)
            idx=torch.from_numpy(rng.integers(f.shape[2],size=(len(x),1,256)))
            xdata.append(f.gather(2,idx.to(DEVICE).expand(-1,f.shape[1],-1)).transpose(1,2).reshape(-1,f.shape[1]).cpu().numpy())
            ydata.append(y.flatten(2).gather(2,idx).reshape(-1).numpy()>0)
    features,labels=np.concatenate(xdata),np.concatenate(ydata)
    np.savez_compressed(out/'sampled-features.npz',features=features,labels=labels)
    patients=sorted({r['participant_id'] for r in data['val']['rows']})
    val=split_partition(data['val']['rows'],set(patients[::2]))
    cal=split_partition(data['val']['rows'],set(patients[1::2]))
    trials=[]
    for c in GRID:
        head=fit_head(features,labels,c)
        metrics=summary(test_head(model,cfg,val,head,[.5])[.5])
        trials.append((metrics['mean_patient_dice'],c,head))
    _,best,head=max(trials,key=lambda r:r[0])
    joblib.dump(head,out/'head.joblib')
    head=joblib.load(out/'head.joblib')
    cap=1.05*summary(scan_scores(model,cfg,cal,DEVICE,[.5])[.5])['mean_fp_per_scan']
    sweep=test_head(model,cfg,cal,head,[.1,.25,.4,.5,.6,.75,.9,.99,1.01])
    feasible=[(summary(v)['mean_patient_dice'],-summary(v)['mean_fp_per_scan'],t) for t,v in sweep.items() if summary(v)['mean_fp_per_scan']<=cap]
    threshold=max(feasible)[-1]
    write_json(out/'policy.json',dict(base=digest(checkpoint('brain')),head=digest(out/'head.joblib'),manifest=digest(manifest('brain')),
        train_pixels=len(labels),train_positive_pixels=int(labels.sum()),channels=features.shape[1],selected_C=best,
        validation=[dict(C=c,mean_patient_dice=s) for s,c,_ in trials],
        selection_patients=list(map(token,patients[::2])),calibration_patients=list(map(token,patients[1::2])),threshold=threshold,fp_cap=cap))
    baseline=scan_scores(model,cfg,data['test'],DEVICE,[.5])[.5]
    candidate=test_head(model,cfg,data['test'],head,[threshold])[threshold]
    result=dict(baseline=summary(baseline),trained=summary(candidate),paired=paired(baseline,candidate))
    write_json(out/'results.json',result)
    write_json(out/'scans.json',{k:[dict(r,patient=token(r['patient']),scan=token(r['scan'])) for r in rows]
                               for k,rows in [('baseline',baseline),('trained',candidate)]})
    print(result,flush=True)

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        main()
