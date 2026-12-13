"""Check served artifacts through normal CLI/Flask entry points with outputs in temporary storage."""
from contextlib import chdir
import base64
from io import BytesIO
import os
import re
import shutil
import subprocess
import tempfile
from unittest.mock import patch
from PIL import Image
import numpy as np
import torch
from common import *
from dashboard.app import create_app
from data.manifests import load_data
from data.datasets import create_dataloaders
from evaluation import oct_release
from evaluation.validated_metrics import probabilities, classifier_metrics
from inference.predictor import Predictor
from models.checkpoint import load_model


def cli(task,path,cwd,fixture=False):
    args=[sys.executable,str(ROOT/'main.py'),'--mode','predict','--task',task,'--image',str(path)]
    if fixture:
        # A child process with only the publication root redirected to the fixture.
        code="import sys,runpy;from pathlib import Path;sys.path.insert(0,sys.argv[1]);from evaluation import oct_release;oct_release.ROOT=Path.cwd();sys.argv=sys.argv[2:];runpy.run_path(sys.argv[0],run_name='__main__')"
        args=[sys.executable,'-c',code,str(ROOT/'src'),*args[1:]]
    r=subprocess.run(args,cwd=cwd,env={**os.environ,'PYTHONIOENCODING':'utf8'},capture_output=True,text=True,encoding='utf8')
    return r.returncode,r.stdout+r.stderr


def entry(task,path,root,client,fixture=False):
    code,output=cli(task,path,root,fixture)
    reply=client.post('/api/predict',data={'task':task,'file':(BytesIO(path.read_bytes()),path.name)})
    report=client.get('/api/evaluate/'+task)
    available=client.get('/api/models').get_json()[task]['trained']
    result=dict(cli_exit=code,prediction_status=reply.status_code,evaluation_status=report.status_code,available=available)
    if task=='oct' and not fixture:
        assert (code!=0,reply.status_code,report.status_code,available)==(True,503,404,False)
        return result
    assert (code,reply.status_code,report.status_code,available)==(0,200,200,True),(output,reply.get_json())
    payload=reply.get_json()
    if task=='brain':
        with Image.open(root/'outputs/predictions'/f'{path.stem}_mask.png') as a, Image.open(BytesIO(base64.b64decode(payload['mask_b64']))) as b:
            np.testing.assert_array_equal(a,b)
            result['mask_pixels']=int(np.count_nonzero(a))
    else:
        cls=re.search(r'^\s*Class\s*:\s*(\w+)\s*$',output,re.MULTILINE)[1]
        assert cls==payload['class']
        result['display']=cls
    return result


def approved_fixture(root,path):
    modeldir=root/'models/saved'
    ck=modeldir/'oct_best.pt'
    shutil.copyfile(checkpoint('oct'),ck)
    names=['CNV','DME','DRUSEN','NORMAL']
    m=classifier_metrics(np.arange(4),.96*np.eye(4)+.01,names)
    for v in m['per_class'].values():
        v['recall_interval']=dict(lower=1,upper=1,groups=1)
    report=dict(**m,task='oct',pipeline_version='repair-v3',manifest_sha256=digest(manifest('oct')),checkpoint_sha256=digest(ck),
        row_normalized_confusion_matrix=np.eye(4).tolist(),training_status=dict(status='validation early stopping'),raw={'calibration':m['calibration']},
        engineering_fixture=True)
    staged=root/'fixture.json'
    write_json(staged,report)
    h=digest(staged)
    target=root/'outputs/reports'/f'oct_eval_{h}.json'
    target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(staged,target)
    write_json(modeldir/'oct_model.json',dict(pipeline_version='repair-v3',checkpoint_sha256=digest(ck),
        manifest_sha256=digest(manifest('oct')),report_sha256=h,review_decision='approved',backbone='efficientnet_b0'))
    with patch.object(oct_release,'ROOT',root),patch('dashboard.app.MODEL_DIR',modeldir):
        return entry('oct',path,root,create_app().test_client(),True)


def main():
    torch.set_num_threads(3)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    client=create_app().test_client()
    with tempfile.TemporaryDirectory() as tmp,chdir(tmp):
        root=Path(tmp)
        shutil.copytree(ROOT/'models/saved',root/'models/saved')
        for task in TASKS:
            data=load_data(task)
            cases=read(run(task)/'parity.json')
            path=ROOT/data['test']['rows'][cases[0]['row']]['image_path']
            result=entry(task,path,root,client)
            write_json(run(task)/'entry-points.json',result)
            if task=='oct':
                write_json(run(task)/'approved-fixture.json',approved_fixture(root,path))
            if task=='brain':
                continue
            model,cfg=load_model(task,checkpoint(task),device)
            ds=create_dataloaders(task,{'test':data['test']},img_size=cfg['input_size'])['test'].dataset
            archived=np.load(archive(task)/'test_predictions.npz')
            rows=[]
            for c in cases:
                i=c['row']
                start=i//16*16
                batch=torch.stack([ds[j][0] for j in range(start,min(start+16,len(ds)))]).to(device)
                with torch.inference_mode():
                    single=model(batch[i-start:i-start+1]).cpu().numpy()
                    z=model(batch).cpu().numpy()[i-start:i-start+1]
                p=probabilities(z,cfg['calibration']['temperature'])[0]
                px=probabilities(single,cfg['calibration']['temperature'])[0]
                saved=archived['calibrated_probabilities'][i]
                rows.append(dict(id=c['id'],batch16_archive_error=float(abs(p-saved).max()),single_archive_error=float(abs(px-saved).max()),
                                 model_batch_single_logit_delta=float(abs(single-z).max()),class_agrees=p.argmax().item()==saved.argmax().item(),
                                 batch_within_tolerance=bool(np.allclose(p,saved,atol=1e-5,rtol=1e-4))))
            write_json(run(task)/'batch-parity.json',rows)
            print(task,result,flush=True)

if __name__=='__main__':
    main()
