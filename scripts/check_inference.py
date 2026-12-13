"""End-to-end model/API and challenge checks after repaired artifacts are published."""
from pathlib import Path
from io import BytesIO
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from PIL import Image
import torch
from data.manifests import load_data,write_json
from preprocessing.preprocess import decode
from inference.predictor import Predictor
from dashboard.app import create_app

def main():
    app=create_app(); client=app.test_client(); result={}
    for task in ['pneumonia','skin','brain']:
        data=load_data(task); predictor=Predictor(task)
        image=decode(data['test']['images'][0]); original=predictor.predict_image(image)
        cases={f'blank_{value}':np.full((256,256,3),value,np.uint8) for value in [0,128,255]}
        cases['severely_low_contrast']=np.clip(128+(image.astype(float)-128)*.005,0,255).astype(np.uint8)
        cases['pixelated']=np.array(Image.fromarray(image).resize((4,4)).resize((256,256)))
        other='skin' if task!='skin' else 'pneumonia'
        cases['wrong_modality_'+other]=decode(load_data(other)['test']['images'][0])
        outcomes={}
        for name,array in cases.items():
            try:
                prediction=predictor.predict_image(array)
                outcomes[name]={'abstained':False,'model_score':prediction.get('confidence'),'foreground_fraction':prediction.get('foreground_fraction')}
            except ValueError as error: outcomes[name]={'abstained':True,'reason':str(error)}
        for name,outcome in outcomes.items():
            if name.startswith('blank') or name=='severely_low_contrast': assert outcome['abstained'],(task,name)
        # Sequential dataset and API must use the identical tensor contract.
        from data.datasets import create_dataloaders
        loader=create_dataloaders(task,data,batch_size=1,img_size=predictor.img_size)['test']
        tensor=next(iter(loader))[0].to(predictor.device)
        torch.testing.assert_close(tensor,predictor._preprocess(image),rtol=0,atol=0)
        image_path=Path(data['test']['images'][0])
        response=client.post('/api/predict',data={'task':task,'file':(BytesIO(image_path.read_bytes()),image_path.name)},content_type='multipart/form-data')
        assert response.status_code==200,response.get_json()
        body=response.get_json()
        assert ('mask_b64' if task=='brain' else 'gradcam_b64') in body
        assert body['mask_b64' if task=='brain' else 'gradcam_b64']
        if task!='brain': assert abs(body['confidence']-original['confidence'])<1e-12
        corrupt=client.post('/api/predict',data={'task':task,'file':(BytesIO(b'not an image'),'invalid.jpg')},content_type='multipart/form-data')
        assert corrupt.status_code==400
        evaluation=client.get('/api/evaluate/'+task); assert evaluation.status_code==200
        history=client.get('/api/history/'+task); assert history.status_code==200,history.get_json()
        assert client.get('/api/models').get_json()[task]['trained']
        blank=BytesIO(); Image.fromarray(np.zeros((64,64,3),np.uint8)).save(blank,format='PNG'); blank.seek(0)
        invalid=client.post('/api/predict',data={'task':task,'file':(blank,'blank.png')},content_type='multipart/form-data')
        assert invalid.status_code==400
        result[task]={'normal_inference':'passed','tensor_identity':'exact','api_status':response.status_code,'explanation_rendered':True,
                      'corrupt_upload_status':corrupt.status_code,'challenges':outcomes,
                      'limitation':'Heuristic quality checks do not establish general wrong-modality or OOD detection.'}
        print(task,'inference/API checks passed',flush=True)
    write_json(ROOT/'outputs/repair-v3-verification/inference_checks.json',result)

if __name__=='__main__': main()
