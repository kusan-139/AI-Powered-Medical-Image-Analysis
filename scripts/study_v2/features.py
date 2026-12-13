"""Cache fixed evaluation features and per-view outputs without changing a model or archived run."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import cv2
import numpy as np
import torch
from common import *
from data.manifests import load_data
from models.checkpoint import load_model
from operating_points import edge_image, index_lesions
from preprocessing.preprocess import decode, transform, letterbox
from evaluation.validated_metrics import probabilities


def records(task,data,split):
    rows=data[split]['rows']
    return index_lesions(rows) if task=='skin' else rows


@torch.inference_mode()
def extract(task, rows, model, cfg, device, batch_size, path):
    size=cfg['input_size']
    def prepare(row):
        im=decode(ROOT/row['image_path'])
        x=transform(im,task,size)['image']
        if task=='pneumonia':
            alternate=edge_image(im,size)
            boxed,(t,l,h,w)=letterbox(im,size)
            assert np.array_equal(boxed[t:t+h,l:l+w],alternate[t:t+h,l:l+w])
            return x,transform(alternate,task,size)['image']
        return x,None
    features,edge_features,logits,alternates=[],[],[],[]
    def forward(x):
        f=model.classifier[:-1](model.backbone(x))
        return f.cpu().numpy(),model.classifier[-1](f).cpu().numpy()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for offset in range(0,len(rows),batch_size):
            pairs=list(pool.map(prepare,rows[offset:offset+batch_size]))
            x=torch.stack([a for a,b in pairs]).to(device)
            f,z=forward(x)
            logits.append(z)
            if task!='skin':
                features.append(f)
            if task=='pneumonia':
                e,s=forward(torch.stack([b for a,b in pairs]).to(device))
                edge_features.append(e)
                alternates.append(s)
            elif task=='skin':
                views=[]
                for k in range(4):
                    rotated=x.rot90(k,(-2,-1))
                    for mirror in [False,True]:
                        v=rotated.flip(-1) if mirror else rotated
                        vz=model(v.contiguous()).cpu().numpy() if k or mirror else z
                        views.append(probabilities(vz,cfg['calibration']['temperature'])[:,4])
                alternates.append(np.stack(views,axis=1))
            if offset and offset%8192==0:
                print(path.name,offset,len(rows),flush=True)
    arrays=dict(id=np.array([token(r['image_path']) for r in rows]),
                group=np.array([token(group(task,r)) for r in rows]),
                y=np.array([r['label'] for r in rows]),z=np.concatenate(logits))
    for key,items in [('features',features),('alt',alternates),('edge_features',edge_features)]:
        if items:
            arrays[key]=np.concatenate(items)
    assert all(np.isfinite(v).all() for v in arrays.values() if v.dtype.kind=='f')
    np.savez(path,**arrays)
    write_json(path.with_suffix('.json'),dict(sha256=digest(path),base=digest(checkpoint(task)),
              manifest=digest(manifest(task)),batch=batch_size,units=len(rows),features='input to final linear layer; model.eval()'))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('task',choices=['skin','oct','pneumonia'])
    parser.add_argument('splits',nargs='+',choices=['val','train','calibration','test'])
    args=parser.parse_args()
    task=args.task
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data=load_data(task)
    model,cfg=load_model(task,checkpoint(task),device)
    for split in args.splits:
        path=run(task)/f'{split}.npz'
        if path.with_suffix('.json').exists():
            meta=read(path.with_suffix('.json'))
            assert (digest(path),digest(checkpoint(task)),digest(manifest(task)))==(meta['sha256'],meta['base'],meta['manifest'])
            continue
        extract(task,records(task,data,split),model,cfg,device,16 if task=='oct' else 8,path)
        print(task,split,'complete',flush=True)

if __name__=='__main__':
    main()
