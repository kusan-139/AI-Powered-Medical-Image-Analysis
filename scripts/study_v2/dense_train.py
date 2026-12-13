"""Full-split DenseNet-121 runs with the project's Trainer and cached raster inputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import random
import cv2
import numpy as np
import torch
from timm.models.densenet import _filter_torchvision_pretrained

from dense_data import OUT, INIT, EXPECTED, archive, digest, read, write_json, inputs, study_data
from training.trainer import Trainer
from preprocessing.preprocess import IMAGENET_MEAN, IMAGENET_STD
from evaluation.validated_metrics import probabilities, classifier_metrics


def augment(task):
    flip = task=='skin' and random.random()<.5
    return flip,random.uniform(-10,10),random.uniform(.95,1.05),random.uniform(-4,4)


def raster(image, params):
    if params is not None:
        flip,angle,gain,bias=params
        if flip:
            image=cv2.flip(image,1)
        matrix=cv2.getRotationMatrix2D((112,112),angle,1.)
        image=cv2.warpAffine(image,matrix,(224,224),flags=cv2.INTER_LINEAR)
        table=np.clip(np.arange(256,dtype=float)*gain+bias,0,255).astype(np.uint8)
        image=cv2.LUT(image,table)
    return image


class FastTrainer(Trainer):
    """Capture fixed-size CUDA steps, including fused AdamW. Keep tail batches eager."""
    def setup(self):
        if self.dtype!=torch.bfloat16 or not self.amp:
            raise ValueError('CUDA BF16 required')
        self.model.to(memory_format=torch.channels_last)
        self.graphs={}
        self.boxes={}
        self.pool=ThreadPoolExecutor(4)
        for group in self.optimizer.param_groups:
            group.update(fused=True,capturable=True,foreach=False)
        self.mean=torch.tensor(IMAGENET_MEAN,device='cuda')
        self.std=torch.tensor(IMAGENET_STD,device='cuda')
        self.rates=[torch.tensor(g['lr'],device='cuda') for g in self.optimizer.param_groups]
        for split in ('train','val'):
            path=self.out.parent/(split+'-boxes.npy')
            info=read(path.with_suffix('.json'))
            if info['membership']!=digest(self.out.parent/(split+'.csv')):
                raise ValueError('Changed membership')
            boxes=np.load(path,mmap_mode='r' if self.smoke else None)
            if self.smoke:
                from common import token
                import csv
                with (self.out.parent/(split+'.csv')).open() as f:
                    index={r['id']:i for i,r in enumerate(csv.DictReader(f))}
                boxes=boxes[[index[token(r['image_path'])] for r in self.data[split]['rows']]]
            self.boxes[split]=boxes
            state=random.getstate()
            for i in (0,len(boxes)//2,len(boxes)-1):
                before=random.getstate()
                ref,label=self.loaders[split].dataset[i]
                random.setstate(before)
                test=raster(boxes[i],augment(self.task) if split=='train' else None)
                x=self.normalize(torch.from_numpy(test[None]).cuda()).cpu()[0]
                # CUDA division rounds differently. Require exact 8-bit pixels too.
                restored=np.rint((ref.permute(1,2,0).numpy()*IMAGENET_STD+IMAGENET_MEAN)*255)
                np.testing.assert_array_equal(restored,test if test.ndim==3 else np.repeat(test[:,:,None],3,2))
                torch.testing.assert_close(x,ref,atol=1e-6,rtol=0)
            random.setstate(state)
            print(self.task,split,'input parity passed',len(boxes),flush=True)

    def normalize(self, x):
        if self.task=='oct':
            x=x.unsqueeze(-1)
        return ((x.float()/255-self.mean)/self.std).permute(0,3,1,2)

    def batches(self,split):
        loader=self.loaders[split]
        # Advance the original DataLoader base seed and retain its BatchSampler.
        it=iter(loader)
        order=list(it._sampler_iter)
        labels=np.asarray(self.data[split]['labels'],dtype=np.int64)
        boxes=self.boxes[split]
        def prepare(job):
            idx,params=job
            x=np.stack([raster(boxes[i],p) for i,p in zip(idx,params)])
            return torch.from_numpy(x),torch.from_numpy(labels[idx])
        jobs=((idx,[augment(self.task) if split=='train' else None for i in idx]) for idx in order)
        yield from self.pool.map(prepare,jobs,buffersize=8)

    def step(self,x,y,training):
        with torch.set_grad_enabled(training):
            with torch.autocast('cuda',dtype=self.dtype,enabled=training):
                z=self.model(self.normalize(x))
                loss=self.loss_fn(z,y)
            if training:
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.)
                self.optimizer.step()
            else:
                norm=loss
        return z.detach().float(),loss.detach(),norm.detach()

    def pass_loader(self,split,deadline=None):
        training=split=='train'
        self.model.train(training)
        results=[]
        for g,rate in zip(self.optimizer.param_groups,self.rates):
            rate.fill_(g['lr'])
        for i,(x,y) in enumerate(self.batches(split)):
            if len(y)==self.batch_size and (i>=1 or split in self.graphs):
                if split not in self.graphs:
                    xx,yy=x.cuda(),y.cuda()
                    graph=torch.cuda.CUDAGraph()
                    old=[g['lr'] for g in self.optimizer.param_groups]
                    for g,rate in zip(self.optimizer.param_groups,self.rates):
                        g['lr']=rate
                    try:
                        with torch.cuda.graph(graph):
                            result=self.step(xx,yy,training)
                    finally:
                        for g,lr in zip(self.optimizer.param_groups,old):
                            g['lr']=lr
                    self.graphs[split]=(xx,yy,graph,result)
                xx,yy,graph,result=self.graphs[split]
                xx.copy_(x,non_blocking=True)
                yy.copy_(y,non_blocking=True)
                graph.replay()
                z,loss,norm=result
            else:
                z,loss,norm=self.step(x.cuda(),y.cuda(),training)
            results.append((z.clone(),loss.clone(),norm.clone(),y))
            if training:
                self.total_steps+=1
                if (i+1)%1000==0:
                    print(self.task,'epoch',self.epoch+1,'batch',i+1,flush=True)
        outputs,losses,norms,targets=zip(*results)
        stats=torch.stack([torch.stack(losses),torch.stack(norms)]).cpu().numpy()
        if not np.isfinite(stats).all():
            raise FloatingPointError('Nonfinite gradient or loss')
        if training:
            if int(next(iter(self.optimizer.state.values()))['step'].item())!=self.total_steps:
                raise ValueError('CUDA optimizer update count mismatch')
        z=torch.cat(outputs).cpu().numpy()
        y=torch.cat(targets).numpy()
        if len(y)!=len(self.data[split]['rows']):
            raise ValueError('Incomplete epoch')
        if self.smoke and not training:
            self.model.to(memory_format=torch.contiguous_format)
        return float(np.average(stats[0],weights=list(map(len,targets)))),classifier_metrics(
            y,probabilities(z),self.cfg['class_names'])


def train(task,smoke):
    folder=OUT/task
    data=study_data(task)
    if inputs(task,data)!=read(folder/'inputs.json'):
        raise ValueError('Inputs changed')
    cfg=read(archive(task)/'environment.json')['config']
    cfg['tasks'][task].update(backbone='densenet121.tv_in1k',pretrained=False)
    cfg['training'].update(smoke=smoke,weights_only_best=True,max_minutes=None)
    out=folder/('smoke' if smoke else 'train')
    if not smoke and (out/'latest.pt').exists():
        cfg['training']['resume']=str(out/'latest.pt')
    trainer=FastTrainer(task,config=cfg,output_dir=out,experiment_data=data)
    if not cfg['training']['resume']:
        state=_filter_torchvision_pretrained(torch.load(INIT,weights_only=True,map_location='cpu'))
        del state['classifier.weight'],state['classifier.bias']
        trainer.model.backbone.load_state_dict(state,strict=True)
    trainer.setup()
    print(task,'smoke' if smoke else 'full run',trainer.training_contract(),flush=True)
    status=trainer.run()
    trainer.pool.shutdown()
    if status!=('smoke only' if smoke else 'validation early stopping'):
        raise RuntimeError(status)


def main(task):
    folder=OUT/task
    cv2.setNumThreads(1)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    for split in ('train','val'):
        cache=folder/(split+'-boxes.npy')
        if digest(cache)!=read(cache.with_suffix('.json'))['sha256']:
            raise ValueError('Cache verification failed')
    lock=folder/'training-lock.json'
    meta=dict(script=digest(__file__),inputs=digest(folder/'inputs.json'),
              manual_imagenet_loading=True,graphs=True,fused_adamw=True,channels_last=True)
    if lock.exists() and read(lock)!=meta:
        raise ValueError('Training provenance mismatch')
    if not (folder/'train/latest.pt').exists():
        train(task,True)
        torch.cuda.empty_cache()
        write_json(lock,meta)
    status=folder/'train/status.json'
    if not status.exists() or read(status)['status']!='validation early stopping':
        train(task,False)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('task',choices=EXPECTED)
    main(ap.parse_args().task)
