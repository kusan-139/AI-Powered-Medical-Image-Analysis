"""Matched U-Net training on the original brain MRI patient splits."""
import argparse
import random
import cv2
import numpy as np
import torch
from d201_data import ENCODERS
from d201_train import accelerator, check_inputs, fit
from dense_train import FastTrainer
from preprocessing.preprocess import transform
from evaluation.validated_metrics import segmentation_metrics,overlap


def transform_slice(box,angle):
    out=transform(box[:,:,:3],'brain',(256,256),angle is not None,box[:,:,3],rotation=angle)
    return out['image'],out['mask']


class VolumeTrainer(FastTrainer):
    def setup(self):
        accelerator(self)
        for split,boxes in self.boxes.items():
            state=random.getstate()
            for i in (0,len(boxes)//2,len(boxes)-1):
                seed=random.getstate()
                ref=self.loaders[split].dataset[i]
                random.setstate(seed)
                angle=random.uniform(-10,10) if split=='train' else None
                torch.testing.assert_close(transform_slice(boxes[i],angle),ref,atol=0,rtol=0)
            random.setstate(state)
            print(split,len(boxes),'input and mask parity passed',flush=True)

    def normalize(self,x):
        return x.contiguous(memory_format=torch.channels_last)

    def batches(self,split):
        order=iter(self.loaders[split])._sampler_iter
        def prepare(job):
            idx,angles=job
            pairs=[transform_slice(self.boxes[split][i],angle) for i,angle in zip(idx,angles)]
            return tuple(map(torch.stack,zip(*pairs)))
        jobs=((ids,[random.uniform(-10,10) if split=='train' else None for i in ids]) for ids in order)
        yield from self.pool.map(prepare,jobs,buffersize=6)

    def step(self,x,y,training):
        z,loss,norm=super().step(x,y,training)
        pred=z.sigmoid()>=.5
        truth=y>.5
        dims=(1,2,3)
        counts=torch.stack([(pred&truth).sum(dims),pred.sum(dims),truth.sum(dims),
                            torch.full_like(truth.sum(dims),256*256)],1)
        return counts,loss,norm

    def pass_loader(self,split,deadline=None):
        training=split=='train'
        self.model.train(training)
        for g,rate in zip(self.optimizer.param_groups,self.rates):
            rate.fill_(g['lr'])
        results=[]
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
                counts,loss,norm=result
            else:
                counts,loss,norm=self.step(x.cuda(),y.cuda(),training)
            results.append((counts.clone(),loss.clone(),norm.clone()))
            if training:
                self.total_steps+=1
        counts,losses,norms=zip(*results)
        stats=torch.stack([torch.stack(losses),torch.stack(norms)]).cpu().numpy()
        if not np.isfinite(stats).all():
            raise FloatingPointError('Nonfinite gradient or loss')
        c=torch.cat(counts).cpu().numpy()
        if len(c)!=len(self.data[split]['rows']):
            raise ValueError('Incomplete split')
        if training:
            if int(next(iter(self.optimizer.state.values()))['step'].item())!=self.total_steps:
                raise ValueError('Optimizer count mismatch')
            metrics=dict(patient_dice=float(overlap(c)[0].mean()))
        else:
            metrics=segmentation_metrics(c,self.data[split]['groups'])
            if self.smoke:
                self.model.to(memory_format=torch.contiguous_format)
        return float(np.average(stats[0],weights=list(map(len,counts)))),metrics


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('encoder',choices=ENCODERS)
    args=parser.parse_args()
    cv2.setNumThreads(1)
    check_inputs('brain')
    fit('brain',VolumeTrainer,args.encoder)
