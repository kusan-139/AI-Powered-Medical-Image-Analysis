"""Reproducible validation-driven training; resumable epoch transactions."""
import copy
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import time
import numpy as np
import torch
from data.manifests import ROOT,VERSION,load_data,write_json,digest
from data.datasets import create_dataloaders
from preprocessing.preprocess import contract
from evaluation.validated_metrics import probabilities,classifier_metrics,segmentation_counts,segmentation_metrics
from training.stopping import EarlyStopping

PRIMARY={'oct':'f1','pneumonia':'balanced_accuracy','skin':'f1','brain':'patient_dice'}
def run_directory(task, smoke=False):
    if task in {'pneumonia', 'oct'}:
        return ROOT / ('outputs/smoke-provider-v3' if smoke else 'models/runs/provider-v3') / task
    return ROOT / ('outputs/smoke-v3' if smoke else 'models/runs/repair-v3') / task


def seed_all(seed):
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
def rng_state():
    ns=np.random.get_state()
    return {'python':random.getstate(),'numpy':[ns[0],ns[1].tolist(),ns[2],ns[3],ns[4]],'torch':torch.get_rng_state(),
            'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
def restore_rng(state):
    random.setstate(state['python']); ns=state['numpy']
    np.random.set_state((ns[0],np.array(ns[1],dtype=np.uint32),ns[2],ns[3],ns[4]))
    torch.set_rng_state(state['torch'])
    if torch.cuda.is_available(): torch.cuda.set_rng_state_all(state['cuda'])
def atomic_save(value,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    import shutil
    def bytes_needed(item):
        if torch.is_tensor(item): return item.numel()*item.element_size()
        if isinstance(item,dict): return sum(bytes_needed(v) for v in item.values())
        if isinstance(item,(tuple,list)): return sum(bytes_needed(v) for v in item)
        return 0
    if shutil.disk_usage(path.parent).free < bytes_needed(value)*1.1+10_000_000:
        raise OSError('Insufficient disk space for atomic checkpoint; previous checkpoint preserved')
    tmp=path.with_suffix('.tmp')
    try:
        torch.save(value,tmp); os.replace(tmp,path)
    finally:
        if tmp.exists(): tmp.unlink()
def build_model(task,cfg,pretrained):
    if task=='brain':
        from models.unet_segmentation import BrainSegmentationModel
        return BrainSegmentationModel(cfg['backbone'],pretrained=pretrained,
                                      in_channels=9 if cfg.get('brain_context') else 3)
    from models.cnn_classifier import MedicalClassifier
    model=MedicalClassifier(cfg['backbone'],cfg['num_classes'],pretrained, cfg.get('dropout',.3))
    model.unfreeze_backbone()
    return model

def segmentation_loss(logits,target):
    # Each slice has equal weight. On empty targets Dice term is zero; BCE penalizes FP.
    logits=logits.float(); p=logits.sigmoid(); dims=(1,2,3)
    positive=target.sum(dims)>0
    dice=1-(2*(p*target).sum(dims)+1)/(p.sum(dims)+target.sum(dims)+1)
    dice=torch.where(positive,dice,torch.zeros_like(dice))
    bce=torch.nn.functional.binary_cross_entropy_with_logits(logits,target,reduction='none').mean(dims)
    return (.5*bce+.5*dice).mean()

class Trainer:
    def __init__(self,task='pneumonia',epochs=None,batch_size=16,learning_rate=1e-4,config=None,
                 *, output_dir=None, experiment_data=None):
        if config is None:
            from utils.config import load_config
            config=load_config(str(ROOT/'src/config.yaml'))
        self.task=task; self.config=copy.deepcopy(config)
        self.settings=self.config.get('training',{})
        self.cfg=copy.deepcopy(self.config['tasks'][task])
        self.cfg.update(dropout=self.config.get('model',{}).get('dropout',.3),class_names_from_data=True,
                        architecture_version='layernorm-head-v3',threshold=.5)
        self.budget_epochs=epochs or self.settings.get('epochs')
        self.budget_minutes=self.settings.get('max_minutes')
        self.smoke=bool(self.settings.get('smoke',False))
        self.partial_skin=bool(self.settings.get('partial_skin',False))
        self.nll_selection=bool(self.settings.get('nll_selection',False))
        self.brain_context=bool(self.settings.get('brain_context',False))
        self.weights_only_best=bool(self.settings.get('weights_only_best',False))
        if (self.partial_skin or self.nll_selection) and (task!='skin' or output_dir is None):
            raise ValueError('Dermoscopy experiments require a separate output directory')
        if (experiment_data is not None or self.brain_context or self.weights_only_best) and output_dir is None:
            raise ValueError('Experiments require a separate output directory')
        if self.brain_context and task!='brain':
            raise ValueError('Adjacent MRI slices are only supported for brain segmentation')
        self.out=Path(output_dir) if output_dir is not None else run_directory(task, self.smoke)
        self.out.mkdir(parents=True,exist_ok=True)
        self.batch_size=self.cfg.get('batch_size',batch_size)
        self.device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.amp=self.settings.get('mixed_precision',True) and self.device.type=='cuda'
        self.dtype=torch.bfloat16 if self.device.type=='cuda' and torch.cuda.is_bf16_supported() else torch.float16
        seed_all(self.config.get('seed',42))
        self.generator=torch.Generator().manual_seed(self.config.get('seed',42))
        self.data=load_data(task) if experiment_data is None else experiment_data
        self.cfg['class_names']=self.data['class_names']
        self.cfg['preprocessing']=contract(task,self.cfg['input_size'])
        if self.brain_context:
            self.cfg['brain_context']=True
            self.cfg['preprocessing']['context']='previous_center_next_with_center_replication'
        self.cfg['manifest_sha256']=self.data['manifest_sha256']
        self.cfg['pipeline_version']=VERSION
        self.train_counts=np.bincount(self.data['train']['labels'],minlength=len(self.data['class_names']))
        if self.smoke:
            for split in ['train','val']:
                limit=self.batch_size*2
                buckets=[list(np.flatnonzero(np.asarray(self.data[split]['labels'])==label)) for label in sorted(set(self.data[split]['labels']))]
                indices=[]
                while len(indices)<limit and any(buckets):
                    for bucket in buckets:
                        if bucket and len(indices)<limit: indices.append(bucket.pop(0))
                for key in ['images','masks','labels','groups','rows']:
                    if self.data[split][key]: self.data[split][key]=[self.data[split][key][i] for i in indices]
        self.loaders=create_dataloaders(task,self.data,batch_size=self.batch_size,img_size=self.cfg['input_size'],
                                        generator=self.generator,brain_context=self.brain_context)
        self.model=build_model(task,self.cfg,self.cfg.get('pretrained',self.config.get('model',{}).get('pretrained',True))).to(self.device)
        lr=self.settings.get('learning_rate',learning_rate)
        if task=='brain': groups=[{'params':self.model.parameters(),'lr':lr}]
        elif self.partial_skin:
            # The last two EfficientNet stages are groups of MBConv blocks.
            self.skin_tail=tuple(self.model.backbone.blocks[-2:])
            groups=[{'params':[p for stage in self.skin_tail for p in stage.parameters()],'lr':1e-5},
                    {'params':self.model.classifier.parameters(),'lr':lr}]
        else: groups=[{'params':self.model.backbone.parameters(),'lr':lr*.2},{'params':self.model.classifier.parameters(),'lr':lr}]
        self.optimizer=torch.optim.AdamW(groups,weight_decay=self.settings.get('weight_decay',1e-4))
        self.stop=EarlyStopping(patience=self.settings.get('early_stopping_patience',8),min_delta=self.settings.get('min_delta',.002),min_epochs=self.settings.get('min_epochs',6))
        self.scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer,mode='max',factor=.5,patience=2,threshold=self.stop.min_delta,threshold_mode='abs',min_lr=1e-7)
        if self.stop.patience<6: raise ValueError('Early-stopping patience must allow two scheduler reductions (>=6)')
        self.scaler=torch.amp.GradScaler('cuda',enabled=self.amp and self.dtype==torch.float16)
        if task=='brain': self.loss_fn=segmentation_loss
        elif task=='pneumonia':
            counts=self.train_counts
            # Mild square-root imbalance weighting; no oversampling.
            pos=torch.tensor(float(np.sqrt(counts[0]/counts[1])),device=self.device)
            self.loss_fn=lambda z,y: torch.nn.functional.binary_cross_entropy_with_logits(z.flatten().float(),y.float(),pos_weight=pos)
        else:
            weights=torch.tensor(self.data['class_weights'],dtype=torch.float32,device=self.device)
            self.loss_fn=lambda z,y: torch.nn.functional.cross_entropy(z.float(),y,weight=weights)
        self.epoch=0; self.history=[]; self.total_steps=0
        self.selection_frontier=[]
        resume=self.settings.get('resume')
        if resume:
            ck=torch.load(resume,map_location='cpu',weights_only=True)
            if ck['task_config']!=self.cfg or ck['pipeline_version']!=VERSION: raise ValueError('Resume configuration/manifest mismatch')
            if ck['training_contract']!=self.training_contract(): raise ValueError('Resume optimizer/early stopping configuration mismatch')
            self.model.load_state_dict(ck['model_state_dict']); self.optimizer.load_state_dict(ck['optimizer'])
            self.scheduler.load_state_dict(ck['scheduler']); self.scaler.load_state_dict(ck['scaler'])
            self.stop=EarlyStopping(**ck['early_stopping']); self.epoch=ck['epoch']; self.history=ck['history']; self.total_steps=ck['total_steps']
            self.selection_frontier=ck.get('selection_frontier',[])
            if self.nll_selection and Path(resume).parent.resolve()!=self.out.resolve():
                raise ValueError('Resume an NLL selection run in its original output directory')
            self.generator.set_state(ck['sampler_generator']); restore_rng(ck['random_state'])
            prior_best=Path(resume).parent/'best.pt'
            if prior_best.resolve()!=(self.out/'best.pt').resolve() and prior_best.is_file():
                import shutil
                shutil.copy2(prior_best,self.out/'best.pt')
        elif (self.out/'latest.pt').exists() and not self.smoke:
            raise ValueError(f'Existing run: resume {self.out / "latest.pt"}; do not overwrite provenance')
        import shutil
        suffix=f'_resume_epoch{self.epoch}_{time.time_ns()}' if resume else ''
        if not (self.out/('source'+suffix)).exists():
            shutil.copytree(ROOT/'src',self.out/('source'+suffix),ignore=shutil.ignore_patterns('__pycache__'))
        write_json(self.out/('source_hashes'+suffix+'.json'),{str(p.relative_to(ROOT/'src')):digest(p) for p in (ROOT/'src').rglob('*.py')})
        write_json(self.out/('environment'+suffix+'.json'),{'python':platform.python_version(),'platform':platform.platform(),'torch':str(torch.__version__),
                   'cuda':torch.version.cuda,'device':torch.cuda.get_device_name() if self.device.type=='cuda' else 'cpu',
                   'dependencies':sorted(f'{d.metadata["Name"]}=={d.version}' for d in importlib.metadata.distributions()),'config':self.config,
                   'primary_metric':PRIMARY[task],'pretrained':self.cfg.get('pretrained',self.config.get('model',{}).get('pretrained',True)),
                   'pretrained_source':getattr(getattr(self.model,'backbone',None),'pretrained_cfg',None),
                   'resume_semantics':'Last complete epoch; interrupted partial epoch is replayed with saved RNG and shuffle generator.'})
    def training_contract(self):
        result={'batch_size':self.batch_size,'learning_rate':self.settings.get('learning_rate',1e-4),'weight_decay':self.settings.get('weight_decay',1e-4),
                'amp':self.amp,'seed':self.config.get('seed',42),'patience':self.settings.get('early_stopping_patience',8),
                'min_delta':self.settings.get('min_delta',.002),'min_epochs':self.settings.get('min_epochs',6)}
        if self.partial_skin:
            result['partial_skin']={'frozen_epochs':3,'trainable_tail_stages':2,'tail_lr':1e-5}
        if self.nll_selection:
            result['nll_selection']=True
        if self.weights_only_best:
            result['weights_only_best']=True
        return result
    def state(self):
        return {'pipeline_version':VERSION,'task':self.task,'task_config':self.cfg,'model_state_dict':self.model.state_dict(),
                'optimizer':self.optimizer.state_dict(),'scheduler':self.scheduler.state_dict(),'scaler':self.scaler.state_dict(),
                'epoch':self.epoch,'early_stopping':self.stop.state_dict(),'random_state':rng_state(),'sampler_generator':self.generator.get_state(),
                'history':self.history,'total_steps':self.total_steps,'training_contract':self.training_contract(),
                'selection_frontier':self.selection_frontier}

    def set_skin_training_phase(self):
        self.model.freeze_backbone()
        if self.epoch>=3:
            for stage in self.skin_tail:
                stage.requires_grad_(True)
                stage.train()

    def update_selection_frontier(self, entry):
        # Keep only snapshots that can win the NLL tie-break within min_delta of the peak F1.
        current={'epoch':entry['epoch'],'f1':entry['val_metric'],'nll':entry['val_nll']}
        candidates=self.selection_frontier+[current]
        peak=max(record['f1'] for record in candidates)
        eligible=sorted((record for record in candidates if peak-record['f1']<=self.stop.min_delta),
                        key=lambda record:(-record['f1'],record['nll'],record['epoch']))
        frontier=[]
        for record in eligible:
            if not frontier or record['nll']<frontier[-1]['nll']:
                frontier.append(record)
        if current in frontier:
            atomic_save({'model_state_dict':self.model.state_dict(),'task_config':self.cfg,
                         'pipeline_version':VERSION,'task':self.task,'epoch':self.epoch},
                        self.out/f'selection_epoch_{self.epoch}.pt')
        self.selection_frontier=frontier
    def pass_loader(self,split,deadline=None):
        training=split=='train'; self.model.train(training); losses=[]; outputs=[]; targets=[]; counts=[]
        if training and self.partial_skin:
            self.set_skin_training_phase()
        for x,y in self.loaders[split]:
            if deadline and time.monotonic()>=deadline: raise TimeoutError('Operational time budget exhausted')
            x,y=x.to(self.device),y.to(self.device)
            with torch.set_grad_enabled(training):
                with torch.autocast(self.device.type,dtype=self.dtype,enabled=self.amp and training):
                    z=self.model(x); loss=self.loss_fn(z,y)
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss')
                if training:
                    self.optimizer.zero_grad(set_to_none=True); self.scaler.scale(loss).backward(); self.scaler.unscale_(self.optimizer)
                    norm=torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.,error_if_nonfinite=True)
                    if not torch.isfinite(norm): raise FloatingPointError('Nonfinite gradients')
                    self.scaler.step(self.optimizer); self.scaler.update(); self.total_steps+=1
            losses.append((loss.item(),len(y)))
            if self.task=='brain': counts.append(segmentation_counts(z.detach().float(),y))
            else: outputs.append(z.detach().float().cpu().numpy()); targets.append(y.cpu().numpy())
        if self.task=='brain':
            # Train shuffle is irrelevant to slice loss; patient validation uses sequential groups.
            if training: metrics={'patient_dice':float(np.mean(__import__('evaluation.validated_metrics',fromlist=['overlap']).overlap(np.concatenate(counts))[0]))}
            else: metrics=segmentation_metrics(np.concatenate(counts),self.data[split]['groups'])
        else: metrics=classifier_metrics(np.concatenate(targets),probabilities(np.concatenate(outputs)),self.cfg['class_names'])
        return sum(v*n for v,n in losses)/sum(n for _,n in losses),metrics
    def run(self):
        started=time.monotonic(); deadline=started+self.budget_minutes*60 if self.budget_minutes else None
        status='running'
        tracked=next(self.model.classifier.parameters()) if self.partial_skin else next(self.model.parameters())
        initial=tracked.detach().clone()
        atomic_save(self.state(),self.out/'latest.pt')
        committed_epoch=self.epoch; committed_stop=copy.deepcopy(self.stop.state_dict()); committed_steps=self.total_steps
        try:
            while True:
                if self.budget_epochs and self.epoch>=self.budget_epochs:
                    status='interrupted before convergence: epoch budget'; break
                train_loss,train_metrics=self.pass_loader('train',deadline)
                val_loss,val_metrics=self.pass_loader('val',deadline)
                self.epoch+=1; metric=val_metrics[PRIMARY[self.task]]
                improved,stop=self.stop.update(metric,self.epoch)
                # Start the partial recipe's scheduler with its fine-tuning phase so the tail
                # enters epoch four at the declared learning rate.
                if not self.partial_skin or self.epoch>=4:
                    self.scheduler.step(metric)
                entry={'epoch':self.epoch,'train_loss':train_loss,'val_loss':val_loss,'train_metric':train_metrics[PRIMARY[self.task]],
                       'val_metric':metric,'validation_metrics':val_metrics,'lr':[g['lr'] for g in self.optimizer.param_groups],
                       'elapsed_seconds':time.monotonic()-started,'bad_epochs':self.stop.bad_epochs}
                if self.task=='skin':
                    entry['val_nll']=val_metrics['calibration']['nll']
                    entry['val_melanoma_recall']=val_metrics['melanoma_sensitivity']
                if self.partial_skin:
                    entry['phase']='head_only' if self.epoch<=3 else 'tail_and_head'
                self.history.append(entry)
                if self.nll_selection:
                    self.update_selection_frontier(entry)
                atomic_save(self.state(),self.out/'latest.pt')
                committed_epoch=self.epoch; committed_stop=copy.deepcopy(self.stop.state_dict()); committed_steps=self.total_steps
                if improved:
                    best = self.state()
                    if self.weights_only_best:
                        best = {key: best[key] for key in ('model_state_dict', 'task_config',
                                                           'pipeline_version', 'task', 'epoch')}
                    atomic_save(best,self.out/'best.pt')
                if self.nll_selection:
                    retained={f"selection_epoch_{record['epoch']}.pt" for record in self.selection_frontier}
                    for snapshot in self.out.glob('selection_epoch_*.pt'):
                        if snapshot.name not in retained:
                            snapshot.unlink()
                write_json(self.out/'history.json',self.history)
                print(f'{self.task}: epoch {self.epoch}, train loss {train_loss:.4f}, val {PRIMARY[self.task]}={metric:.4f}, patience {self.stop.bad_epochs}/{self.stop.patience}',flush=True)
                if self.smoke: status='smoke only'; break
                if stop: status='validation early stopping'; break
        except TimeoutError: status='interrupted before convergence: time budget; partial epoch discarded on resume'
        except KeyboardInterrupt: status='user cancellation; partial epoch discarded on resume'
        except Exception as error:
            status=f'training failure: {type(error).__name__}: {error}'
            write_json(self.out/'status.json',{'status':status,'last_complete_epoch':self.epoch})
            raise
        finally:
            write_json(self.out/'status.json',{'status':status,'last_complete_epoch':committed_epoch,'best_epoch':committed_stop['best_epoch'],
                       'best_metric':committed_stop['best'],'primary_metric':PRIMARY[self.task],'elapsed_seconds':time.monotonic()-started,
                       'resume':str(self.out/'latest.pt'),'total_steps':committed_steps,
                       'parameter_update_verified':not torch.equal(initial,tracked.detach())})
        if self.smoke:
            if self.brain_context:
                snapshot = torch.load(self.out/'best.pt',map_location='cpu',weights_only=True)
                restored = build_model(self.task,self.cfg,False).to(self.device).eval()
                restored.load_state_dict(snapshot['model_state_dict'],strict=True)
            else:
                from models.checkpoint import load_model
                restored,_=load_model(self.task,self.out/'best.pt',self.device,require_calibration=False)
            self.model.eval(); sample=next(iter(self.loaders['val']))[0].to(self.device)
            with torch.no_grad(): torch.testing.assert_close(self.model(sample),restored(sample),rtol=0,atol=0)
        print(self.out/'status.json',status,flush=True)
        return status
