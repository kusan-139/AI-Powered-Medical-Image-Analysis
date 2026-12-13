"""Traceable static figures from measured repair-v3 outputs."""
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data.manifests import ROOT
from preprocessing.preprocess import denormalize_torch

def save_figures(task,model,loader,data,cfg,result,history,out):
    target=ROOT/'outputs/plots'
    target.mkdir(parents=True,exist_ok=True)
    epochs=[r['epoch'] for r in history]
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for name,color in [('train','#294d40'),('val','#986039')]:
        axes[0].plot(epochs,[r[name+'_loss'] for r in history],label=name,color=color)
        axes[1].plot(epochs,[r[name+'_metric'] for r in history],label=name,color=color)
    axes[0].set(xlabel='Completed epoch',ylabel='Loss'); axes[1].set(xlabel='Completed epoch',ylabel=result['training_status']['primary_metric'])
    for ax in axes: ax.legend(); ax.grid(alpha=.15)
    fig.suptitle(f'{task} · repair-v3 · '+result['training_status']['status'],fontsize=10)
    fig.tight_layout(); fig.savefig(target/f'{task}_training_history.png',dpi=140); plt.close(fig)
    if task!='brain':
        matrix=np.asarray(result['confusion_matrix']); names=result['class_names']
        fig,ax=plt.subplots(figsize=(7,6)); ax.imshow(matrix,cmap='Greens')
        for row in range(len(names)):
            for col in range(len(names)): ax.text(col,row,str(matrix[row,col]),ha='center',va='center',color='white' if matrix[row,col]>matrix.max()/2 else 'black')
        ax.set(xticks=range(len(names)),yticks=range(len(names)),xticklabels=names,yticklabels=names,xlabel='Predicted class',ylabel='Reference class',title=f'{task}: repaired internal test (previously inspected)')
        fig.tight_layout(); fig.savefig(target/f'{task}_confusion_matrix.png',dpi=140); plt.close(fig)
        if task=='pneumonia':
            from sklearn.metrics import roc_curve,precision_recall_curve
            predictions=np.load(out/'test_predictions.npz'); y=predictions['labels']; p=predictions['calibrated_probabilities'][:,1]
            fpr,tpr,_=roc_curve(y,p); precision,recall,_=precision_recall_curve(y,p)
            for name,x,values,xlabel,ylabel in [('roc',fpr,tpr,'False positive rate','Sensitivity'),('pr',recall,precision,'Recall','Precision')]:
                fig,ax=plt.subplots(figsize=(5,4)); ax.plot(x,values,color='#294d40')
                ax.set(xlabel=xlabel,ylabel=ylabel,xlim=(0,1),ylim=(0,1),title='Repaired internal chest test')
                fig.tight_layout(); fig.savefig(target/f'{task}_{name}_curve.png',dpi=140); plt.close(fig)
    else:
        subset=data['test']; positives=[i for i,y in enumerate(subset['labels']) if y][:3]
        negatives=[i for i,y in enumerate(subset['labels']) if not y][:3]
        selected=positives+negatives
        fig,axes=plt.subplots(len(selected),3,figsize=(8,2.3*len(selected)),squeeze=False)
        device=next(model.parameters()).device
        with torch.inference_mode():
            for row,index in enumerate(selected):
                image,mask=loader.dataset[index]; prediction=(model(image[None].to(device)).sigmoid()[0,0]>=.5).cpu().numpy()
                gray=denormalize_torch(image,'brain')[0]
                axes[row,0].imshow(gray,cmap='gray'); axes[row,0].set_title(Path(subset['images'][index]).stem,fontsize=7)
                axes[row,1].imshow(gray,cmap='gray'); axes[row,1].imshow(np.ma.masked_where(mask[0].numpy()==0,mask[0]),cmap='autumn',alpha=.5,vmin=0,vmax=1)
                axes[row,1].set_title('Reference mask')
                axes[row,2].imshow(gray,cmap='gray'); axes[row,2].imshow(np.ma.masked_where(~prediction,prediction),cmap='summer',alpha=.5,vmin=0,vmax=1)
                axes[row,2].set_title('Predicted mask; threshold 0.5')
                for ax in axes[row]: ax.axis('off')
        fig.tight_layout(); fig.savefig(target/'brain_segmentation_samples.png',dpi=130); plt.close(fig)
