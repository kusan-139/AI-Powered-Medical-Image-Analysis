"""Strict manifest datasets sharing preprocessing with dashboard inference."""
from pathlib import Path
import random
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset,DataLoader
from preprocessing.preprocess import decode,transform
from data.mri_context import adjacent_paths
class MedicalImageDataset(Dataset):
    def __init__(self,image_paths,labels,img_size=(224,224),transform=None,is_training=False,task='pneumonia'):
        if len(image_paths)!=len(labels): raise ValueError('Image-label mismatch')
        self.image_paths=image_paths; self.labels=labels; self.img_size=img_size
        self.is_training=is_training; self.task=task; self.custom=transform
    def __len__(self): return len(self.image_paths)
    def __getitem__(self,i):
        image=decode(self.image_paths[i])
        result=self.custom(image=image) if self.custom else transform(image,self.task,self.img_size,self.is_training)
        return result['image'],self.labels[i]
class BrainMRIDataset(Dataset):
    def __init__(self,image_paths,mask_paths,img_size=(256,256),transform=None,is_training=False):
        if len(image_paths)!=len(mask_paths): raise ValueError('Image-mask count mismatch')
        for image,mask in zip(image_paths,mask_paths):
            p=Path(image)
            if Path(mask)!=p.with_name(p.stem+'_mask.tif'): raise ValueError(f'Incorrect MRI pair: {image}, {mask}')
        self.image_paths=image_paths; self.mask_paths=mask_paths; self.img_size=img_size
        self.is_training=is_training; self.custom=transform
    def __len__(self): return len(self.image_paths)
    def __getitem__(self,i):
        image=decode(self.image_paths[i])
        with Image.open(self.mask_paths[i]) as im: mask=np.array(im)
        result=self.custom(image=image,mask=mask) if self.custom else transform(image,'brain',self.img_size,self.is_training,mask)
        return result['image'],result['mask']


class AdjacentBrainMRIDataset(BrainMRIDataset):
    def __init__(self, image_paths, mask_paths, img_size=(256, 256), is_training=False):
        super().__init__(image_paths, mask_paths, img_size, is_training=is_training)
        self.triplets = adjacent_paths(image_paths)

    def __getitem__(self, i):
        previous, center, following = self.triplets[i]
        image = decode(center)
        with Image.open(self.mask_paths[i]) as source:
            mask = np.array(source)
        angle = random.uniform(-10, 10) if self.is_training else None
        center_result = transform(image, 'brain', self.img_size, self.is_training, mask, rotation=angle)
        channels = {center: center_result['image']}
        for path in (previous, following):
            if path not in channels:
                neighbor = decode(path)
                if neighbor.shape != image.shape:
                    raise ValueError(f'MRI slice geometry differs within the scan: {path}')
                channels[path] = transform(neighbor, 'brain', self.img_size, self.is_training,
                                           rotation=angle)['image']
        return torch.cat([channels[path] for path in self.triplets[i]]), center_result['mask']
def get_val_transforms(img_size=(224,224),task='pneumonia'):
    return lambda **kwargs: transform(task=task,size=img_size,**kwargs)
def get_train_transforms(img_size=(224,224),task='pneumonia'):
    return lambda **kwargs: transform(task=task,size=img_size,training=True,**kwargs)
def get_segmentation_val_transforms(img_size=(256,256)): return get_val_transforms(img_size,'brain')
def get_segmentation_train_transforms(img_size=(256,256)): return get_train_transforms(img_size,'brain')
def create_dataloaders(task,data,batch_size=16,num_workers=0,pin_memory=True,use_weighted_sampling=False,img_size=None,generator=None,brain_context=False):
    if use_weighted_sampling: raise ValueError('Use weighted loss without simultaneous oversampling')
    img_size=tuple(img_size or ((256,256) if task=='brain' else (224,224)))
    loaders={}
    for split in ['train','val','calibration','test']:
        if split not in data or not data[split]['images']: continue
        subset=data[split]
        if task=='brain':
            dataset_type = AdjacentBrainMRIDataset if brain_context else BrainMRIDataset
            dataset=dataset_type(subset['images'],subset['masks'],img_size,is_training=split=='train')
        else: dataset=MedicalImageDataset(subset['images'],subset['labels'],img_size,is_training=split=='train',task=task)
        dataset.groups=subset.get('groups',[])
        loaders[split]=DataLoader(dataset,batch_size=batch_size,shuffle=split=='train',num_workers=0,pin_memory=pin_memory,drop_last=False,generator=generator)
    return loaders
