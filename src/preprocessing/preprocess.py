"""Shared versioned raster preprocessing for training, evaluation and inference."""
import random
import cv2
import numpy as np
from PIL import Image
import torch
VERSION='medical-raster-v3'
IMAGENET_MEAN=np.array([.485,.456,.406],np.float32)
IMAGENET_STD=np.array([.229,.224,.225],np.float32)
def contract(task,size):
    return {'version':VERSION,'task':task,'size':list(size),'resize':'aspect_preserving_zero_letterbox',
            'decode':'PIL_RGB_uint8_no_orientation_rewrite','normalization':'per_channel_nonzero_p1_p99' if task=='brain' else 'ImageNet',
            'channels':'source_three_sequence_RGB_order' if task=='brain' else ('grayscale_replicated' if task in {'pneumonia','oct'} else 'RGB'),
            'mask_interpolation':'nearest','quality_min_std':2.,'quality_min_range':10,'quality_min_side':32}
def validate_image(image,task,quality=False):
    if not isinstance(image,np.ndarray) or image.ndim!=3 or image.shape[2]!=3 or min(image.shape[:2])<32:
        raise ValueError('Expected an image at least 32 x 32 with three channels.')
    if not np.isfinite(image).all() or image.dtype!=np.uint8: raise ValueError('Expected finite uint8 pixels.')
    if quality and (float(image.std())<2 or int(image.max())-int(image.min())<10):
        raise ValueError('Abstained: blank or very low contrast input. Supply an original image.')
    if quality and task in {'pneumonia','oct'} and np.mean(np.abs(image[:,:,0].astype(float)-image[:,:,2]))>8:
        raise ValueError('Abstained: color input is incompatible with the grayscale input contract.')
    # Repeated MRI channels occur in 131 training images; equality is not a modality test.
def decode(path):
    with Image.open(path) as im:
        if getattr(im,'n_frames',1)!=1: raise ValueError(f'Multi-frame raster is unsupported: {path}')
        im.load()
        if im.mode not in ['L','RGB','RGBA']: raise ValueError(f'Unsupported raster mode {im.mode}: {path}')
        return np.asarray(im.convert('RGB')).copy()
def letterbox(image,size,nearest=False):
    h,w=image.shape[:2]; th,tw=size
    scale=min(th/h,tw/w); nh,nw=max(1,round(h*scale)),max(1,round(w*scale))
    resized=cv2.resize(image,(nw,nh),interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR)
    top,left=(th-nh)//2,(tw-nw)//2
    output=np.zeros((th,tw)+image.shape[2:],dtype=image.dtype)
    output[top:top+nh,left:left+nw]=resized
    return output,(top,left,nh,nw)
def restore_map(array,shape,size,nearest=False):
    h,w=shape[:2]; th,tw=size
    scale=min(th/h,tw/w); nh,nw=max(1,round(h*scale)),max(1,round(w*scale))
    top,left=(th-nh)//2,(tw-nw)//2
    return cv2.resize(array[top:top+nh,left:left+nw],(w,h),interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR)
def transform(image,task,size,training=False,mask=None,*,rotation=None):
    validate_image(image,task)
    if mask is not None:
        if mask.ndim!=2 or mask.shape!=image.shape[:2] or not set(np.unique(mask)).issubset({0,1,255}):
            raise ValueError('Mask must be binary and match image geometry.')
        mask=(mask>0).astype(np.float32)
    image,_=letterbox(image,size)
    if mask is not None: mask,_=letterbox(mask,size,nearest=True)
    if training:
        # No X-ray flips or cropping; no CLAHE, hair removal, or elastic MRI warps.
        if task=='skin' and random.random()<.5: image=np.flip(image,1).copy()
        angle = rotation if rotation is not None else random.uniform(-5 if task=='pneumonia' else -10,
                                                                     5 if task=='pneumonia' else 10)
        matrix=cv2.getRotationMatrix2D((size[1]/2,size[0]/2),angle,1.)
        image=cv2.warpAffine(image,matrix,(size[1],size[0]),flags=cv2.INTER_LINEAR)
        if mask is not None: mask=cv2.warpAffine(mask,matrix,(size[1],size[0]),flags=cv2.INTER_NEAREST)
        if task!='brain': image=np.clip(image.astype(float)*random.uniform(.95,1.05)+random.uniform(-4,4),0,255).astype(np.uint8)
    if task in {'pneumonia','oct'}: image=np.repeat(cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)[:,:,None],3,axis=2)
    array=image.astype(np.float32)/255
    if task=='brain':
        for c in range(3):
            channel=array[:,:,c]; nonzero=channel[channel>0]
            if len(nonzero):
                lo,hi=np.percentile(nonzero,[1,99])
                array[:,:,c]=np.where(channel>0,np.clip((channel-lo)/max(hi-lo,1e-6),0,1),0)
    else: array=(array-IMAGENET_MEAN)/IMAGENET_STD
    tensor=torch.from_numpy(np.ascontiguousarray(array.transpose(2,0,1)))
    if not torch.isfinite(tensor).all(): raise ValueError('Nonfinite transformed pixels')
    return {'image':tensor, **({'mask':torch.from_numpy(mask.copy()).unsqueeze(0)} if mask is not None else {})}
def denormalize_torch(tensor,task='pneumonia'):
    a=tensor.detach().cpu().numpy()
    if task=='brain': return a.clip(0,1)
    shape=(1,3,1,1) if a.ndim==4 else (3,1,1)
    return (a*IMAGENET_STD.reshape(shape)+IMAGENET_MEAN.reshape(shape)).clip(0,1)
def preprocess_single_image(image,target_size=(224,224),apply_clahe=False,task='pneumonia'):
    if apply_clahe: raise ValueError('CLAHE is outside the preprocessing contract')
    return transform(image,task,target_size)['image'].permute(1,2,0).numpy()[None]
