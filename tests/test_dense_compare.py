import random
from pathlib import Path
import sys
import unittest
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/study_v2'))
from dense_train import augment, raster, IMAGENET_MEAN, IMAGENET_STD
from dense_compare import apply_rule, fit_review, paired, skin_scores
from preprocessing.preprocess import letterbox,transform


class DenseCompareTests(unittest.TestCase):
    def test_cached_geometry_and_augmentation(self):
        rng=np.random.default_rng(42)
        state=random.getstate()
        try:
            torch.set_num_threads(2)
            for task in ('skin','oct'):
                image=rng.integers(0,256,(375,591,3),dtype=np.uint8)
                if task=='oct':
                    image=np.repeat(image[:,:,:1],3,axis=2)
                box=letterbox(image,(224,224))[0]
                for seed in (1,2,42,101):
                    random.seed(seed)
                    ref=transform(image,task,(224,224),True)['image'].permute(1,2,0).numpy()
                    random.seed(seed)
                    x=raster(box[:,:,0] if task=='oct' else box,augment(task))
                    if task=='oct':
                        x=np.repeat(x[:,:,None],3,2)
                    np.testing.assert_array_equal((x.astype(np.float32)/255-IMAGENET_MEAN)/IMAGENET_STD,ref)
        finally:
            random.setstate(state)

    def test_mandatory_and_rotation_scores(self):
        y=np.r_[4,4,np.full(10,5)]
        z=np.zeros((12,4,7))
        z[:,:,5]=5
        z[0,0,4]=6
        z[1,1:,4]=7
        baseline=np.zeros(len(y),bool)
        baseline[2]=True
        policy=fit_review(y,z,1.,baseline)
        self.assertTrue(policy['feasible'])
        _,flags=apply_rule('skin',z,policy,baseline)
        np.testing.assert_array_equal(np.flatnonzero(flags),[0,1,2])
        self.assertTrue(skin_scores(z,1.)[0]<policy['threshold'])
        baseline[3]=True
        self.assertFalse(fit_review(y,z,1.,baseline)['feasible'])

    def test_equal_counts_can_mask_discordance(self):
        y=np.repeat(np.arange(4),8)
        p=np.eye(4)[y]
        a,b=p.copy(),p.copy()
        a[16],b[17]=p[0],p[0]
        arrays=dict(y=y,group=np.arange(len(y)),a_p=a,b_p=b,
                    a_flags=a.argmax(1)==2,b_flags=b.argmax(1)==2)
        result=paired(arrays,'a','b')
        self.assertEqual(result['counts']['recovered'],1)
        self.assertEqual(result['counts']['new_misses'],1)
        self.assertEqual(result['delta']['target_recall']['value'],0)
