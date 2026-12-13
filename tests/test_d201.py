import sys
from pathlib import Path
import random
import unittest
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/study_v2'))
from d201_eval import chest, multiclass, prior
from d201_data import cohort, read, D121
from d201_mri_train import transform_slice
from preprocessing.preprocess import transform


class D201StudyTests(unittest.TestCase):
    def test_chest_ordinary_and_operating_are_separate(self):
        y=[0,0,1,1]
        rows=[dict(image_path=str(i),group_id=str(i)) for i in range(4)]
        scores={'dense':np.array([2.,-3.,3.,4.]).reshape(-1,1,1)}
        policies={'dense':dict(threshold=.9,temperature=1.)}
        m,_,_=chest(dict(rows=rows,labels=y),scores,policies,'val')
        self.assertEqual(m['dense']['ordinary']['fp'],1)
        self.assertEqual(m['dense']['operating']['fp'],0)
        self.assertEqual(m['dense']['operating']['tp'],2)

    def test_cached_mri_mask_and_image(self):
        rng=np.random.default_rng(2026)
        box=rng.integers(0,256,(256,256,4),dtype=np.uint8)
        box[:,:,3]=(box[:,:,3]>200).astype(np.uint8)*255
        for angle in (None,-7.86,9.1):
            ref=transform(box[:,:,:3].copy(),'brain',(256,256),angle is not None,
                          box[:,:,3].copy(),rotation=angle)
            torch.testing.assert_close(transform_slice(box,angle),(ref['image'],ref['mask']),rtol=0,atol=0)

    @unittest.skipUnless((D121/'skin/val-cases.npz').exists(),'local D121 reference required')
    def test_reproduce_archived_validation_on_identical_views(self):
        part=cohort('skin')['val']
        z=prior('skin','val',part)
        policies=read(D121/'skin/frozen.json')['policies']
        arms,a,_=multiclass('skin',part,dict(dense=z['dense_logits']),policies,{},'val')
        for k,baseline in [('dense','d121'),('preserve_B1','d121_preserve')]:
            self.assertEqual(arms[k]['operating'],arms[baseline]['operating'])
            np.testing.assert_array_equal(a[k+'_flags'],a[baseline+'_flags'])
        part['rows'][0],part['rows'][1]=part['rows'][1],part['rows'][0]
        with self.assertRaises(AssertionError):
            prior('skin','val',part)
