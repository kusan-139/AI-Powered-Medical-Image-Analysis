"""Focused regression checks. Run: python -m unittest discover -s tests -v."""
import copy
import io
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import torch
from PIL import Image
from data.manifests import load_manifest,load_data,validate_rows,UnionFind,PAIRS
from data.datasets import BrainMRIDataset,MedicalImageDataset
from preprocessing.preprocess import transform,decode,validate_image,contract,letterbox,restore_map
from preprocessing.image_io import read_image
from training.stopping import EarlyStopping
from training.trainer import Trainer,segmentation_loss,rng_state,restore_rng
from evaluation.validated_metrics import segmentation_metrics,fit_temperature,probabilities,calibration_metrics
from models.checkpoint import validate_config

class PipelineTests(unittest.TestCase):
    def test_provider_duplicate_and_patient_link_reserves_test(self):
        from data.provider_sources import group_and_split

        def record(name, label, patient, split, pixel=None):
            return {'image_path': name, 'label': label, 'participant_id': patient,
                    'original_split': split, 'split': split, 'sha256': name,
                    'pixel_sha256': pixel or name, 'exclusion_reason': None}

        source = [record(f'train/{label}/{i}', label, f'{label}-{i}', 'train')
                  for label in (0, 1) for i in range(20)]
        source += [record('test/normal', 0, 'test-a', 'test', 'shared-pixels'),
                   record('test/pneumonia', 1, 'test-b', 'test'),
                   record('test/pneumonia-copy', 1, 'test-b', 'test', 'test/pneumonia'),
                   record('train/exact-duplicate', 0, 'linked-patient', 'train', 'shared-pixels'),
                   record('train/different-label', 1, 'linked-patient', 'train')]
        rebuilt = copy.deepcopy(source)
        group_and_split('pneumonia', source)
        group_and_split('pneumonia', rebuilt)
        self.assertEqual(source, rebuilt)
        audited = {row['image_path']: row for row in source}
        self.assertEqual(audited['test/normal']['split'], 'test')
        self.assertEqual(audited['test/pneumonia-copy']['exclusion_reason'], 'exact_pixel_duplicate')
        self.assertEqual(audited['train/exact-duplicate']['exclusion_reason'], 'group_overlaps_source_test')
        self.assertEqual(audited['train/different-label']['exclusion_reason'], 'group_overlaps_source_test')

    def test_mri_neighbors_numeric_order_and_gap(self):
        from data.mri_context import adjacent_paths

        paths = [Path(name) for name in (
            'scan_a/scan_a_10.tif', 'scan_a/scan_a_1.tif',
            'scan_a/scan_a_9.tif', 'scan_b/scan_b_2.tif',
        )]
        ten, one, nine, other = paths
        self.assertEqual(adjacent_paths(paths), [(nine, ten, ten), (one, one, one),
                                               (nine, nine, ten), (other, other, other)])
        with self.assertRaisesRegex(ValueError, 'Duplicate numeric slice'):
            adjacent_paths([one, Path('scan_a/scan_a_01.tif')])

    def test_mri_triplet_center_tensor_and_mask(self):
        from data.datasets import AdjacentBrainMRIDataset

        val = load_data('brain')['val']
        standard = BrainMRIDataset(val['images'], val['masks'])
        triplet = AdjacentBrainMRIDataset(val['images'], val['masks'])
        index = next(i for i, paths in enumerate(triplet.triplets) if len(set(paths)) == 3)
        image, mask = triplet[index]
        baseline_image, baseline_mask = standard[index]
        self.assertEqual(image.shape, (9, 256, 256))
        torch.testing.assert_close(image[3:6], baseline_image, rtol=0, atol=0)
        torch.testing.assert_close(mask, baseline_mask, rtol=0, atol=0)

    def test_mri_triplet_joint_training_geometry(self):
        from data.datasets import AdjacentBrainMRIDataset

        with tempfile.TemporaryDirectory() as directory:
            scan = Path(directory) / 'scan'
            scan.mkdir()
            mask = np.zeros((64, 64), dtype=np.uint8)
            mask[10:50, 20:44] = 255
            pixels = np.repeat(mask[:, :, None], 3, axis=2)
            images, masks = [], []
            for number in (1, 2, 3):
                image_path = scan / f'scan_{number}.tif'
                mask_path = scan / f'scan_{number}_mask.tif'
                Image.fromarray(pixels).save(image_path)
                Image.fromarray(mask).save(mask_path)
                images.append(str(image_path))
                masks.append(str(mask_path))
            dataset = AdjacentBrainMRIDataset(images, masks, (64, 64), is_training=True)
            with patch('data.datasets.random.uniform', return_value=9.0):
                tensor, target = dataset[1]
            torch.testing.assert_close(tensor[:3], tensor[3:6], rtol=0, atol=0)
            torch.testing.assert_close(tensor[6:], tensor[3:6], rtol=0, atol=0)
            marked = tensor[3] > .5
            reference = target[0] > .5
            self.assertGreater(float((marked & reference).sum() / (marked | reference).sum()), .95)

    def test_partial_skin_freezes_backbone_and_running_stats(self):
        from models.cnn_classifier import MedicalClassifier

        model = MedicalClassifier('efficientnet_b1', 7, pretrained=False)
        trainer = Trainer.__new__(Trainer)
        trainer.model = model
        trainer.skin_tail = tuple(model.backbone.blocks[-2:])
        tail_ids = {id(param) for stage in trainer.skin_tail for param in stage.parameters()}
        for completed_epochs in (0, 2, 3, 4):
            trainer.epoch = completed_epochs
            model.train()
            trainer.set_skin_training_phase()
            active = {id(param) for param in model.backbone.parameters() if param.requires_grad}
            self.assertEqual(active, tail_ids if completed_epochs >= 3 else set())
            self.assertFalse(model.backbone.bn1.training)
            self.assertTrue(model.classifier.training)
            for stage in trainer.skin_tail:
                self.assertEqual(stage.training, completed_epochs >= 3)

    def test_skin_nll_tie_break_does_not_change_stopping(self):
        trainer = Trainer.__new__(Trainer)
        trainer.stop = EarlyStopping(min_delta=.002)
        trainer.selection_frontier = []
        trainer.cfg = {}
        trainer.task = 'skin'
        trainer.out = Path('unused')
        trainer.model = torch.nn.Linear(1, 1)
        with patch('training.trainer.atomic_save'):
            for epoch, (f1, nll) in enumerate([(0.710, 0.70), (0.711, 1.30), (0.7125, 1.10)], 1):
                trainer.epoch = epoch
                trainer.update_selection_frontier({'epoch':epoch, 'val_metric':f1, 'val_nll':nll})
                winner = min(trainer.selection_frontier, key=lambda row: row['nll'])
                self.assertEqual(winner['epoch'], 1 if epoch < 3 else 3)
        self.assertEqual(trainer.stop.best_epoch, 0)

    def test_transitive_groups(self):
        uf=UnionFind(['a','b','c']); uf.join('a','b'); uf.join('c','b')
        self.assertEqual(uf.find('a'),uf.find('c'))
    def test_published_duplicate_separation(self):
        rows,_=load_manifest('skin'); lookup={r['image_id']:r for r in rows}
        for a,b in PAIRS:
            x,y=lookup['ISIC_'+a],lookup['ISIC_'+b]
            self.assertEqual(x['group_id'],y['group_id'])
            if 'excluded' not in [x['split'],y['split']]: self.assertEqual(x['split'],y['split'])
        corrupted=copy.deepcopy(rows)
        members=[r for r in corrupted if r['group_id']==lookup['ISIC_0027820']['group_id'] and r['split']!='excluded']
        members[0]['split']='test'
        with self.assertRaises(ValueError): validate_rows(corrupted,'skin')
    def test_dermoscopy_identifier_overlap_rejected(self):
        rows, _ = load_manifest('skin')
        train = next(row for row in rows if row['split'] == 'train')
        test = next(row for row in rows if row['split'] == 'test')
        for field, message in [('image_id', 'image_id'), ('lesion_id', 'lesion_id crosses splits')]:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                modified = [dict(row, **{field: train[field]}) if row is test else row for row in rows]
                validate_rows(modified, 'skin')

    def test_missing_and_wrong_mask_pair(self):
        data=load_data('brain')['train']
        with self.assertRaises(ValueError): BrainMRIDataset(data['images'][:2],list(reversed(data['masks'][:2])))
        with self.assertRaises(ValueError): BrainMRIDataset(data['images'][:2],data['masks'][:1])
    def test_synchronized_geometry(self):
        mask=np.zeros((80,96),np.uint8); mask[20:60,30:70]=255
        image=np.repeat(mask[:,:,None],3,axis=2)
        random.seed(15); result=transform(image,'brain',(128,128),True,mask)
        pred=result['image'][0]>.5; target=result['mask'][0]>.5
        # Linear image vs nearest mask interpolation may differ at the one-pixel boundary.
        self.assertGreater(float((pred&target).sum()/((pred|target).sum())),.95)
        self.assertLess(float((torch.nonzero(pred).float().mean(0)-torch.nonzero(target).float().mean(0)).abs().max()),1.)
        self.assertEqual(set(torch.unique(result['mask']).tolist()),{0.,1.})
    def test_inference_dataset_contract(self):
        from inference.predictor import Predictor
        for task in ['pneumonia','skin','brain']:
            data=load_data(task)['test']; size=(256,256) if task=='brain' else (224,224)
            ds=BrainMRIDataset(data['images'][:1],data['masks'][:1],size) if task=='brain' else MedicalImageDataset(data['images'][:1],data['labels'][:1],size,task=task)
            predictor=Predictor.__new__(Predictor); predictor.task=task; predictor.img_size=size; predictor.device=torch.device('cpu')
            image=read_image(Path(data['images'][0]).read_bytes(),Path(data['images'][0]).name)
            torch.testing.assert_close(ds[0][0],predictor._preprocess(image)[0],rtol=0,atol=0)
    def test_invalid_inputs(self):
        for task in ['pneumonia','skin','brain','oct']:
            for level in [0,128,255]:
                with self.assertRaises(ValueError): validate_image(np.full((64,64,3),level,np.uint8),task,True)
        with self.assertRaises(ValueError): read_image(b'not an image','image.png')
        with self.assertRaises(ValueError): transform(np.full((40,40,3),np.nan),'skin',(32,32))
        with self.assertRaises(ValueError): read_image(b'junk','image.dcm')
    def test_repeated_mri_channels_are_valid_source_format(self):
        # Observed in training data: identical channels are not evidence of wrong modality.
        channel=np.tile(np.arange(64,dtype=np.uint8)*4,(64,1))
        image=np.repeat(channel[:,:,None],3,axis=2)
        validate_image(image,'brain',quality=True)
    def test_multiframe_input_is_not_silently_truncated(self):
        buffer=io.BytesIO()
        first=Image.new('RGB',(64,64),'black'); second=Image.new('RGB',(64,64),'white')
        first.save(buffer,format='TIFF',save_all=True,append_images=[second])
        with self.assertRaises(ValueError): read_image(buffer.getvalue(),'volume.tif')
    def test_early_stop_min_delta_warmup_resume(self):
        stop=EarlyStopping(patience=6,min_delta=.01,min_epochs=4)
        self.assertEqual(stop.update(.5,1),(True,False))
        self.assertEqual(stop.update(.505,2),(False,False)); self.assertEqual(stop.bad_epochs,0)
        stop.update(.49,4); self.assertEqual(stop.bad_epochs,1)
        self.assertEqual(stop.update(.52,5),(True,False)); self.assertEqual(stop.bad_epochs,0)
        resumed=EarlyStopping(**stop.state_dict())
        for epoch in range(6,12): self.assertEqual(stop.update(.521,epoch),resumed.update(.521,epoch))
        self.assertEqual(stop.bad_epochs,6)
    def test_scheduler_has_time_to_reduce(self):
        param=torch.nn.Parameter(torch.tensor(1.)); opt=torch.optim.AdamW([param],lr=.001)
        schedule=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',patience=2,threshold=.002,threshold_mode='abs',factor=.5)
        stop=EarlyStopping(patience=8,min_epochs=6)
        for epoch in range(1,10):
            _,done=stop.update(.5,epoch); schedule.step(.5)
        self.assertLess(opt.param_groups[0]['lr'],.001); self.assertFalse(done)
    def test_empty_masks_and_finite_loss(self):
        counts=np.array([[0,0,0,100],[0,0,5,100],[0,3,0,100],[5,5,5,100]])
        result=segmentation_metrics(counts,['a','b','c','d'])
        self.assertEqual(result['dice'],.5); self.assertEqual(result['positive_slices_empty_prediction'],1)
        self.assertEqual(result['negative_slices_with_false_positive'],1)
        z=torch.zeros(2,1,16,16,requires_grad=True); loss=segmentation_loss(z,torch.zeros_like(z)); loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all()); self.assertGreater(z.grad.mean(),0)
    def test_calibration_reduces_development_nll(self):
        z=np.array([[-12],[12],[-12],[12]],float); y=np.array([0,1,1,0])
        temperature=fit_temperature(z,y)
        self.assertGreater(temperature,1)
        self.assertLess(calibration_metrics(y,probabilities(z,temperature))['nll'],calibration_metrics(y,probabilities(z))['nll'])
    def test_checkpoint_mapping_contract_calibration(self):
        _,audit=load_manifest('skin'); cfg={'class_names':audit['classes'],'input_size':[224,224],'preprocessing':contract('skin',[224,224]),
            'manifest_sha256':audit['sha256'],'threshold':.5,'calibration':{'temperature':2.,'split':'calibration','manifest_sha256':audit['sha256']}}
        cfg['calibration']['source_checkpoint_sha256']='a'*64
        ck={'pipeline_version':'repair-v3','task':'skin','task_config':cfg,'source_checkpoint_sha256':'a'*64}
        validate_config('skin',ck)
        for field,value in [('class_names',list(reversed(audit['classes']))),('calibration',{}),('preprocessing',{}),('manifest_sha256','wrong')]:
            broken=copy.deepcopy(ck); broken['task_config'][field]=value
            with self.assertRaises(ValueError): validate_config('skin',broken)
        with self.assertRaises(ValueError): validate_config('skin',{})
        broken=copy.deepcopy(ck); broken['task_config']['calibration']['source_checkpoint_sha256']='b'*64
        with self.assertRaises(ValueError): validate_config('skin',broken)
    def test_rng_restore(self):
        state=rng_state(); a=(random.random(),np.random.rand(),torch.rand(3))
        restore_rng(state); b=(random.random(),np.random.rand(),torch.rand(3))
        self.assertEqual(a[0],b[0]); self.assertEqual(a[1],b[1]); self.assertTrue(torch.equal(a[2],b[2]))
    def test_letterbox_inverse(self):
        image=np.ones((64,128),np.uint8); boxed,_=letterbox(image,(128,128),True)
        self.assertTrue(np.array_equal(image,restore_map(boxed,image.shape,(128,128),True)))
    def test_training_resume_matches_uninterrupted(self):
        from contextlib import redirect_stdout
        from training.trainer import Trainer
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); images=[]; masks=[]
            rng=np.random.default_rng(4)
            for i in range(4):
                image=root/f'TCGA_A_1_20000101_{i}.tif'; mask=root/f'TCGA_A_1_20000101_{i}_mask.tif'
                Image.fromarray(rng.integers(0,256,(32,32,3),dtype=np.uint8)).save(image)
                target=np.zeros((32,32),np.uint8)
                if i%2: target[10:20,10:20]=255
                Image.fromarray(target).save(mask); images.append(str(image)); masks.append(str(mask))
            subset={'images':images,'masks':masks,'labels':[0,1,0,1],'groups':['a','a','b','b'],'rows':[]}
            data={'class_names':['Background','Tumor'],'manifest_sha256':'fixture','train':subset,'val':subset,'test':subset,
                  'calibration':{'images':[],'labels':[],'masks':[],'groups':[],'rows':[]}}
            cfg={'seed':42,'model':{'pretrained':False},'training':{'epochs':2,'mixed_precision':False},
                 'tasks':{'brain':{'backbone':'fixture','input_size':[32,32],'batch_size':2,'num_classes':1}}}
            for name in ['continuous','resumed','failure']: (root/name/'src').mkdir(parents=True)
            with patch('training.trainer.load_data',return_value=data), patch('training.trainer.build_model',side_effect=lambda *a:torch.nn.Conv2d(3,1,1)), patch('torch.cuda.is_available',return_value=False), redirect_stdout(io.StringIO()):
                with patch('training.trainer.ROOT',root/'continuous'):
                    Trainer('brain',config=cfg).run()
                with patch('training.trainer.ROOT',root/'resumed'):
                    partial=copy.deepcopy(cfg); partial['training']['epochs']=1
                    Trainer('brain',config=partial).run()
                    partial['training']['epochs']=2
                    partial['training']['resume']=str(root/'resumed/models/runs/repair-v3/brain/latest.pt')
                    Trainer('brain',config=partial).run()
                with patch('training.trainer.ROOT',root/'failure'),patch.object(Trainer,'pass_loader',side_effect=MemoryError('simulated allocation failure')):
                    with self.assertRaises(MemoryError): Trainer('brain',config=cfg).run()
                    failure=json.loads((root/'failure/models/runs/repair-v3/brain/status.json').read_text())
                    self.assertIn('failure: MemoryError',failure['status'])
                    self.assertEqual(failure['last_complete_epoch'],0)
            a=torch.load(root/'continuous/models/runs/repair-v3/brain/latest.pt',weights_only=True)
            b=torch.load(root/'resumed/models/runs/repair-v3/brain/latest.pt',weights_only=True)
            for key,value in a['model_state_dict'].items(): torch.testing.assert_close(value,b['model_state_dict'][key],rtol=0,atol=0)
            self.assertEqual(a['early_stopping'],b['early_stopping']); self.assertEqual(a['scheduler'],b['scheduler'])
            self.assertEqual(a['total_steps'],b['total_steps'])
            self.assertTrue(torch.equal(a['sampler_generator'],b['sampler_generator']))
            for parameter,state in a['optimizer']['state'].items():
                for key,value in state.items(): torch.testing.assert_close(value,b['optimizer']['state'][parameter][key],rtol=0,atol=0)

if __name__=='__main__': unittest.main()
