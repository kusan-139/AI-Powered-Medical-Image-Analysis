import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'src')]

from dashboard.app import create_app
from data.manifests import CLASSES, VERSION, digest, write_json
from evaluation.oct_release import completed_status, reviewed_report, passes
from mri_misses import measure, targets3d
from operating_points import chest_threshold, edge_image, index_lesions
from preprocessing.preprocess import letterbox


class ResearchPointsTests(unittest.TestCase):
    def test_inclusive_threshold_and_identical_anatomy(self):
        y = np.array([1]*100+[0]*2)
        scores = np.r_[np.arange(100)/100,[.8,.9]]
        t = chest_threshold(y,scores)
        self.assertEqual(t,.02)
        im = np.arange(32*46*3,dtype=np.uint8).reshape(32,46,3)
        boxed,(top,left,h,w) = letterbox(im,[224,224])
        edge = edge_image(im,[224,224])
        np.testing.assert_array_equal(edge[top:top+h,left:left+w],boxed[top:top+h,left:left+w])

    def test_first_lesion_image_is_order_invariant(self):
        rows = [dict(lesion_id='A',image_id=x) for x in ['z','a']]
        self.assertEqual(index_lesions(rows), [rows[1]])
        self.assertEqual(index_lesions(rows[::-1]), [rows[1]])

    def test_external_manifest_rejects_exact_and_linked_images(self):
        from data.manifests import inspect_image
        from research_manifest import external_rows, exclusions
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/'x.png'
            Image.fromarray(np.random.default_rng(4).integers(0,255,(64,64),dtype='uint8')).save(path)
            row = dict(participant_id='p1',image_id='im1',image_path='x.png',source='clinic',
                       reference='read',linkage_review='verified_disjoint',age_years=8,frontal=True)
            row['class'] = 'Normal'
            manifest = root/'study.jsonl'
            manifest.write_text(json.dumps(row)+'\n'+json.dumps({'exclusion_reason':'lateral'}))
            with patch('research_manifest.sources',return_value=[]):
                self.assertEqual(len(external_rows('pneumonia',manifest)),1)
                self.assertEqual(exclusions(manifest)['excluded'],1)
            historical = dict(inspect_image(path),participant_id='another',image_path='old.png')
            with patch('research_manifest.sources',return_value=[historical]):
                with self.assertRaisesRegex(ValueError,'exact duplicate'):
                    external_rows('pneumonia',manifest)

    def test_slice_gaps_and_nonoverlapping_foreground(self):
        ref = np.zeros((3,8,8),bool)
        ref[:,0,0] = True
        pred = np.zeros_like(ref)
        pred[1,0,0] = pred[2,2,2] = True
        ids,size = targets3d(ref,[1,2,4])
        r = measure(pred,ref,ids,size)
        self.assertEqual((r['lesions'],r['missed'],r['missed_small'],r['missed_scans']), (2,1,1,0))
        self.assertEqual((r['empty_positive'],r['nonempty_no_overlap']), (1,1))

    def test_budget_and_smoke_are_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            write_json(run/'history.json',[dict(epoch=1,val_metric=.9)])
            for status in ['smoke only','interrupted before convergence: epoch budget','running']:
                write_json(run/'status.json',{'status':status})
                with self.assertRaises(ValueError):
                    completed_status(run)

    def test_oct_missing_mismatched_and_unapproved_reports(self):
        from evaluation import oct_release
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root/'oct_best.pt'
            checkpoint.write_bytes(b'fixture model')
            names = CLASSES['oct']
            from evaluation.validated_metrics import calibration_metrics
            calibration=calibration_metrics(np.arange(4),.96*np.eye(4)+.01)
            per_class = {c:dict(support=1,precision=1.,recall=1.,f1=1.,
                                recall_interval=dict(lower=1.,upper=1.,groups=1)) for c in names}
            report = dict(task='oct',pipeline_version=VERSION,manifest_sha256='manifest',
                          checkpoint_sha256=digest(checkpoint),class_names=names,n_samples=4,
                          confusion_matrix=np.eye(4,dtype=int).tolist(),per_class=per_class,
                          row_normalized_confusion_matrix=np.eye(4).tolist(),
                          training_status=dict(status='validation early stopping'),raw=dict(calibration=calibration),calibration=calibration)
            bad = copy.deepcopy(report)
            bad['confusion_matrix'][0] = [0,1,0,0]
            self.assertFalse(passes(bad))
            incomplete=copy.deepcopy(report)
            incomplete['calibration']['reliability_bins']=[{'count':4}]
            self.assertFalse(passes(incomplete))
            stage = root/'stage.json'
            write_json(stage,report)
            dest = root/'outputs/reports'/f'oct_eval_{digest(stage)}.json'
            meta = dict(report_sha256=digest(stage),checkpoint_sha256=digest(checkpoint),
                        manifest_sha256='manifest',pipeline_version=VERSION,review_decision='approved')
            with patch.object(oct_release,'ROOT',root), patch.object(oct_release,'load_manifest_audit',return_value={'sha256':'manifest'}):
                with self.assertRaises(ValueError):
                    reviewed_report(checkpoint,meta)
                write_json(dest,report)
                self.assertEqual(reviewed_report(checkpoint,meta),report)
                with self.assertRaises(ValueError):
                    reviewed_report(checkpoint,dict(meta,review_decision='pending'))
                dest.write_text('{}')
                with self.assertRaises(ValueError):
                    reviewed_report(checkpoint,meta)
                write_json(dest,report)
                checkpoint.write_bytes(b'changed model')
                with self.assertRaises(ValueError):
                    reviewed_report(checkpoint,meta)
                write_json(root/'oct_model.json',meta)
                from inference.predictor import Predictor
                with self.assertRaisesRegex(ValueError,'Matching approved OCT'):
                    Predictor('oct',checkpoint)
                with patch('dashboard.app.MODEL_DIR',root):
                    client = create_app().test_client()
                    self.assertEqual(client.get('/api/evaluate/oct').status_code,404)
                    stream = io.BytesIO()
                    Image.fromarray(np.tile(np.arange(64,dtype='uint8'),(64,1))).save(stream,format='PNG')
                    stream.seek(0)
                    response = client.post('/api/predict',data={'task':'oct','file':(stream,'scan.png')})
                    self.assertEqual(response.status_code,503)

    def test_unpublished_oct_upload_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp, patch('dashboard.app.MODEL_DIR',Path(tmp)):
            client = create_app().test_client()
            rng = np.random.default_rng(12)
            image = Image.fromarray(rng.integers(0,255,size=(64,64),dtype='uint8'))
            stream = io.BytesIO()
            image.save(stream,format='PNG')
            stream.seek(0)
            reply = client.post('/api/predict',data={'task':'oct','file':(stream,'scan.png')})
            self.assertEqual(reply.status_code,503)
            self.assertEqual(client.get('/api/evaluate/oct').status_code,404)
            self.assertFalse(client.get('/api/models').get_json()['oct']['trained'])

    def test_full_oct_evaluation_stages_before_publication(self):
        import torch
        from contextlib import ExitStack
        from evaluation import evaluator, oct_release
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as patches:
            root = Path(tmp)
            run = root/'run'
            status = dict(status='validation early stopping',last_complete_epoch=2,best_epoch=1,best_metric=.9)
            write_json(run/'status.json',status)
            write_json(run/'history.json',[dict(epoch=1,val_metric=.9),dict(epoch=2,val_metric=.8)])
            write_json(root/'docs/OPERATING_POINTS_V1.md',{'protocol':'fixture'})
            (run/'best.pt').write_bytes(b'selected fixture')
            calibration = dict(temperature=1.,source_checkpoint_sha256=digest(run/'best.pt'))
            write_json(run/'calibration.json',calibration)
            cfg = dict(backbone='fixture',input_size=[32,32],class_names=CLASSES['oct'],
                       preprocessing={'fixture':True},calibration=calibration)
            torch.save(dict(task_config=cfg,training_status=status,source_checkpoint_sha256=digest(run/'best.pt')),
                       run/'candidate.pt')
            y = np.arange(4)
            dataset = dict(test=dict(groups=list('abcd')),train=dict(labels=y),manifest_sha256='fixture')
            patches.enter_context(patch('training.trainer.run_directory',return_value=run))
            patches.enter_context(patch.object(evaluator,'ROOT',root))
            patches.enter_context(patch.object(oct_release,'ROOT',root))
            patches.enter_context(patch.object(oct_release,'load_manifest_audit',return_value={'sha256':'fixture'}))
            patches.enter_context(patch.object(evaluator,'load_model',return_value=(None,cfg)))
            patches.enter_context(patch.object(evaluator,'load_data',return_value=dataset))
            patches.enter_context(patch.object(evaluator,'create_dataloaders',return_value={'test':None}))
            patches.enter_context(patch.object(evaluator,'collect',return_value=(10*np.eye(4),y)))
            with patch('training.trainer.run_directory',side_effect=AssertionError('escaped experiment')):
                report = evaluator.run_full_evaluation('oct',output_dir=run)
            self.assertTrue(report['meets_research_criteria'])
            self.assertFalse((root/'models/saved').exists())
            self.assertFalse((root/'outputs/reports').exists())
            with self.assertRaises(ValueError):
                oct_release.publish('wrong digest')
            oct_release.publish(digest(run/'evaluation.json'))
            published = root/'models/saved/oct_best.pt'
            self.assertEqual(reviewed_report(published),json.loads((run/'evaluation.json').read_text()))
            (root/'outputs/reports'/f"oct_eval_{digest(run/'evaluation.json')}.json").unlink()
            with self.assertRaises(ValueError):
                reviewed_report(published)
