import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from dashboard.app import create_app
from inference.predictor import Predictor
from inference.selection import load_selected, selection
from models.checkpoint import load_model


class ResearchSelectionTests(unittest.TestCase):
    def test_withholding_precedes_checkpoint_access(self):
        with patch('inference.selection.load_model',side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError,'Withheld'):
                load_selected('oct','cpu')
        client = create_app(offline=True).test_client()
        self.assertEqual(client.get('/api/evaluate/oct').status_code,404)
        self.assertFalse(client.get('/api/models').json['oct']['trained'])

    def test_changed_policy_or_weights_stop_loading(self):
        with patch('inference.selection.SELECTION') as path:
            path.read_bytes.return_value = b'{"threshold":0.5}'
            with self.assertRaisesRegex(ValueError,'policy changed'):
                selection()
        with self.assertRaisesRegex(ValueError,'digest mismatch'):
            load_model('pneumonia', Path(__file__), 'cpu', expected_sha256='0'*64)

    def test_ordinary_call_and_operating_decision_are_separate(self):
        for task, logits in [('pneumonia',[[2.]]), ('skin',[[0.,0.,0.,0.,0.,1.,0.]])]:
            spec = selection()['tasks'][task]
            from data.manifests import CLASSES
            cfg = dict(input_size=[224,224],class_names=CLASSES[task],calibration=spec['policy'])
            seen = []
            def model(x):
                seen.append(x)
                return torch.tensor(logits)
            with patch('inference.selection.load_selected',return_value=(model,cfg,spec)), \
                    patch('inference.predictor.validate_image'):
                predictor = Predictor(task, offline=True)
                x = torch.arange(4).reshape(1,1,2,2)
                with patch.object(predictor,'_preprocess',return_value=x):
                    result = predictor.predict_image(None)
                if task == 'pneumonia':
                    self.assertEqual(result['class'],'Pneumonia')
                    self.assertFalse(result['pneumonia_alert'])
                else:
                    self.assertEqual(result['class'],'nv')
                    self.assertTrue(result['melanoma_review'])
                    self.assertEqual(len(seen),4)
                    for i,view in enumerate(seen):
                        torch.testing.assert_close(view,x.rot90(i,(-2,-1)))

    def test_dashboard_selected_profiles(self):
        cli = create_app(offline=True).test_client()
        page = cli.get('/').get_data(as_text=True)
        self.assertIn('DenseNet-201',page)
        self.assertIn('Offline research',page)
        self.assertIn('Published models',create_app().test_client().get('/').get_data(as_text=True))

    @unittest.skipUnless(all((ROOT/'data/raw'/name).is_dir() for name in
                             ('chest_xray_v2','skin_lesion','brain_mri','OCT')), 'requires restored research datasets')
    def test_selected_model_api(self):
        client = create_app(offline=True).test_client()
        for task, spec in selection()['tasks'].items():
            with self.subTest(task=task):
                sample = client.get('/api/sample/'+task)
                self.assertEqual(sample.status_code,200)
                data = sample.get_data()
                sample.close()
                response = client.post('/api/predict',data=dict(task=task,file=(io.BytesIO(data),'input.png')))
                if task=='oct':
                    self.assertEqual(response.status_code,503)
                    continue
                self.assertEqual(response.status_code,200,response.json.get('error'))
                result = response.json
                self.assertEqual(result['checkpoint_sha256'],spec['sha256'])
                self.assertEqual(result['model'],spec['backbone'])
                self.assertTrue(result['mask_b64' if task=='brain' else 'gradcam_b64'])
                report = client.get('/api/evaluate/'+task).json
                self.assertEqual(report['checkpoint_sha256'],spec['sha256'])
                self.assertEqual(report['n_samples'],spec['n_samples'])
                if task=='pneumonia':
                    self.assertEqual(report['operating']['fp'],36)
                    self.assertEqual(len(client.get('/api/history/pneumonia').json['val_metric']),27)
                elif task=='skin':
                    self.assertEqual(report['operating']['tp'],77)
