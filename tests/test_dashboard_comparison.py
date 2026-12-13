"""Comparison guardrails and integration against installed weights."""
import base64
import hashlib
import json
from io import BytesIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from dashboard.app import create_app
from data.manifests import load_data
from inference import comparison
from inference.selection import selection


class DashboardComparison(unittest.TestCase):
    def test_published_profile_has_no_comparison_endpoint(self):
        client = create_app().test_client()
        self.assertEqual(client.post('/api/compare').status_code,404)
        self.assertNotIn(b'id="compare-models"',client.get('/').data)

    def test_offline_guards(self):
        client = create_app(offline=True).test_client()
        self.assertIn(b'id="compare-models"',client.get('/').data)
        with patch.object(comparison,'compare',side_effect=AssertionError):
            self.assertEqual(client.post('/api/compare',environ_overrides={'REMOTE_ADDR':'192.0.2.1'}).status_code,403)
            self.assertEqual(client.post('/api/compare',headers={'Origin':'https://example.com'}).status_code,403)
            for t in ['oct','../brain']:
                response=client.post('/api/compare',data=dict(task=t,file=(BytesIO(b'bad'),'test.png')))
                self.assertEqual(response.status_code,400)

    def test_models_and_frozen_policies(self):
        for task,spec in selection()['tasks'].items():
            entries=comparison.roster(task)
            self.assertEqual(len({entry['sha256'] for entry in entries}),3)
            self.assertEqual(entries[0]['sha256'],spec['sha256'])
            self.assertEqual(entries[0]['policy'],spec['policy'])
            if task=='oct':
                self.assertTrue(all('parts' not in entry for entry in entries))
            if task=='skin':
                for entry in entries:
                    self.assertEqual(entry['policy']['rotations_degrees'],[0,90,180,270])
        with patch.object(comparison,'MANIFEST') as mock:
            mock.read_bytes.return_value=b'{}'
            with self.assertRaises(ValueError):
                comparison.roster('skin')
        with self.assertRaises(ValueError):
            comparison._verified(Path(__file__),'f'*64)

    def test_saved_weights_match_manifests_without_training_archives(self):
        saved = ROOT / 'models/saved'

        def check(paths, expected):
            digest = hashlib.sha256()
            for path in paths:
                self.assertEqual((ROOT/path).parent, saved)
                digest.update((ROOT/path).read_bytes())
            self.assertEqual(digest.hexdigest(), expected)

        extras = json.loads((saved/'research_extras.json').read_text())
        for task, spec in selection()['tasks'].items():
            entries = comparison.roster(task)
            self.assertEqual(entries[0]['checkpoint'], spec['checkpoint'])
            for entry in entries:
                check(entry.get('parts', [entry['checkpoint']]), entry['sha256'])
                if 'head' in entry:
                    check([entry['head']], entry['head_sha256'])
        for entry in extras.values():
            check([entry['checkpoint']], entry['sha256'])
        pair = extras['oct_densenet201']['specialist']
        check([pair['head']], pair['head_sha256'])

    def test_specialist_ties_and_unrouted_classes(self):
        head=dict(mean=0,std=1,network=torch.nn.Identity())
        policy=dict(drusen_offset=3.,cutoff=0.)
        for logits,score,expected in [([4,1,0,0],0.,0),([4,1,0,0],1.,2),([0,5,0,0],5.,1),([0,0,0,8],5.,3)]:
            result,margin=comparison._specialist(torch.tensor([[score]]),torch.tensor([logits]),head,policy)
            self.assertEqual(result.argmax(1).item(),expected)
            self.assertEqual(margin is None,expected in (1,3))

    @unittest.skipUnless((ROOT/'data/raw/chest_xray_v2').is_dir(),'requires restored images')
    def test_compare_uploaded_images(self):
        client=create_app(offline=True).test_client()
        study=ROOT/'outputs/densenet-201/study-01'
        for task in ('pneumonia','skin','brain','oct'):
            with self.subTest(task=task):
                entries=comparison.roster(task)
                part=load_data(task)['test']
                i=0
                replay=study/task/'test-cases.npz'
                if task=='oct' and replay.exists():
                    with np.load(replay) as saved:
                        i=int(np.flatnonzero(saved['specialist_p'].argmax(1)==2)[0])
                if task=='skin':
                    i=min(range(len(part['rows'])),key=lambda j:part['rows'][j]['image_id'])
                path=Path(part['images'][i])
                payload=path.read_bytes()
                with Image.open(BytesIO(payload)) as image:
                    size=image.size
                response=client.post('/api/compare',data=dict(task=task,file=(BytesIO(payload),path.name)))
                self.assertEqual(response.status_code,200,response.json.get('error'))
                self.assertTrue(response.cache_control.no_store)
                results=response.json['results']
                self.assertEqual([r['checkpoint_sha256'] for r in results],[e['sha256'] for e in entries])
                for result in results:
                    visual=result['mask_b64' if task=='brain' else 'gradcam_b64']
                    with Image.open(BytesIO(base64.b64decode(visual))) as pic:
                        self.assertEqual(pic.size,size)
                        if task=='brain':
                            self.assertTrue(set(np.unique(pic))<={0,255})
                            self.assertEqual(np.count_nonzero(pic)/np.asarray(pic).size,result['foreground_fraction'])
                    if task=='skin':
                        self.assertEqual(result['melanoma_review'],result['class']=='mel' or
                                         result['rotation_mean']>=result['policy']['threshold'])
                    if task=='pneumonia':
                        self.assertEqual(result['pneumonia_alert'],result['probabilities'][1]>=result['policy']['threshold'])
                if task=='oct':
                    self.assertEqual(client.get('/api/evaluate/oct').status_code,404)
                    self.assertFalse(client.get('/api/models').json['oct']['trained'])
                if replay.exists() and torch.cuda.is_available():
                    keys={'skin':['start','d121','dense'],'pneumonia':['dense','d121','start'],
                          'oct':['dense','d121','specialist']}[task]
                    with np.load(replay) as saved:
                        for result,key in zip(results,keys):
                            np.testing.assert_allclose(result['probabilities'],saved[key+'_p'][0 if task=='skin' else i],
                                                       atol=1e-5,rtol=0)
