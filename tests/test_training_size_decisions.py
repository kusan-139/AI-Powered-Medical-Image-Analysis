import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/study_v2'))
import training_size_offline as offline
import training_size_policy as policy
from common import digest, read, write_json
from training_size import ARMS, OUT


class TrainingSizeDecisions(unittest.TestCase):
    def test_historical_validation_ranking(self):
        expected = {'brain':('r70','mean_patient_Dice'),'skin':('r70','ordinary_macro_F1'),
                    'pneumonia':('r70','specificity_at_98_sensitivity'),'oct':('n1024','macro_F1')}
        for task, pair in expected.items():
            s = read(OUT/task/'selection.json')
            rank = policy.rank_sizes(task,s['trials'],s['validation_start'],697)
            self.assertEqual((rank['winner'],rank['deciding_metric']),pair)
        hist = read(OUT/'pneumonia/historical.json')['arms']
        self.assertEqual([(hist[k]['operating']['tp'],hist[k]['operating']['fp']) for k in ('n1024','r70')],
                         [(383,52),(383,59)])

    def test_exact_tie_prefers_smaller_arm(self):
        trials = {k:dict(units=n,validation=dict(specificity=.8,auc=.9)) for k,n in zip(ARMS,(1024,1500,2500))}
        result = policy.rank_sizes('pneumonia',trials,{})
        self.assertEqual((result['winner'],result['deciding_metric']),('n1024','smaller_training_size'))
        trials['r80']['validation']['auc'] = .90000001
        self.assertEqual(policy.rank_sizes('pneumonia',trials,{})['winner'],'r80')

    def test_passing_r80_is_selected_loaded_and_applied(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = 'pneumonia'
            folder = root/task
            folder.mkdir()
            dataset = folder/'data.json'
            write_json(dataset,[])
            source = root/'start.pt'
            def network(value):
                m = torch.nn.Linear(1,1,bias=False)
                m.weight.data.fill_(value)
                return m
            torch.save(network(0).state_dict(),source)
            trials = {}
            for arm,n,spec in zip(ARMS,(1024,1400,2400),(.7,.75,.85)):
                path = folder/arm/'weights.pt'
                path.parent.mkdir()
                torch.save(network(spec).state_dict(),path)
                trials[arm] = dict(units=n,weights=digest(path),validation=dict(specificity=spec,auc=.9))
            ranking = policy.rank_sizes(task,trials,{})
            selection = dict(selected=ranking['winner'],ranking=ranking,source='start.pt',weights=digest(source),
                             trials=trials,validation_start=dict(specificity=.8),counts={},actions={})
            sp = folder/'selection.json'
            write_json(sp,selection)
            fp = folder/'frozen.json'
            write_json(fp,dict(stamp=dict(selection=digest(sp),manifest=digest(dataset)),
                               arms={k:dict(threshold=.55,temperature=1.) for k in ('start',*ARMS)}))
            replay = {k:dict(operating=dict(sensitivity=.99,specificity=v)) for k,v in [('start',.80),('r80',.85)]}
            write_json(folder/'historical.json',dict(bundle=digest(fp),arms=replay))
            with (patch.object(policy,'ROOT',root), patch.object(offline,'ROOT',root),
                  patch.object(offline,'DEVICE','cpu'), patch.object(offline,'manifest',return_value=dataset),
                  patch.object(offline,'start',side_effect=lambda t:(network(0),{},source))):
                entry = policy.decide(task,folder)
                self.assertEqual((entry['validation_winner']['arm'],entry['disposition'],entry['effective']['arm']),
                                 ('r80','replace','r80'))
                models,_,operating_policy = offline.load_effective(task,entry)
                z = models['effective'](torch.ones(1,1)).detach().numpy()[:,None,:]
                self.assertAlmostEqual(z.item(),.85)
                with patch.object(offline,'all_logits',return_value={'effective':z}):
                    _,flags = offline.classify_offline(task,models,{},None,operating_policy)
                    self.assertEqual(flags.tolist(),[True])
                entry['effective']['policy']['parameters']['threshold'] = .99
                with self.assertRaisesRegex(ValueError,'operating policy'):
                    offline.load_effective(task,entry)

    def test_skin_refers_once_for_each_reason(self):
        # Lesion 0 is a starting ordinary call, 1 a tuned ordinary call, 2 rotation-only.
        z = np.zeros((4,4,7))
        z[1,0,4] = 4.
        z[2,1:,4] = 4.
        baseline = np.zeros_like(z)
        baseline[0,0,4] = 4.
        with patch.object(offline,'all_logits',return_value=dict(effective=z,starting_ordinary=baseline)):
            _,flags = offline.classify_offline('skin',{}, {},None,dict(temperature=1.,threshold=.5))
        self.assertEqual(flags.tolist(),[True,True,True,False])

    def test_withheld_before_any_model_load(self):
        with patch.object(offline,'start',side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError,'withheld'):
                offline.load_effective('oct',dict(status='withheld',reason='calibration ceiling'))
