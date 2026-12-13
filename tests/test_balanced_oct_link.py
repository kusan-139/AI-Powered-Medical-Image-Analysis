import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'study_v2'))
from balanced_eval import aligned_oct_history, as_ids
from common import csv_out, token
from evaluate_networks import aligned


class BalancedOctLink(unittest.TestCase):
    def test_confirm_writer_uses_image_id_and_validates_group(self):
        rows=[dict(image_id=f'CNV-101-{i}',image_path=f'images/CNV-101-{i}.jpeg',
                   group_id='filename-group-101',label=0) for i in (1,2)]
        old=[dict(id=token(r['image_id']),cluster=token(r['group_id']),label=0) for r in reversed(rows)]
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'predictions.csv'
            csv_out(path,old)
            with self.assertRaises(AssertionError):
                aligned(path,as_ids('oct',rows)[0],np.zeros(2))
            result=aligned_oct_history(path,rows)
            self.assertEqual([r['id'] for r in result],[token(r['image_id']) for r in rows])
            old[0]['cluster']=token('different group')
            csv_out(path,old)
            with self.assertRaises(AssertionError):
                aligned_oct_history(path,rows)
