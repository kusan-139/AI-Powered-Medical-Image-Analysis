import unittest
import sys
from pathlib import Path
from unittest.mock import patch
import tempfile
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from evaluation.validated_metrics import calibration_metrics
from evaluation.evaluator import calibrate_task

class StudyIsolation(unittest.TestCase):
    def test_through_plane_average_respects_missing_indices(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/study_v2'))
        from mri import smooth
        p=np.array([0.,1.,0.])[:,None,None]
        np.testing.assert_array_equal(smooth(p,np.array([1,2,4])).ravel(),[.25,.75,0.])

    def test_reliability_boundary(self):
        p=np.array([[.60,.40],[.30,.70]])
        bins=calibration_metrics([0,1],p)['reliability_bins']
        self.assertEqual([b['count'] for b in bins],[0,0,0,0,0,0,1,1,0,0])

    def test_calibration_looks_for_selected_run_only(self):
        with tempfile.TemporaryDirectory() as tmp, patch('training.trainer.run_directory',side_effect=AssertionError):
            with self.assertRaises(FileNotFoundError) as error:
                calibrate_task('oct',output_dir=Path(tmp))
            self.assertEqual(Path(error.exception.filename),Path(tmp)/'status.json')
