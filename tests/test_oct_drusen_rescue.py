from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts/study_v2'))
from oct_drusen_rescue import corrected, cutoff, probabilities


class RescuePolicyTests(unittest.TestCase):
    def test_normal_tie_and_dme_recovery_survive_temperature(self):
        z = np.array([[0., 0., -2., 2.], [0., 3., -1., 1.]])
        out = corrected(z, np.array([1., 2.]), 1.)
        np.testing.assert_array_equal(probabilities(out, 10.).argmax(1), [3, 2])
        np.testing.assert_array_equal(out[:, [0, 1, 3]], z[:, [0, 1, 3]])

    def test_false_calls_and_class_floors_use_total_support(self):
        y = np.repeat([0, 1, 3], [10, 20, 20])
        z = np.eye(4)[y].copy()
        score = np.arange(50.)
        self.assertEqual(cutoff(z, score, y), 48.)  # 1 additional false DRUSEN call per 50.
        z[:2, 3] = 2.
        with self.assertRaises(ValueError):
            cutoff(z, score, y)
