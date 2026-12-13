import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts/study_v2'))
from compare_chest_densenet import chest_threshold, metrics, paired


class ChestComparison(unittest.TestCase):
    def test_threshold_only_on_calibration_with_inclusive_ties(self):
        labels = np.r_[np.ones(50), 0]
        scores = np.r_[.01, .12, .12, np.full(47, .9), .99]
        cutoff = chest_threshold(labels, scores)
        self.assertEqual(cutoff, .12)
        self.assertEqual(metrics(labels, scores >= cutoff)['sensitivity'], .98)
        replay = metrics([1, 1, 0, 0], np.array([.11, .12, .12, .05]) >= cutoff)
        self.assertEqual((replay['sensitivity'], replay['fp'], replay['accuracy']), (.5, 1, .5))

    def test_paired_discordances_and_group_count(self):
        y = np.array([1, 1, 1, 0, 0, 0, 0])
        groups = np.array(list('aabccde'))
        b2 = np.array([1, 1, 0, 1, 1, 1, 0], bool)
        d121 = np.array([0, 1, 1, 0, 0, 1, 1], bool)
        result = paired(y, groups, b2, d121)
        self.assertEqual(result['cleared_false_alerts'], 2)
        self.assertEqual(result['new_false_alerts'], 1)
        self.assertEqual(result['recovered_pneumonias'], 1)
        self.assertEqual(result['newly_missed_pneumonias'], 1)
        self.assertEqual(result['D121_minus_B2']['specificity'], .25)
        self.assertAlmostEqual(result['D121_minus_B2']['accuracy'], 1/7)
        interval = result['paired_intervals']['specificity']['paired_difference']
        self.assertEqual((interval['groups'], interval['value']), (3, .25))
        same = paired(y, groups, b2, b2)['paired_intervals']['accuracy']['paired_difference']
        self.assertEqual((same['groups'], same['lower'], same['upper']), (5, 0, 0))
