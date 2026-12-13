from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/study_v2'))
from oct_pair_specialist import cutoff, route


class OCTPairSpecialistTests(unittest.TestCase):
    def test_routing_preserves_other_calls_and_pair_peak(self):
        z = np.array([[5.,4.,3.,1.],[3.,4.,5.,1.],[2.,5.,3.,1.],[2.,3.,1.,5.]])
        out = route(z,np.array([2.,0.,1e4,-1e4]),0.)
        np.testing.assert_array_equal(out.argmax(1),[2,0,1,3])
        np.testing.assert_array_equal(out[2:],z[2:])
        np.testing.assert_array_equal(out.max(1),z.max(1))

    def test_cutoff_counts_cnv_outside_the_router(self):
        z = np.tile([4.,1.,2.,1.],(10,1))
        z[0,1] = 6.
        score = np.arange(10,dtype=float)
        y = np.zeros(10)
        t = cutoff(z,score,y)
        self.assertEqual(t,9.)
        self.assertEqual(sum(route(z,score,t).argmax(1)==0),9)
        z[1,1] = 6.
        with self.assertRaises(ValueError):
            cutoff(z,score,y)
