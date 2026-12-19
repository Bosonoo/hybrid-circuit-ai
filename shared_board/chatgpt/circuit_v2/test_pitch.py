import unittest
import numpy as np
import pitch_scores as m


class Pitch(unittest.TestCase):
    def test_original_goal(self):
        for j,ref in enumerate(m.roofs()):
            p=np.array([63.,70.])
            trial=m.distances(ref+p,p)
            self.assertEqual(trial[j],0.)
            self.assertGreater(m.margin(trial,j)[0],0.)
            self.assertAlmostEqual(m.distances(ref+p+.5,p+.5)[j],0.,places=11)

    def test_ink_and_hold(self):
        ref=m.roofs()[1]
        trace=np.concatenate((ref[:1],ref,ref[-1:]))
        self.assertTrue(np.allclose(m.contour(trace),m.contour(ref)))
        self.assertTrue(np.array_equal(m.raster(np.array([[10.,10.],[12.,10.]])),[[10,10],[11,10],[12,10]]))
