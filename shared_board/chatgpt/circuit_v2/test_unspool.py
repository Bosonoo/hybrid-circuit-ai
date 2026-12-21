"""Boundary and normalization fixtures, independent of the training runs."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unspool as s


class Check(unittest.TestCase):
    def test_edge(self):
        self.assertEqual([s.limits(i,256) for i in (1,255,256,257,512,513)],[0,0,0,256,256,512])

    def test_contrast(self):
        mask=s.GOLD|s.ANSWER
        a=np.array([0,1,8,3,2,14,12,3,1,9,3,2,15|mask,3,0,1,10,3,2,12,13,13|mask],np.uint16)
        b=a.copy()
        b[[5,12,19,21]]=[21,22|mask,23,24|mask]
        z=np.zeros_like(a)
        z[[12,21]]=[22,24]
        v=s.history(a,b,z)
        self.assertEqual([x.tolist() for x in v],[[12,21],[0,14],[5,19],[5,19],[2,2]])
        b[19]=12
        with self.assertRaises(AssertionError):
            s.history(a,b,z)

    def test_weights(self):
        row=[0,1,8,3,2,9+s.GOLD+s.ANSWER,10+s.EDGE+s.ANSWER,3+s.ANSWER,0]
        w=s.ordinary(np.array([row,row],np.uint16),4)
        np.testing.assert_allclose(w[0],[0,.09,.09,0,3/11,1/11,1.5/11,0],rtol=1e-12)
        # For two owner targets the .36 denominator is clamped to one.
        self.assertAlmostEqual(w.sum(),1.36)
        full=np.array([[0,1,8,9,10,11,12,13,3]],np.uint16)
        z=s.ordinary(full,8)
        self.assertAlmostEqual(z.sum(),1.)
        np.testing.assert_allclose(z[0,1:],np.full(7,1/7),rtol=1e-12)

    def test_eligibility(self):
        self.assertTrue(np.exp(-28/s.TAU)<.001<np.exp(-27/s.TAU))
        self.assertEqual(len(s.code_check()),5)


if __name__=="__main__":
    unittest.main()
