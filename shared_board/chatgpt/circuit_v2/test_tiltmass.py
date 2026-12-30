"""Controls for weighted product tails, separate from the measurement grid."""
from fractions import Fraction as F
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from tiltmass import (optimum, equal_case, least_tuple, base, fiber_test, scores,
                      weightspectrum, interval, choices)


class Mass(unittest.TestCase):
    def test_one(self):
        w=((5,11,31),)
        self.assertEqual(optimum(w),(1,1,F(47,5),F(47,5)))
        self.assertEqual(choices(w[0]).count((0,0,0)),1)

    def test_zero(self):
        w=((2,8),(3,5,1))
        self.assertEqual(scores(weightspectrum(base(w),((0,0),(0,0,0)))),((0,90),))

    def test_hidden(self):
        w=((2,3),(1,1,1,2),(3,4,8))
        self.assertTrue(equal_case(w,least_tuple(w),2))
        self.assertFalse(equal_case(w,((1,0),(0,0,0,1),(1,0,0)),2))
        self.assertFalse(equal_case(w,((1,0),(1,0,0,0),(2,0,0)),3))

    def test_square(self):
        # z*=1/sqrt(1*9), R=(1+3)^2.
        z,Z,a,b=optimum(((1,1),(3,27)))
        self.assertTrue(z<=F(1,3)<=Z and a<=16<=b)

    def test_multiple(self):
        w=((5,1),(1,6),(1,3))
        seq=weightspectrum(base(w),((1,0),(1,0),(1,0)))
        self.assertEqual(fiber_test(seq,w,1),0)
        self.assertEqual(fiber_test(seq,w,2),1)

    def test_dependent(self):
        # Match the two fair marginals exactly but assign probabilities
        # 1,15,15,1 over 00,01,10,11 in units of 1/32. Threshold 1+.
        self.assertEqual(interval(((0,1),(1,30),(2,1)),1),(32,32))
        self.assertEqual(optimum(((1,1),)*2)[-1],4)


if __name__=="__main__":
    unittest.main()
