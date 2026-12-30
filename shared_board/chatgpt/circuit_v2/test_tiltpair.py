"""Toy controls for TILTPAIR without drawing on the planned populations."""
from fractions import Fraction as F
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from tiltpair import (optimum,restricted,exact_box,pair_data,base,
                      weightspectrum,scores,certify)


class TestPair(unittest.TestCase):
    def test_all(self):
        w=((1,7,9),(2,8))
        v,s,b=pair_data(w,base(w),((1,1,1),(9,9)))
        self.assertEqual(v,(0,0))
        self.assertTrue(b)
        self.assertEqual(optimum(v),(1,1))

    def test_idle(self):
        self.assertEqual(optimum(restricted(((1,1),)*4)),(F(27,4),F(27,4)))

    def test_tie(self):
        w=((5,5,5),(8,8,8,8))
        info=((0,3,3),(3,0,0,0))
        seq=weightspectrum(base(w),info)
        row=certify(w,seq,info,3,scores(seq),restricted(w))
        self.assertEqual(row[:4],(2,1,1,1))

    def test_unequal(self):
        w=((1,5),(2,11))
        a,b=optimum(restricted(w))
        self.assertLessEqual(a,b)
        info=((0,0),(0,1))
        seq=weightspectrum(base(w),info)
        row=certify(w,seq,info,0,scores(seq),restricted(w))
        self.assertEqual(row[:4],(2,1,1,0))

    def test_nonrectangle(self):
        w=((2,13),(2,17))
        info=((3,0),(3,0))
        seq=weightspectrum(base(w),info)
        row=certify(w,seq,info,0,scores(seq),restricted(w))
        self.assertEqual(row[:4],(3,0,0,0))

    def test_gap(self):
        self.assertFalse(exact_box(((1,2),(1,2)),({0,1},{1}),3))
        self.assertTrue(exact_box(((1,1),(1,2)),({0,1},{1}),2))


if __name__=="__main__":
    unittest.main()
