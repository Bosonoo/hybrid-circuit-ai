"""Independent unit checks for the calibrated categorical comparison."""
from fractions import Fraction as F
from pathlib import Path
from itertools import product
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import samefloor as sf
from allrival import disjoint,pack,harms
from math import lcm


class TestCalibration(unittest.TestCase):
    def test_exact(self):
        # Target is at index zero. Raw score triples include common offsets.
        for row in product(range(-2,5),repeat=3):
            exact = sum(row)-3*min(row)
            gap = ((row[0]-row[1],),(row[0]-row[2],))
            actual = sf.representable(gap,3,2)
            self.assertEqual(actual,max(3,exact))

    def test_multiple(self):
        prev = ((-1,0),(0,0),(1,0),(2,3))
        self.assertEqual(sf.representable(prev,2,2),6)
        self.assertEqual(sf.representable(prev,10,2),10)

    def test_overshoot(self):
        words = ((1,2),(2,1))
        cols = disjoint(words,2,pack(words),F(2,3),2)
        harms0 = harms(words,2)
        d = lcm(*(v.denominator for c in cols for v in c))
        B = tuple(tuple(int(v*d*11) for v in row)for row in zip(*cols))
        old,corrected = d*10,sf.representable(B,d*10,2)
        self.assertEqual(corrected,11*d)
        a = sf.co.proof(B,old,harms0)["values"]
        b = sf.co.proof(B,corrected,harms0)["values"]
        self.assertEqual(tuple(sf.scale(e,F(11,10)) for e in a),b)
        self.assertEqual(b,(F(1,3),F(1,3),F(2,5)))

    def test_through_stop(self):
        a = [0,1]+[0]*24
        b = [1]+[0]*25
        h = [a+b+b+b,a+b+a+b,a+b+b+b,[-1]*26+a+a+a]
        expected = [(1,1,1,1),(1,1,2,1)]
        self.assertEqual(sf.all_change(h,expected),sorted(set(map(tuple,h[:3]))))
        with self.assertRaises(AssertionError):
            sf.all_change(h,expected[:1])

    def test_address(self):
        r = [sf.pack_id(("both",1,7,side,p)) for side in range(2) for p in range(3)]
        self.assertEqual(r,[21,22,23,22,21,23])


if __name__=="__main__":
    unittest.main()
