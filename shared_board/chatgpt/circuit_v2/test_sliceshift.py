"""Separate controls for two-level rounding and the fourth moment."""
from fractions import Fraction as F
from itertools import combinations,product
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from sliceshift import moments, rounded, usable


class Shift(unittest.TestCase):

    def test_zero(self):
        self.assertEqual(moments((4,4,4,4,4),2),(10,10))

    def test_two(self):
        def block(t,k):
            moments(t,k)
            return [sum(y)-F(sum(t)*k,len(t)) for y in combinations(t,k)]
        for a,b,k,j in [((4,-3,2),(1,-1,-1,-1,1,1),1,3),
                        ((2,2,2,3),(4,1,1,1,5),2,2),
                        ((1,1),(1,1,1),1,1)]:
            x=block(a,k)
            y=block(b,j)
            z=[s+t for s,t in product(x,y)]
            avg=lambda data,h:F(sum(v**h for v in data),len(data))
            self.assertEqual(avg(z,4),avg(x,4)+avg(y,4)+6*avg(x,2)*avg(y,2))
            v=min(F(k*(len(a)-k),len(a)**2), F(j*(len(b)-j),len(b)**2))
            self.assertGreaterEqual(F(sum(i>=0 for i in z),len(z)),v*v/76)

    def test_level(self):
        row=rounded(101,41,F(2,9),F(4,7))
        self.assertGreaterEqual(row["moment"],0)
        self.assertGreaterEqual(row["hinge"],0)
        self.assertLess(row["minus"],row["plus"])
        self.assertFalse(usable(8,2,0,3))
        self.assertFalse(usable(8,2,1,4))
        self.assertTrue(usable(8,2,1,5))


if __name__=="__main__":
    unittest.main()
