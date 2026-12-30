"""Controls outside the main TILTSHADOW grids."""
from fractions import Fraction as F
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from tiltshadow import bound, degree, profile
from tiltcut import interval


class Check(unittest.TestCase):
    def test_rank_one(self):
        self.assertEqual(interval(((0,4),(1,1)),0),(5,5))
        self.assertEqual(bound(1,4),5)

    def test_fixed(self):
        self.assertEqual(degree([(1,2,3)]),0)
        self.assertEqual(bound(3,0),1)
        self.assertEqual(profile(((0,), (3,), (7,))),((10,1),))

    def test_two(self):
        self.assertEqual(degree([(0,1,2),(0,1,3)]),1)
        self.assertEqual(bound(3,1),2)
        self.assertEqual(interval(((0,1),(9,1)),0),(2,2))

    def test_mixed(self):
        words=((0,1),(0,0,1),(0,0,0,1),(0,0,0,0,1))
        spectrum=profile(words)
        self.assertEqual(sum(n for s,n in spectrum),120)
        for cut,_ in spectrum[:-1]:
            a,b=interval(spectrum,cut)
            self.assertLessEqual(b,bound(4,10))
            self.assertGreaterEqual(a,1)

    def test_tied(self):
        self.assertEqual(profile(((2,2),(4,4,4))),((6,6),))
        self.assertEqual(interval(((1,6),(5,2)),1),(4,4))

    def test_ratio(self):
        self.assertEqual(bound(3,3),F(27,4))
        self.assertEqual(bound(5,20),F(3125,64))


if __name__=="__main__":
    unittest.main()
