"""Checks on the feedback thresholds, endpoint convention and small histories."""
import itertools as it
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import pairwire_feedback as f
from fractions import Fraction as Q


class Feedback(unittest.TestCase):
    def test_band(self):
        n=256
        r=Q(2)
        e=Q(2,258)-Q(1,131072)
        self.assertTrue(f.bound(n,r)<2*e<f.limit(n,r))
        receipt=f.cost(8,r)
        self.assertEqual([receipt[k]for k in ("old","new","q","letters")],[11,7,7,3])
        other=f.cost(64,r)
        self.assertEqual((other["old"],other["new"]),(68,23))

    def test_exact_levels(self):
        for k in range(1,20):
            # Here n is chosen to hit the upper endpoint exactly.
            n=3*(2**(k+1)-2)
            v=f.levels(n,Q(2))
            self.assertEqual(v[-2],1)
            self.assertEqual(len(v),k+3)
            self.assertEqual(f.symbols(n-1,Q(2)),k+1)

    def test_cut(self):
        x=f.levels(256,Q(2))
        for j,v in enumerate(x):
            self.assertEqual(f.region(x,v),j-1)
        for j in range(1,len(x)-1):
            self.assertEqual(list(f.admissible(x,x[j-1],x[j])),[j-1])
            self.assertEqual(list(f.admissible(x,x[j-1],x[j+1])),[j-1,j])
        self.assertEqual(list(f.admissible(x,-1,0)),[-1])
        self.assertEqual(list(f.admissible(x,x[-1],x[-1]+1)),[len(x)-1])

    def test_last(self):
        self.assertEqual(f.receive(0,1,0,Q(2,9)),1)
        self.assertEqual(f.receive(0,1,Q(4,9),Q(2,9)),0)
        self.assertEqual(f.receive(0,0,Q(2,9),Q(2,9)),f.REMAIN)
        with self.assertRaises(AssertionError):
            f.receive(0,1,Q(2,9),Q(2,9))

    def test_more_uses_on_small_world(self):
        n,r=5,Q(9)
        d=f.digits(n,f.symbols(n,r))
        self.assertGreater(2*d+1,f.count(n))
        self.assertEqual(f.mixed(n,r)["events"],50)

    def test_zero_continuation(self):
        # The all-digit decoder is meaningful even if a candidate column
        # names no assigned address.
        self.assertEqual(f.digits(7,7),1)
        self.assertEqual(f.digits(8,7),2)
        self.assertEqual(f.digits(49,7),2)
        self.assertEqual(f.digits(50,7),3)
        self.assertEqual(f.mixed(7,Q(9,8))["events"],147)

    def test_letter_counts(self):
        for n,r in ((4,Q(101,100)),(12,Q(2)),(128,Q(4))):
            row=f.branch(n,r)
            self.assertEqual(row["carryA"],row["q"])
            self.assertEqual(row["carryB"],row["q"]**2)

    def test_low_bin(self):
        for n,r in ((200,Q(2)),(1000,Q(100001,100000)),(100000,Q(1000))):
            z=(r-1)/(1000*r*n)
            b=f.bins(n,r)
            self.assertLess(z*Q(101,100)**(b-2),1)
            self.assertGreaterEqual(z*Q(101,100)**(b-1),1)

    def test_enclosure(self):
        for r in (Q(101,100),Q(2),Q(7,4),Q(1000000)):
            out=f.enclosure(math.ceil(100*r),r)
            self.assertTrue(out["spareA"]>2*10**10 and out["spareB"]>2*10**10)
            self.assertLessEqual(out["uncertainty"],45*10**7)

    def test_cross_inequalities(self):
        # Check all corners of two dissimilar bins in the difficult
        # orientation, retaining both distinct count ratios.
        for r,n in ((Q(2),200),(Q(10),2000)):
            c=r-1
            z=c/(1000*r*n)
            for h in (n-5,(n-5)*r):
                for x,y,u,v in it.product((r-c*z,r),repeat=4):
                    a,b=h+r+x+3*u,h+r+2*y+2*v
                    for outside in (0,h):
                        diff=(outside+r+2*y)/b-(outside+x)/a
                        self.assertLess(diff+3*r*z/n,f.limit(n,r)-2*r*c/n**2)


if __name__=="__main__":
    unittest.main()
