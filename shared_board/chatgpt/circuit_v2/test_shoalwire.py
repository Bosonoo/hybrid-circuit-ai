"""SHOALWIRE checks. Run without optimization and without external inputs."""
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import shoalwire as s
from wakewire import play


class Tests(unittest.TestCase):
    def test_components(self):
        self.assertEqual(s.component(((1,2),(1,2),(3,),(3,))),(2,2))
        self.assertEqual(s.component(((1,),(1,3),(2,3),(2,))),(3,4))
        self.assertEqual(s.component(((1,),(1,),(2,3),(2,3))),(1,2))

    def test_weights(self):
        self.assertEqual([len(s.calendars(k))for k in range(1,6)],[1,3,16,139,1750])
        self.assertEqual(s.orders(3,((1,2),(1,2),(3,),(3,))),2)
        self.assertEqual(s.orders(3,((1,),(1,2),(2,3),(3,))),8)

    def test_first_comp(self):
        counts=Counter()
        for cols in s.calendars(4):
            saved,_=play(4,cols,3,False)
            c=s.component(cols)
            if saved<2:
                counts[c]+=1
        self.assertTrue(counts)
        self.assertFalse(any(e<3 and z!=2 for e,z in counts))
        self.assertNotIn((1,2),counts)

    def test_returns(self):
        for k in (1,2,3,4):
            _,_,a=s.count(k)
            for n in [2,4,12,97]:
                z=s.all_prob(n,k,a)
                self.assertEqual(s.expected_returns(n,k),z['fixed'])
                if n==2:self.assertEqual(z['fixed'],2*(k%2==0))

    def test_bound(self):
        for k in (2,3,4):
            _,picks,a=s.count(k)
            for n in [3*k*k,1001]:
                z=s.all_prob(n,k,a)
                for term,b in picks:
                    lo,hi,c,h=s.accounting(n,k,k,b,term)
                    self.assertTrue(lo<=z[term,b]<=hi)
                    self.assertLessEqual(z['bad'],h)
                    self.assertLessEqual(abs((z[term,b]-2)*n*n-c),Q(144*k**4,n))

    def test_exact(self):
        for t in range(1,9):
            for q in (Q(0),Q(1),Q(1,5),Q(1,2),Q(9,10)):
                p=[q]*t
                loss,_,_,_,no=s.independent(p)
                cost,short,_=s.arbitrary(s.product_law(p))
                self.assertEqual(no,(1-q)**t)
                self.assertEqual(cost,loss)
                self.assertEqual(short,loss)
                if t==3:self.assertEqual(cost,4*q*q*min(q,1-q))

    def test_unequal(self):
        p=[Q(1,3),Q(1,2),Q(2,3),Q(3,4)]
        self.assertEqual(s.independent(p),(Q(13,18),Q(23,18),Q(-59,18),Q(-4),Q(1,36)))
        self.assertEqual(s.arbitrary(s.product_law(p))[0],Q(13,18))
        self.assertEqual(s.independent(p)[0],s.independent([Q(0),*p,Q(0)])[0])

    def test_dependence(self):
        cost,relax,tree=s.arbitrary({(1,1,1,1):Q(2,11),(1,1,0,0):Q(9,11)})
        self.assertEqual(cost,Q(36,11))
        self.assertEqual(relax,Q(32,11))
        self.assertLess(tree["11"][0],tree["11"][1])
        self.assertGreater(tree["11"][2],tree["11"][3])

    def test_invalid(self):
        with self.assertRaises(AssertionError):s.independent([Q(2)])
        with self.assertRaises(AssertionError):s.arbitrary({(0,1):Q(1,2)})
        with self.assertRaises(AssertionError):s.accounting(11,2,2,2)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Keep assertions")
    unittest.main()
