"""Unit tests. Full interval proofs run in the separate check and audit tools."""
from fractions import Fraction as F
from math import comb,factorial
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import oddswire as o
import oddswire_limit as v
import oddswire_audit as a
import secondwire_opt as s


def slope(m,w):
    def g(l,i):
        return min(1,max(0,a.z(l,w)-i))
    return F(1,2)-g(m,0)+w*sum(comb(m-l-1,i)*w**i*(g(l,i)-g(l,i+1))
                                for l in range(m)for i in range(m-l))


class TestWindows(unittest.TestCase):
    def test_bellman(self):
        _,certain=s.dynamic(F(1))
        for m in range(20):
            expected=(0,4 if m else 0)
            self.assertEqual(certain(m),expected)
            self.assertEqual(tuple(s.date_sum(e,m,F(1)) for e in (1,2)),expected)
        for q in (F(1,20),F(3,7),F(17,30),F(9,10)):
            _,both=s.dynamic(q)
            for m in range(9):
                x,y=both(m)
                self.assertEqual(y-x,o.delta(m,q/(1-q)))

    def test_small(self):
        for w in (F(1,1000),F(1,2),F(1),F(2)):
            self.assertEqual(o.delta(0,w),0)
            self.assertEqual(o.delta(1,w)>0,w>1)
            for m in range(1,23):
                if a.z(m,w)<=0:
                    self.assertEqual(o.scaled(m,w),-3*((1+w)**m-1-w*m))

    def test_recurrence(self):
        for w in (F(1,10),F(1,3),F(7,5)):
            for m in range(1,17):
                if a.z(m,w)<0:continue
                self.assertEqual(o.scaled(m+1,w)-(1+w)*o.scaled(m,w),4*w*slope(m,w))
                change=slope(m+1,w)-slope(m,w)
                if a.z(m+1,w)<=1:self.assertEqual(change,-w*(F(1,2)+F(3,4)*w*m))
                if a.z(m,w)>=1:self.assertGreaterEqual(change,0)

    def test_large_odds(self):
        for w in (F(1),F(2),F(7,2),F(50)):
            r=1/(1+w)
            for m in range(2,24):
                self.assertGreaterEqual(o.delta(m,w),12*r*(1-2*r)+8*r**m)

    def test_windows(self):
        self.assertEqual([i for i in range(60)if o.delta(i,F(1,19))<0],
                         list(range(2,15))+list(range(25,41)))
        for q,small in zip(o.root()[2:],(True,False)):
            self.assertEqual([i for i in range(23)if o.delta(i,q/(1-q))<0],
                             list(range(2,9))+([20]if small else []))

    def test_columns(self):
        a.polynomial()
        for x in ('small','middle','upper'):
            r=next(r for r in a.table("boxes")if r['test']==x)
            a.verify_box(r,F(int(r['a']),10**9),F(int(r['b']),10**9))

    def test_scale_witnesses(self):
        for w in (F(1,100),F(2,211),F(3,490)):
            for bound,desired in ((v.P,1),(v.N,-1)):
                m=-((-bound)//w)
                self.assertTrue(bound<=m*w<bound+w)
                self.assertGreater(o.scaled(m,w)*desired,0)

    def test_exp(self):
        for x in (F(),F(1,2),F(19,20),F(161,100),F(12,5)):
            lo,hi=v.exponential(x)
            t=sum(x**k/factorial(k)for k in range(66))
            self.assertLessEqual(lo,t)
            self.assertGreater(hi,t+2*x**66/factorial(66))
            self.assertLess(hi-lo,F(1,10**35)*2)
        self.assertGreater(v.witnesses(resolution=500)[0],0)

    def test_derivative(self):
        for x in (F(1,2),F(4,5),F(17,10),F(21,10)):
            for j in range(1,8):
                lo=v.primitive(x/2,x,j,False)
                hi=v.primitive(x/2,x,j,True)
                self.assertLess(lo,hi)
                self.assertLess(hi,v.primitive(3*x/4,x,j,False))
        self.assertEqual([r['up']for r in v.roots()],[1,0,1])


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Keep assertions")
    unittest.main()
