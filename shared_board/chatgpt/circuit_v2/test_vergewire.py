"""Tests for confidence at and near a sharp error limit."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import unittest
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import vergewire as v
import vergewire_check as c
from markwire_cases import build,forward


class Verdicts(unittest.TestCase):
    def test_special(self):
        # A previously untouched opener in the compressed regime.
        w=build(4,1,[(0,3),(2,3),(0,1)])[0]
        p=4
        for d,s in product(range(2),(-1,1)):
            peak=F(1+d,2*p)*(1+F(1,20))
            votes=list(v.simulate(w,2,1,d,0,8,lambda i,j:s*peak))
            self.assertGreaterEqual(votes[-1][0],F(1,160))
            self.assertLessEqual(votes[-1][1],-F(1,160))

    def test_boundary_rate(self):
        for n in [10,40,10**32]:
            r=c.close(8,1,n,1,"closed")
            self.assertEqual(F(r["gap_numerator"],r["gap_denominator"]),F(1,n*n*9))

    def test_extra_room(self):
        for n in [100,10**8,10**24]:
            for p in (2,4,16):
                for i in (0,1):
                    r=c.close(p,i,n,31,"past")
                    self.assertEqual(F(r["gap_numerator"],r["gap_denominator"]),F(31,2*(p+1)*n*n))

    def test_strict_rate(self):
        r=c.close(4,0,60,2,"half")
        self.assertEqual(F(r["gap_numerator"],r["gap_denominator"]),F(1,120)+F(2,60**2*5))

    def test_threshold(self):
        for n in [2,27,10**37]:
            x=F(1,n)
            with self.assertRaises(AssertionError):v.check_peak(x/2,[0,x],x,0)
            a=F(1,11*n)
            self.assertEqual(v.check_peak(x/2,[0,x*(1+a)],x,a),(x*a/2,0))

    def test_flags(self):
        w=build(4,1,[(0,3),(1,0),(1,0)])[0]
        k,m=2,3
        for i in (0,1):
            y=F(1+i,2)*(1-F(1,10**45))
            rows=list(v.simulate(w,k,m,i,0,3,lambda j,r:y*(-1)**r))
            self.assertEqual(tuple(int(a>0)for a in rows[-1]),forward(w,k+1)[-1])
            self.assertTrue(any(abs(a)==F(1,8*10**45)for a in rows[-1]))

    def test_step(self):
        for q in [2,3,5,6,7,11,47,64,255]:
            cap=v.step(10**4,F(1,10),q)
            self.assertEqual(cap,F(1,2*(q+1)))
            self.assertLess(F(q-1,q)*(1+cap/2),1)
            self.assertLess((q-1)*(1+cap),q)

    def test_wide(self):
        for q,m in ((7,2),(17,6)):
            n=10**16
            w=build(5,3,[(2,1),(1,3),(2,4),(3,0)]*(q//4)+[(2,1)]*(q%4)+[(4,1)])[0]
            p=v.channels(2**q+1,m)
            a=v.step(107,F(1,n),p)
            for sign in (1,-1):
                e=sign*F(1,p)*(1+a/2)
                data=v.simulate(w,q,m,1,n-5,107,lambda j,i:e*(-1)**(i+j))
                for row,h in zip(data,forward(w,q+1)[1:],strict=True):
                    for z,b in zip(row,h+(0,),strict=True):
                        self.assertGreaterEqual((2*b-1)*z,a/(4*n))


if __name__=="__main__":unittest.main()
