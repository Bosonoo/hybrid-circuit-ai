"""TILTSUM. Small witnesses and analytic certificate checks."""
from decimal import Decimal, localcontext
from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement
from math import comb, factorial
from collections import Counter
from pathlib import Path
import sys
from unittest import TestCase, main

sys.path.insert(0,str(Path(__file__).resolve().parent))
import tiltsum as s
import tiltedge as e


def q(n):
    return Decimal(n.numerator)/Decimal(n.denominator)


class UniformTests(TestCase):
    def test_small_ranks(self):
        for n in range(3,30):
            self.assertEqual(s.interval(s.shell("slice",n,1),-1),(n,n))
            self.assertEqual(s.interval(s.shell("slice",n,n-1),-1),(n,n))
            if n>=4:
                a,b=s.interval(s.shell("slice",n,2),-1,60)
                u,v=e.constants(n)[0]
                self.assertTrue(a<=v and b>=u)

    def test_formula_and_complement(self):
        scores=(-2,0,1,3,4,4,5,9,13)
        for k in range(1,len(scores)):
            spec=s.spectrum(scores,k,False)
            observed=Counter(sum(v) for v in combinations(scores,k))
            self.assertEqual(tuple(sorted(observed.items())),spec)
            other=s.spectrum(tuple(sorted(-x for x in scores)),len(scores)-k,True)
            self.assertEqual(tuple((x-sum(scores),c) for x,c in spec),other)
            for t,_ in spec[:-1]:
                self.assertEqual(s.interval(spec,t),s.interval(other,t-sum(scores)))

    def test_log_and_exp(self):
        with localcontext() as ctx:
            ctx.prec=140
            for d in range(1,31):
                l,h=s.exponential(d)
                v=(Decimal(1)/d).exp()
                self.assertLess(q(l),v)
                self.assertGreater(q(h),v)
                for x in (0,1,2,3,4,20,175,244):
                    a=d*2**x+1
                    L,U=s.log_bounds(a,d)
                    u=(Decimal(a)/d).ln()*s.SCALE
                    self.assertLess(L,u)
                    self.assertGreater(U,u)
            self.assertEqual(s.log_bounds(29,29),(0,0))

    def test_constants_without_floats(self):
        def t(x):
            return sum(x**j/factorial(j) for j in range(11))
        self.assertGreater(t(F(118,100)),F(13,4))
        self.assertGreater(t(F(1387,1000)),4)
        for k,b in ((1,2719),(3,1400),(4,1285)):
            self.assertLess(s.exponential(k)[1],F(b,1000))
        self.assertGreater(F(6,7)*(F(3,7)+(F(3,7)-F(3,16))/2),F(47,100))
        self.assertLess(F(11,15)-F(47,100)-2*(F(3,32)+F(1,18)),0)
        self.assertGreater(F(5,8)**2/(4*F(6,5)**3),F(1,18))
        self.assertGreater(F(5,3)*(1+F(1,6)+F(1,54))/F(2719,1000),F(18,25))
        for x,y,b in ((0,0,105),(0,F(1,4),4),(F(1,4),F(1,4),199)):
            P=F((1-x)*(1-y))
            Q=P*(1-2*x)*(1-2*y)
            A=2+F(x+y)/2+F(x*x+y*y)/6
            rhs=F(8157,2000)*(1-x*y)+F(b,1000)
            self.assertGreater(A**2*(P+Q/3),(rhs-A*(1-Q/16))**2)

    def test_bernstein_by_evaluation(self):
        # Nine distinct test points per variable identify a polynomial
        # of degree <=8 in each variable.
        b={(r["i"],r["j"]):F(r["numerator"],r["denominator"])
           for r in s.scalar(False)}
        self.assertEqual(len(b),81)
        self.assertGreater(min(b.values()),0)
        def basis(i,x):
            return comb(8,i)*x**i*(1-x)**(8-i)
        for m,n in combinations_with_replacement(range(9),2):
            u,v=F(m,8),F(n,8)
            a,c=u/4,v/4
            P=(1-a)*(1-c)
            Q=P*(1-2*a)*(1-2*c)
            A=2+(a+c)/2+(a*a+c*c)/6
            z=A*A*(P+Q/3)-(F(8157,2000)*(1-a*c)-(1-Q/16)*A)**2
            self.assertEqual(z,sum(val*basis(i,u)*basis(j,v) for (i,j),val in b.items()))
            self.assertEqual(z,sum(val*basis(i,v)*basis(j,u) for (i,j),val in b.items()))

    def test_obstruction(self):
        # Passing triangle on six vertices. Every conditional link has
        # two passing singletons out of five. The tempting induction fails.
        inverse=(F(5,2)-1)/4
        self.assertEqual(inverse,F(3,8))
        self.assertEqual(1+8*inverse+6*inverse**2,F(155,32))
        self.assertLess(1+8*inverse+6*inverse**2,5)

    def test_local_calculation(self):
        # Two highest triples, only one heavy at the 5/4 tilt.
        seen=Counter()
        s.audit(6,3,(0,0,1,2,3,3),6,False,5,4,False,seen)
        self.assertEqual((seen["panels"],seen["members"],seen["special"]),(1,2,1))
        self.assertEqual(seen["crosses"],4)
        # The full event is valid, including at a flat level.
        seen=Counter()
        s.audit(6,3,(0,)*6,0,True,5,4,True,seen)
        self.assertEqual((seen["full"],seen["members"],seen["light"]),(1,20,20))

    def test_separate_inclusion_tables(self):
        v,rows,cols=s.fibers(9,4)
        idx=11
        inside={i for i in range(len(v)) if (v[i]^v[idx]).bit_count()==2}
        self.assertEqual(len(inside),20)
        for families in (rows,cols):
            other=[i for group in families if idx in group for i in group if i!=idx]
            self.assertEqual(set(other),inside)
            self.assertEqual(len(other),20)

    def test_score_ties(self):
        a=s.extrema(6,3,False)
        self.assertEqual(a,s.extrema(6,3,True))
        self.assertEqual((a["trials"],a["ties"],a["unresolved"]),(125,4,0))
        self.assertLess(a["multi_max_hi"],a["cap_lo"])
        self.assertLess(a["cap_hi"],a["sharp_lo"])


if __name__=="__main__":
    main()
