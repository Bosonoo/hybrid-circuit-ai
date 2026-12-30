"""Supplementary TURNWIRE tests. Independent polynomial and function checks."""
from decimal import Decimal as D,localcontext
from fractions import Fraction as F
from pathlib import Path
import itertools
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import turnwire_model as z
import turnwire_digest as digest

S=z.S


def pt(n,d=1):
    x,r=divmod(n*S,d)
    return x,x+int(bool(r))


def exact(v,x):
    return sum(t*x**i for i,t in enumerate(v[:-1]))+v[-1]


def series(v):
    return tuple(pt(t.numerator,t.denominator) for t in v[:-1])+(z.symmetric(z.mag(pt(v[-1].numerator,v[-1].denominator))),)


class Expansion(unittest.TestCase):
    def inside(self,p,x,y):
        q=z.evaluate(p,pt(x.numerator,x.denominator))
        self.assertLessEqual(q[0],F(y)*S)
        self.assertGreaterEqual(q[1],F(y)*S)

    def test_axes(self):
        for i in [1,11,1536,3072,65535,2**23]:
            for j in [i+1,i+4,i+9,4*i]:
                a=z.axis(i,j)
                for b,c in [(i,i),(i,j),(j,j),(i+1,j)]:
                    l,h=z.segment(b,c,a)
                    self.assertTrue(-S<=l<=h<=S)
                    self.assertLessEqual(a[0]+F(l*a[1],S),F(S,c))
                    self.assertGreaterEqual(a[0]+F(h*a[1],S),F(S,b))

    def test_products(self):
        for d in range(2,13):
            a=[F((-1)**k,k+2) for k in range(d+1)]
            b=[F(3,k+7) for k in range(d+1)]
            model=z.product(series(a),series(b))
            for t,s,u in itertools.product(range(-9,10),(-1,1),(-1,1)):
                x=F(t,9)
                self.inside(model,x,exact(a[:-1]+[s*a[-1]],x)*exact(b[:-1]+[u*b[-1]],x))

    def test_derivatives(self):
        s=z.coefficients(z.O,7,True)
        h=z.coefficients(z.O,7,False)
        self.assertEqual(s[:3],[pt(1,2),pt(1,4),z.O])
        for data,truth in ((s,[F(-1,48),F(1,480),F(-17,80640)]),
                           (h,[F(-1,3),F(2,15),F(-17,315)])):
            for n,q in zip((3,5,7),truth,strict=True):
                self.assertTrue(data[n][0]<=q*S<=data[n][1])

    def test_composition(self):
        with localcontext() as ctx:
            ctx.prec=86
            for a in [-3,0,2]:
                v=[F(a),F(-1,32),F(13,500),F(1,1000),F(-1,1010)]
                for g in (True,False):
                    p=z.function(series(v),g)
                    for t,k in itertools.product(range(-20,21),(-1,0,1)):
                        x=F(t,20)
                        f=exact(v[:-1]+[k*v[-1]],x)
                        w=D(f.numerator)/f.denominator
                        y=1/(1+(-w).exp()) if g else 2/(1+(-2*w).exp())-1
                        self.inside(p,x,y)

    def test_bound(self):
        with self.assertRaises(ArithmeticError):
            z.symmetric(S<<17)
        # x**12 at order 12 contributes only to the bound.
        p=(z.O,)*6+(pt(1),)+(z.O,)*6
        obj=z.product(p,p)
        self.assertEqual(obj,(z.O,)*12+((-S,S),))
        self.inside(obj,F(-1),1)


class Coverage(unittest.TestCase):
    def test_stored_models(self):
        self.assertEqual(len(digest.audit()),10)
        self.assertEqual(digest.witnesses(),176)

    def test_missing_edge(self):
        rows=digest.g.read("turnall_margins")
        real=digest.g.read
        def missing(name):
            return rows[:-1] if name=="turnall_margins" else real(name)
        with patch.object(digest.g,"read",missing):
            with self.assertRaises(AssertionError):digest.witnesses()

    def test_weak_rival(self):
        rows=digest.g.read("turnall_margins")
        real=digest.g.read
        cell=next(t for t in rows if t["r"]=="3"and t["j"]=="0"and t["i"]=="1")
        # Preserve a strict loss at 10**-6, but destroy the larger claim.
        cell["lo"]=str(S//1000)
        def weak(name):
            return rows if name=="turnall_margins" else real(name)
        with patch.object(digest.g,"read",weak):
            with self.assertRaises(AssertionError):digest.witnesses()

    def test_short_tail(self):
        rows=digest.g.read("turnall_tail")
        real=digest.g.read
        rows[-1]["start"]=str(1+int(rows[-1]["start"]))
        with patch.object(digest.g,"read",lambda n:rows if n=="turnall_tail"else real(n)):
            with self.assertRaises(AssertionError):digest.audit()


if __name__=="__main__":unittest.main()
