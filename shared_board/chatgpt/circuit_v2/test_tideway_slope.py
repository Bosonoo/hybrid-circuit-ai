"""Finite consistency checks for the extra correlation calculation in TIDEWAY."""
from decimal import Decimal as D,localcontext
from fractions import Fraction as F
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import tideway_slope as t

S=t.S


class Slopes(unittest.TestCase):
    def bounded(self,a,f):
        self.assertLessEqual(a[0],f*S)
        self.assertGreaterEqual(a[1],f*S)

    def test_product(self):
        z=t.Box(6,0)
        c=F(z.x[1][0],S)
        y=t.sub(t.base(t.U),t.factor(z.x,2))
        q=z.mul(y,z.x)
        self.bounded(q[1],c*(1-2*c))
        for k in range(61):
            x=F(k,360)
            self.bounded(q[0],x*(1-2*x))
            self.bounded(q[2],1-2*(x+c))

    def test_cancel(self):
        z=t.Box(6,0)
        direct=t.sub(z.x,z.x)
        self.assertNotEqual(direct[0],t.Z)
        self.assertEqual(z.trim(direct)[0],t.Z)

    def test_probability(self):
        for lo in range(33):
            for hi in range(lo,33):
                for i in (lo,(lo+hi)//2,hi):
                    self.bounded(t.fourth((S*lo//32,S*hi//32)),F(i*(32-i),1024))

    def test_sigmoid(self):
        with localcontext() as dc:
            dc.prec=90
            for limits in ((6,9),(8,8),(6,0)):
                z=t.Box(*limits)
                c=D(z.x[1][0])/S
                for a in (-10,-2,4,5):
                    g=z.sig(t.factor(z.x,a))
                    f=lambda x:1/(1+(-a*x).exp())
                    for n in range(limits[0],(limits[1] or 100)+1):
                        x=D(1)/n
                        self.bounded(g[0],f(x))
                        self.bounded(g[1],f(c))
                        if abs(x-c)>D("1e-35"):
                            self.bounded(g[2],(f(x)-f(c))/(x-c))

    def test_families(self):
        with localcontext() as ctx:
            ctx.prec=78
            for arm in ("tied","slots"):
                model=t.old.original.initial(None,arm,7).eval()
                net=t.v.Interval(model)
                w=t.model_weights(model)
                for j,item in enumerate(t.original.pair.histories(6)):
                    n=6+j%6
                    lo,hi=(n,n) if j%2 else (6,0)
                    box=t.Box(lo,hi)
                    u,labels=t.original.plan(item)
                    r=box.steps(net,u)
                    truth=t.original.witness(w,item,n)
                    t.original.contain([[k[0] for k in row] for row in r],truth)
                    out,_=t.classify(r,labels,box)
                    direct,_=t.original.classify(t.original.walk(net,u,n,n),labels)
                    for a,b in zip(out,direct,strict=True):
                        if a!="u":
                            self.assertEqual(a,b)

    def test_overlap(self):
        token=lambda x,y,z:dict(low=x,high=y,right=z)
        left=[token(6,9,"110"),token(10,0,"u1u")]
        right=[token(6,8,"110"),token(9,10,"110"),token(11,0,"010")]
        t.same(left,right)
        t.same(right,left)
        right[-1]["right"]="000"
        with self.assertRaises(AssertionError):
            t.same(left,right)


if __name__=="__main__":
    t.old.setup()
    unittest.main()
