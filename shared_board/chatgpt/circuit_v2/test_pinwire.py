"""PINWIRE and INKWIRE. Mathematics, negative tests and numerical cross-checks."""
from decimal import Decimal as D, localcontext
from fractions import Fraction as F
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import pinwire_jet as j
import pinwire_certify as c
import pinwire_reference as ref
import pinwire_finite as f
import pinwire_grade as g
import inkwire_exact as e
from masswire_bound import S, ONE, ZERO
import torch


class Coefficients(unittest.TestCase):
    def inside(self,v,t):
        raw=t*S
        self.assertLessEqual(v[0],raw)
        self.assertGreaterEqual(v[1],raw)
        self.assertLessEqual(v[1]-v[0],5000)

    def test_tanh(self):
        z=(ZERO,ONE)+(ZERO,)*6
        y=j.jet(z)
        for v,t in zip(y,(0,1,0,F(-1,3),0,F(2,15),0,F(-17,315)),strict=True):
            self.inside(v,t)

    def test_logistic(self):
        z=(ZERO,ONE)+(ZERO,)*5
        for v,t in zip(j.sigma(z),(F(1,2),F(1,4),0,F(-1,48),0,F(1,480),0),strict=True):
            self.inside(v,t)

    def test_composition(self):
        q=(ZERO,ONE,ONE,ONE,ZERO)
        u=j.jet(q)
        v=j.jet(j.times(q,-1))
        for x,y in zip(u,v,strict=True):
            self.assertLessEqual(x[0]+y[0],0)
            self.assertGreaterEqual(x[1]+y[1],0)
        for x,t in zip(u,(0,1,1,F(2,3),-1),strict=True):
            self.inside(x,t)
        self.assertEqual(j.product(q,q),(ZERO,ZERO,ONE,(2*S,2*S),(3*S,3*S)))
        self.assertEqual(j.shift(q),(ZERO,ZERO,ONE,ONE,ONE))

    def test_numeric(self):
        with localcontext() as ctx:
            ctx.prec=100
            q=(D(0),D(1),D(0),D(0),D(0))
            # At unit slope, successive rounded divisions by 3 and by 4
            # may differ in the final digit from a single division by 24.
            self.assertEqual(ref.exp(ref.scalar(q,12))[4],D(864))
            self.assertLessEqual(abs(ref.exp(q)[4]-D(1)/24),D("1e-101"))
            u=(D(1),)+q[1:]
            v=ref.quotient((D(1),)+(D(0),)*4,u)
            self.assertEqual(v,(1,-1,1,-1,1))
            self.assertEqual(ref.mult(u,v),(1,0,0,0,0))

    def test_spurious(self):
        def series(u):return tuple((S*h,S*h) for h in u)
        q={j:series([1,j,j**2]) for j in range(4)}
        b,v=j.coefficients(q,2)
        self.assertEqual(b,ONE)
        self.assertEqual(v,(ZERO,ZERO,ONE))
        q[0]=series([1,1,0])
        with self.assertRaises(AssertionError):
            j.coefficients(q,2)
        with self.assertRaises(AssertionError):
            c.box(ZERO,D("1e-56"))

    def test_exact_transfer(self):
        for r in range(1,6):
            for n in (2*r+2,8,9,1536):
                x=F(1,n)
                self.assertEqual(e.cross(r,x),e.kernel(x)**r)
        self.assertEqual(e.kernel(F(1,8)),F(1,128))
        self.assertLess(e.kernel(F(1,9)),0)


class Execution(unittest.TestCase):
    def test_cues(self):
        for r in c.ORDERS:
            self.assertEqual(f.orders(r),g.widths(r,False))
            ids=list(range(2**r))
            v,y=f.cues(r,ids,2*r+3)
            self.assertEqual(f.orders(r)[-1],1536)
            for k in ids:
                self.assertEqual(f.code(y[:,k]),g.truth(r,k))
            self.assertTrue((v[...,4]==0).all())
            self.assertTrue((v[3::4,:,:,-1]==1).all())
            self.assertTrue((v[:,:,2*r+2,:2]==0).all())

    def test_tie(self):
        z=torch.zeros(4,3,4,dtype=torch.float64)
        z[-1,0,1]=1e-6
        z[-1,1,1]=1e-6+1e-13
        z[-1,2,0]=4
        z[-1,2,1]=4
        y=torch.tensor([[1,1,2]])
        self.assertEqual(f.code(f.choices(z,y)[0]),"xbx")

    def test_family_controls(self):
        with torch.no_grad():
            for arm in ("slots","tied"):
                m=c.old.original.initial(None,arm,7).eval()
                first,second=c.check(m,dict(seed=7,arm=arm),1,True)
                term=g.index(first,"j k")
                cases={int(row["k"]):row for row in second}
                g.contrast(term,cases,1)
                m.double()
                data,row=f.grade(m,dict(seed=7,arm=arm),1,6,False)
                raw={v["j"]:v for v in data}
                g.check(raw,row,1,6)
                raw[1]["truth"]=raw[0]["truth"]
                with self.assertRaises(AssertionError):
                    g.check(raw,row,1,6)

    def test_empty_model(self):
        with torch.no_grad():
            for arm in ("slots","tied"):
                m=c.old.original.initial(None,arm,7).eval()
                for v in m.parameters():
                    v.zero_()
                first,second=c.check(m,dict(seed=7,arm=arm),2,False)
                self.assertTrue(all(r["sign"]==0 for r in first+second))

    def test_summary(self):
        rows=[]
        for i in range(12):
            rows.append(dict(seed=i,arm="slots",cold_both=1,trained_both=1,
                             trained_plus=int(i>=4),improve=int(i>=3)))
        z=g.gates("slots",rows)
        self.assertEqual((z["trained_plus_gate"],z["improve_gate"]),(0,1))


if __name__=="__main__":
    c.old.setup()
    unittest.main()
