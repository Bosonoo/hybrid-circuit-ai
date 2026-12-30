"""Independent small examples for TILTSCALE."""
from collections import Counter
from decimal import Decimal as D, localcontext
from fractions import Fraction as F
from itertools import product
from math import comb
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import tiltscale as q


class TestScale(unittest.TestCase):
    def test_log_brackets(self):
        with localcontext() as ctx:
            ctx.prec=100
            for a,b in ((1,1),(1,3),(10,3),(1000**7,2401),
                        (3**150,2**238),(1095,549),(2**50-1,2**50)):
                x,y=q.bounds(a,b)
                z=F((D(a)/D(b)).ln())*q.UNIT
                self.assertLessEqual(x,z)
                self.assertLessEqual(z,y)

    def test_formula(self):
        with localcontext() as ctx:
            ctx.prec=102
            for a,b in ((3,2),(2,1),(7,2),(4,1),(34,1),(1000,1)):
                Q=F(a,b)
                T=D(a-b)/b
                for p in (F(1),F(13,25),F(7,45),F(13,3125),Q**-3,Q**-12):
                    endpoint,l,u=q.target(Q,p)
                    r=D(p.denominator)/p.numerator
                    d=r.ln()/(T+1).ln()
                    e=(r.ln() if d<=1+1/T else
                       T.ln()+d*d.ln()-(d-1)*(d-1).ln())
                    self.assertLessEqual(l,F(e)*q.UNIT)
                    self.assertLessEqual(F(e)*q.UNIT,u)
                    if p==Q**-3:
                        self.assertEqual(endpoint,a==3 and b==2)

    def test_power(self):
        for Q in (F(3,2),F(7,2),F(5),F(1000)):
            for j in range(7):
                a,b=Q.numerator**j,Q.denominator**j
                self.assertEqual(q.power(Q,a*43,b*43),j)
                self.assertEqual(q.power(Q,a*43+1,b*43),-1)
                if j>=1:
                    expected=next((i for i in range(j+1) if Q**i==F(a,b+2)),-1)
                    self.assertEqual(q.power(Q,a,b+2),expected)

    def test_actual_product(self):
        a=(((-4,2),(0,1),(-5,3)),((0,5),(-1,7)),((0,2),(-2,1)))
        xs=[tuple(s for s,w in site for _ in range(w)) for site in a]
        expected=Counter(sum(row) for row in product(*xs))
        for rev in (True,False):
            obs,n=q.polynomial(a,rev)
            self.assertEqual(n,216)
            self.assertEqual(dict(obs),expected)

    def test_face(self):
        for Q in (2,3,5,34,1000):
            for j in range(1,7):
                terms=tuple((-3*k,comb(j,k)*(Q-1)**k) for k in range(j,-1,-1))
                x,y=q.optimum(terms,-3)
                self.assertLessEqual(x,q.exponent(Q,j))
                self.assertLessEqual(q.exponent(Q,j),y)
                self.assertEqual(q.evaluate(terms,-3,F(Q),1,Q**j,x,y),
                                 "endpoint" if (Q-1)*j<=Q else "face")
                self.assertEqual(q.compare_fixed(j-1,-3,terms,Q**j,1,F(Q),2,1,False),"tie")

    def test_unequal_grids(self):
        for Q in (F(3,2),F(7,2),F(1000)):
            rows=q.palette(Q,False)
            self.assertEqual(len(set(rows)),6)
            self.assertTrue(all(Q*w>=sum(t for _,t in row[i:])
                                for row in rows for i,(_,w) in enumerate(row)))
            x,y=q.measure(Q,2,False,True)
            self.assertEqual(y,[])
            self.assertEqual(x["lists"],21)
            self.assertEqual(x["wrong"]+x["open"]+x["fixed_wrong"]+x["fixed_open"],0)
            self.assertEqual(q.measure(Q,2,False,False),(x,y))

    def test_uniform_grids(self):
        for Q in (3,4,5,8):
            x,y=q.measure(Q,3,True)
            self.assertEqual(len(y),4)
            self.assertEqual([r["size"] for r in y],[Q**i for i in range(3,-1,-1)])
            self.assertEqual(x["wrong"]+x["open"]+x["fixed_wrong"]+x["fixed_open"],0)

    def test_fixed_at_excluded_and_closed_levels(self):
        Q=F(3)
        terms=((-4,4),(-3,2),(-1,4),(0,2))
        sites=(((0,1),(-1,2)),((0,2),(-3,2)))
        self.assertEqual(q.polynomial(sites,False),(terms,12))
        for i,(cut,t) in enumerate(terms[:-1]):
            for closed in (True,False):
                m=sum(w for z,w in terms if z>cut or z==cut and closed)
                answer=q.compare_fixed(i,cut,terms,12,m,Q,5,4,closed)
                Z=sum(w*F(5,4)**(z-cut) for z,w in terms)
                W=sum(w*F(5,4)**(z-cut) for z,w in terms if z>cut or z==cut and closed)
                if m==12:
                    self.assertEqual(answer,"full")
                    self.assertEqual(W,Z)
                else:
                    self.assertEqual(answer,"strict")
                    self.assertLess(float(Z/W),float(1+2*m/W)**float(D(12/m).ln()/D(3).ln()))

    def test_outside_class(self):
        # Hand-written spectrum with no certified product representation.
        terms=((-4,4),(-3,6),(-1,1),(0,1))
        self.assertEqual(q.compare_fixed(1,-3,terms,12,2,F(3),5,4,False),"wrong")

    def test_lost_slack(self):
        self.assertGreater(q.lost(33)["reduced_lo"],0)
        self.assertLess(q.lost(34)["reduced_hi"],0)
        self.assertGreater(q.lost(34)["kept_lo"],0)

    def test_derivative_and_endpoints(self):
        with localcontext() as ctx:
            ctx.prec=85
            r,h,v,s=map(F,("0.55","0.45","0.20","0.50"))
            Q=F(8)
            c=(r-h)/(1-r)
            d=lambda f:D(f.numerator)/f.denominator
            def fn(t):
                M=(s+t*v*h)/(1+t*v)
                A=(1+t)*v/(1+t*v)
                return (d(s)*d(s/M).ln()+d(1-s)*d((1-s)/(1-M)).ln()
                        +d(A)*d(1+c).ln()-d(A*s*h/M)*d(1+c/h).ln()
                        -d(1+c*v).ln()+d(s)*d(1+v*c/s).ln())
            z=q.gap(Q,r,h,v,s)[4]
            self.assertLess(z,F(fn(Q-1))*q.UNIT)
            self.assertLess(F(fn(Q-1))*q.UNIT-z,10000)

    def test_negative(self):
        rows=q.negative()
        self.assertEqual([r["kind"] for r in rows],["bias","dependent"])
        for r in rows:
            self.assertGreater(r["actual_lo"],r["false_hi"])


if __name__=="__main__":
    unittest.main()
