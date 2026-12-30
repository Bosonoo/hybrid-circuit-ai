"""Small independent checks of TILTSIZE, no fitted weights."""
from decimal import Decimal as D, localcontext
from fractions import Fraction as F
from itertools import product
from math import comb, log2
import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import tiltsize as q


class TestSize(unittest.TestCase):
    def test_tiny_face(self):
        rows = q.drive(2,True,False)[1]
        self.assertEqual([z["size"] for z in rows],[4,2,1])
        self.assertEqual([z["numerator"] for z in rows],[1,2,4])

    def test_large_face(self):
        for j in (1,2,4,7):
            a,total = q.spectrum([(3,2)]*j+[(0,2)]*(8-j))
            self.assertEqual(a[-1],(0,2**(8-j)))
            self.assertEqual(sum(k for _,k in a),total)
            self.assertEqual(q.one_log(a,-3,5,4,total,a[-1][1],0),"tie")
            self.assertEqual(q.one_log(a,-3,5,4,total,sum(k for s,k in a if s>=-3),1),
                             "full" if j==1 else "lt")

    def test_product_probabilities(self):
        items=((0,2),(3,3),(2,2),(4,5),(1,3))
        expected=q.Counter()
        for y in product(*(range(d) for _,d in items)):
            expected[-sum(t for (t,_),b in zip(items,y) if b==0)] += 1
        for reverse in (True,False):
            a,n=q.spectrum(items,reverse)
            self.assertEqual(dict(a),expected)
            self.assertEqual(n,180)

    def test_scale(self):
        for j in range(2,7):
            matrix = tuple((-k,comb(j,k)) for k in range(j,-1,-1))
            v,w=q.optimized(matrix,-1)
            self.assertLessEqual(v,q.beta(j))
            self.assertLessEqual(q.beta(j),w)
            self.assertEqual((v,w),q.optimized(tuple((3*s,m) for s,m in matrix),-3))

    def test_adverse_bias(self):
        x=q.exception()
        self.assertEqual(x["d"],8)
        self.assertGreater(x["actual_lo"],x["comparison_hi"])

    def test_real_dimension(self):
        with localcontext() as ctx:
            ctx.prec=90
            for a,b in ((1,64),(1,4),(3,8),(19,1215),(1,1),(2,243)):
                p=F(a,b)
                d=(D(b)/a).ln()/D(2).ln()
                actual=(D(b)/a).ln() if p>=F(1,4) else d*d.ln()-(d-1)*(d-1).ln()
                u,v=q.target(p)
                self.assertLessEqual(u,F(actual)*q.SCALE)
                self.assertLessEqual(F(actual)*q.SCALE,v)

    def test_positive_and_negative_integral(self):
        for a,x in ((F(1,4),F(11,12)),(F(14,9),F(4,23))):
            l,h=q.diff(a,x)
            self.assertTrue(l>0 if a<1 else h<0)
        a,b=q.diff(F(1),F(2,3))
        self.assertLessEqual(a,0)
        self.assertGreaterEqual(b,0)

    def test_direct_enclosure(self):
        for i in range(1,4):
            spec,n=q.spectrum([(i,2),(i,3),(2*i,5),(i,3)])
            for t,m in spec[:-1]:
                count=sum(w for s,w in spec if s>t)
                for a,b in ((5,4),(2,1)):
                    z=F(a,b)
                    for closed in (False,True):
                        selected={s for s,_ in spec if s>t or s==t and closed}
                        p=F(count+closed*m,n)
                        all_w=sum(w*z**(s-t) for s,w in spec)/n
                        passing=sum(w*z**(s-t) for s,w in spec if s in selected)/n
                        tag=q.one_log(spec,t,a,b,n,int(n*p),closed)
                        if p==1:
                            self.assertEqual(tag,"full")
                            self.assertEqual(passing,all_w)
                        else:
                            self.assertEqual(tag,"lt")
                            self.assertLess(float(all_w/passing),
                                            float(1+p/passing)**(-log2(float(p))))

    def test_depth(self):
        self.assertEqual(q.depth(2)["cost_lo"],0)
        self.assertEqual(q.depth(3)["factor_lo"],6750000)
        self.assertGreater(q.depth(100)["factor_per_nat_lo"],q.depth(1000)["factor_per_nat_hi"])

    def test_grid_reversal(self):
        for fair in (True,False):
            self.assertEqual(q.drive(3,fair,False),q.drive(3,fair,True))


if __name__=="__main__":
    unittest.main()
