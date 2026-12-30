"""MASSWIRE. Interval, symmetry and evidence checks. Standard Python only."""
from decimal import Decimal as D, localcontext
import itertools
import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import masswire_bound as b
import masswire_grade as g


class Bounds(unittest.TestCase):
    def test_point(self):
        with localcontext() as dc:
            dc.prec=90
            for q in (0,1,7,11,100,122,159,160,200,10000):
                for off in (-1,0,1):
                    for sign in (1,-1):
                        x=sign*(q*b.S+off)
                        a,c=b.logistic(x)
                        truth=D(b.S)/(1+(-D(x)/b.S).exp())
                        self.assertTrue(a<=truth<=c)
                        self.assertLess(c-a,10**6)

    def test_reduction(self):
        with localcontext() as dc:
            dc.prec=84
            for j in range(1,1500):
                x=((13*j*j+71*j)*18143217*b.S//83719)%(170*b.S)
                a,c=b.logistic(x)
                self.assertTrue(a<=D(b.S)/(1+(-D(x)/b.S).exp())<=c)

    def test_exact_weights(self):
        self.assertEqual(b.scalar(2.**-149),2**11)
        self.assertEqual(b.scalar(-.25),-b.S//4)

    def test_mul(self):
        for x,y in itertools.product(((-17,18),(-33,-7),(9,12),(8,8)),repeat=2):
            lo,hi=b.mul(x,y)
            vals=[u*v for u in x for v in y]
            self.assertEqual(lo,min(vals)//b.S)
            self.assertEqual(hi,-(-max(vals)//b.S))

    def test_affine(self):
        s=b.S
        self.assertEqual(b.affine([[-s,2*s]],[s],[(s,3*s),(-s,4*s)]),[(-4*s,8*s)])

    def test_blend(self):
        for x,y in itertools.product(((5,8),(-20,-6),(-1,7)),repeat=2):
            w=(b.S//4,b.S//2)
            z=[(b.S-c)*a+c*d for a,d,c in itertools.product(x,y,w)]
            self.assertEqual(b.blend(x,y,w),(min(z)//b.S,b.up(max(z),b.S)))

    def test_tie_clusters(self):
        lo,hi=b.ZERO,b.ONE
        x=b.decide([[hi,lo,lo,lo],[lo,hi,hi,lo],[lo,lo,hi,lo]])
        self.assertEqual(x[0],(0,6,2))
        uncertain=b.decide([[(0,b.S),lo,lo,lo],[lo,hi,hi,lo],[lo,lo,lo,hi]])
        self.assertEqual(uncertain[0],(-1,6,6))

    def test_cover(self):
        class Toy:
            def process(self,l,h):
                one,zero=b.ONE,b.ZERO
                result=[one,zero,zero,zero]
                if not h and l<200:
                    result=[(0,b.S)]*4
                return [result]*3
        q,k=b.partition(Toy(),False)
        self.assertEqual(b.partition(Toy(),True),(q,k))
        self.assertEqual(q[0][0],65)
        self.assertEqual(q[-1][1],0)
        self.assertTrue(all(x[1]+1==y[0] for x,y in itertools.pairwise(q)))

    def test_history(self):
        q=g.grade()
        for k,v in q.items():
            self.assertEqual(v,g.read("mass_"+k))
        self.assertEqual(len(q["ticks"]),144)
        self.assertEqual(len(q["periods"]),96)


if __name__=="__main__":
    unittest.main()
