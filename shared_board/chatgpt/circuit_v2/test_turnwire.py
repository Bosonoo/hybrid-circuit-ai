"""TURNWIRE. Strict thresholds, reference digits and covered tails."""
from decimal import Decimal as D,localcontext
from fractions import Fraction as F
from pathlib import Path
import unittest
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import turnwire_grade as g


class Turning(unittest.TestCase):
    def test_closed_thresholds(self):
        s=2**160
        t=s//10**6
        for a,b,expected in [(0,0,"z"),(1,t,"a"),(-t,-1,"b"),(-1,1,"u"),
                             (t,t+1,"u"),(t+1,s,"p"),(-s,-t-1,"m"),(-t-1,-t,"u")]:
            self.assertEqual(g.states(a,b),expected)
        self.assertEqual(g.codes(D("0.000001")),"a")
        self.assertEqual(g.codes(D("-0.000001")),"b")

    def test_rounding_near_a_point(self):
        # The reference trace has many more digits than the default
        # 28-digit context. Compare the stored decimal as a fraction.
        y=D("0.000000987654321123456789109384602047119836245713311882")
        s=2**160
        v=F(y)*s
        low=v.numerator//v.denominator
        self.assertTrue(low<=v<=low+1)
        with localcontext() as ctx:
            ctx.prec=28
            self.assertFalse(low<=y*s<=low+1)

    def test_example(self):
        seed,arm,r,e,side=1,"test",1,11,1
        leaves={}
        probes={}
        audit={}
        scale=2**160
        for j in (0,1):
            h=(seed,arm,r,j)
            cut=1538+j
            probes[h]=dict(visits=2,undecided=0)
            for a,b,code in [(1536,cut-1,"m"),(cut,2047,"p")]:
                z=scale if code=="p" else -scale
                leaves[h+(a,)]=dict(a=a,b=b,low=z,high=z,kind=code)
            for n in (1536,1537,1538,1539,2048):
                audit[h+(n,)]=dict(raw="1" if n>=cut else "-1")
        groups=g.uncover(seed,arm,r,e,side,leaves,probes,audit)
        self.assertEqual([v["success"] for v in groups],[1,2,1])
        self.assertEqual([v["end"] for v in groups],[1537,1538,0])
        leaves[(1,arm,1,1,1539)]["a"]+=1
        with self.assertRaises(AssertionError):
            g.uncover(seed,arm,r,e,side,leaves,probes,audit)

    def test_full_screen(self):
        self.assertEqual(g.inputs(),{(104,"slots"):(1,16,-1),(110,"tied"):(3,23,1)})


if __name__=="__main__":unittest.main()
