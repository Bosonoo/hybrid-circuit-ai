"""Unit and independently labeled checks for the WEIGHWIRE readout."""
from fractions import Fraction as F
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import weighwire_grade as g


class Tests(unittest.TestCase):
    def test_two_histories(self):
        z=g.t.make()
        self.assertEqual(len(z),36)
        self.assertEqual(z[19]["truth"],"aab")
        self.assertEqual(z[3]["truth"],"aba")
        self.assertTrue(z[3]["moved"])
        self.assertEqual(z[7]["truth"],z[15]["truth"])
        self.assertNotEqual(z[7]["disjoint"],z[15]["disjoint"])

    def test_weights(self):
        z=g.t.make()
        for n in (6,7,8,12,14):
            self.assertEqual(g.independent(n,z),n*n*(n-1)**2)
        d=g.scheme(14,z)
        self.assertEqual([d['label'][i]for i in [19,7,15]],[156,156,858])
        self.assertEqual(g.mass({19},{7,15},d["label"]),F(-858,33124))
        self.assertEqual(g.mass({19},{7,15},d["types"]),F(-1,36))
        self.assertEqual(g.mass({19},{7,15},d["moved"]),F(-858,27*13**2))

    def test_noops(self):
        s=g.scheme(12,g.t.make())["moved"]
        self.assertEqual(g.mass({0},{32},s),0)
        self.assertEqual(g.mass({3,7},{3,7},s),0)

    def test_case(self):
        y=g.g.truth()
        scan={6:y,14:tuple("aac"if j==19 else v for j,v in enumerate(y))}
        damaged=tuple("aac"if j in (7,15) else v for j,v in enumerate(y))
        masks={(14,32):damaged}
        profiles={(14,j):y for j in range(11)}
        profiles[14,0]=scan[14]
        profiles[14,8]=damaged
        profiles[14,10]=scan[14]
        z,r=g.grade_one(14,y,scan,masks,profiles,g.t.make())
        self.assertEqual((z["won"],z["lost"],z["match"]),("19","0715",1))
        self.assertEqual((z["rescued"],z["interior"]),(1,127))
        self.assertEqual((z["opener"],z["rest"],z["joint"]),(1,0,0))
        self.assertEqual((r[8]["repair"],r[8]["spoil"]),(1,2))
        self.assertEqual(g.mass({19},set(),g.scheme(14,g.t.make())["label"]),F(r[7]["label"]))

    def test_earlier(self):
        s,d,empty,t=g.compute(True)
        self.assertEqual((len(s),len(d),len(empty),len(t)),(24,48,0,576))
        z=[r for r in d if r["arm"]=="tied"and r["size"]=="first"]
        self.assertEqual({v["seed"]for v in z if v["match"]},{102,103,107,109})
        self.assertEqual(sum(F(v["types"])for v in z)/12,F(1,108))
        self.assertEqual(sum(F(v["moved"])for v in z)/12,F(-41281,1336608))
        self.assertEqual(sum(F(v["label"])for v in z)/12,F(-6721159,3995671680))
        self.assertEqual(sum(r["event"]for r in t if r["size"]=="first"),19)

    def test_all_clean(self):
        y=g.g.truth()
        scan={n:y for n in range(6,25)}
        self.assertEqual(g.g.first_bad(scan,y),0)
        masks={(24,32):y}
        z,r=g.grade_one(24,y,scan,masks,{(24,j):y for j in range(11)},g.t.make())
        self.assertEqual((z["joint"],z["any_inner"],r[8]["perfect"]),(0,0,1))

    def test_zero_does_not_pass(self):
        prior=[dict(arm=a,size=b,seed=i,after=0,before=0,match=0,any_inner=0,
                    rescued=0,joint=0,opener=0,rest=0,types="0",moved="-1/2",
                    label="0",both="0")for a in g.MODES for b in g.SIZES for i in g.SEEDS]
        import contextlib,io
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertFalse(any(r["reversal"] for r in g.summary(prior,False)))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Keep assertions")
    unittest.main()
