"""Independent hand, grid, and public-tape checks for PAIRWIRE."""
from collections import Counter
from fractions import Fraction as F
import itertools
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pairwire as p
import pairwire_grade as g


class Laws(unittest.TestCase):
    def test_radius(self):
        for n in range(4,14):
            a = p.simple(n, 1)
            self.assertEqual(a["gap"]*n, 2*a["denominator"])
            self.assertEqual(a["radius"], 10**12//n)

    def test_endpoint_and_bits(self):
        self.assertEqual(p.signal([1, 0, 1, 1, 0], (0, 1), 3), 5)
        self.assertEqual(p.simple(6, 2)["radius"], 187500000000)
        b = p.code(6, 1, 1, 4, 2)
        self.assertEqual((b["base"], b["limit_den"], b["at_limit"]), (2,6,1))
        self.assertEqual(p.code(6,1,0,4,2)["limit_den"],12)

    def test_all_distinct(self):
        for q in range(4, 9):
            z = p.code(q,2,1,q,3)
            self.assertEqual(z["pairs"], q*(q-1))
            self.assertEqual(z["ambiguous"],1)

    def test_gap_independent(self):
        for n in (4, 6, 17):
            for w in itertools.product((1,3), repeat=4):
                q = F(*p.gap(n, w))
                a,b,c,d = w
                g1 = [a,0,c,(n-2)*d]
                g2 = [0,b,2*c,(n-3)*d]
                tv = sum(abs(F(u,sum(g1))-F(v,sum(g2))) for u,v in zip(g1,g2))/2
                self.assertEqual(q,tv)

    def test_low(self):
        self.assertEqual(p.closed(6,3), ("low",4,0,8))
        self.assertEqual(p.f(6,3,F(1)), F(1,2))

    def test_interior(self):
        z = p.adaptive(12,4,False)
        self.assertEqual(z["found"], "middle")
        self.assertGreater(z["optimal"], z["integer"])
        self.assertGreater(z["integer"], z["fixed"])
        self.assertEqual(z, p.adaptive(12,4,True))

    def test_high(self):
        z = p.adaptive(32,3,True)
        self.assertEqual(z["found"],"high")
        self.assertEqual(z["optimal"],z["integer"])

    def test_floors(self):
        for v in range(20):
            for d in (1, 2, 13):
                a = p.gap_floor(44,v,7,d)
                x = 44*d-7*a
                self.assertGreaterEqual(x,0)
                self.assertGreaterEqual(x*x,4*v*d*d)
                self.assertTrue(x < 7 or (x-7)**2 < 4*v*d*d)

    def test_code_grids(self):
        for r in (1,2):
            for known in (0,1):
                x = p.packing(r,known,3)
                self.assertEqual(x["inside"],3)
                self.assertLessEqual(x["exact"],2)

    def test_relabel(self):
        for n in range(4,10):
            pairs = list(map(set,itertools.combinations(range(n),2)))
            count = Counter(g.signature(x,y) for x in pairs for y in pairs)
            self.assertEqual(count, g.labelled(n))
            self.assertEqual(len(count),8 if n==4 else 9)

    def test_closed_trace(self):
        self.assertEqual(g.trade(0, {1,2}, 1),0)
        self.assertEqual(g.trade(0, {0,1}, 1),1)
        self.assertEqual(g.trade(0, {0,1}, 0),0)
        self.assertEqual(g.stored_mask("x"+"0"*63+"5"),5)

    def test_tables(self):
        old = g.grade()
        for label, raw in old.items():
            self.assertEqual(raw, g.rows(label))

    def test_tampered_midpoint(self):
        records = g.rows("coupled")[:96]
        self.assertEqual(g.grade_coupled(records)["paired_last"],1)
        r = next(q for q in records if q["tick"]==5 and q["trial"]=="paired")
        r["heard"] += 7
        with self.assertRaises(AssertionError):
            g.grade_coupled(records)

    def test_missing_corner(self):
        b = [q for q in g.rows("history") if q["arm"]=="slots" and q["seed"]==1 and q["sites"]==6]
        a = g.rows("corners")[:36]
        g.grade_noise(b, a)
        a[0]["first"] = "x"+"0"*64
        with self.assertRaises(AssertionError):
            g.grade_noise(b, a)


if __name__=="__main__":
    unittest.main()
