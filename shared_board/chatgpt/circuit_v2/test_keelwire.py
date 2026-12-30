"""KEELWIRE. Independent direct checks, algebraic controls and edge cases."""
from fractions import Fraction as F
from itertools import product,permutations
from math import comb
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import keelwire as k
import keelwire_blocks as blocks
import keelwire_rates as grid


class Checks(unittest.TestCase):
    def test_prescribed(self):
        # Disjoint until and after the pivot. The late pair supplies both.
        z=((1,),(1,),(2,),(2,),(3,),(3,),(4,),(4,))
        for p in (3,4):
            self.assertEqual(k.survive(4,z,("shift",p,0)),{2*p-2,2*p-1})

    def test_cost(self):
        a=((1,),(1,3),(2,),(2,),(3,))
        b=((1,),(1,),(2,),(2,3),(3,))
        self.assertEqual(k.survive(3,a,("shift",3,0)),{0,4})
        self.assertEqual(k.survive(3,b,("shift",3,0)),{4})

    def test_block(self):
        for t in (2,3,4,5):
            for mode in k.modes(t):
                p=mode[1]
                iso=tuple(sorted([(i,)for i in range(1,t+1)for _ in range(2)]))
                self.assertEqual(k.warranty(t,iso,mode),2)
                self.assertEqual(k.survive(t,iso,mode),{2*p-2,2*p-1})
                self.assertEqual(grid.formula(t,mode),k.inc(t,mode))

    def test_dense(self):
        # Two returns outside the isolated pivot, at each of two pairs.
        z=((1,),(1,),(2,3),(2,3),(4,5),(4,5))
        self.assertEqual(k.warranty(5,z,("end",1,5)),6)
        self.assertEqual(k.warranty(5,z,("whole",1,5)),2)
        # Four counted origins, two from the day immediately after the low.
        c=((1,2),(1,2),(3,),(3,),(4,),(4,))
        self.assertEqual(k.warranty(4,c,("whole",1,2)),4)

    def test_fresh(self):
        # Directly enumerate oriented pairs instead of drawing the exterior first.
        n=5
        pairs=tuple(permutations(range(n),2))
        hits=0
        for (a,b),(c,d),(e,f) in product(pairs,repeat=3):
            hits+=int(a==c and d!=b and not {a,b,d}.intersection((e,f)))
        self.assertEqual(F(hits,len(pairs)**3),k.small(2,3,3,n))

    def test_top_without_partner(self):
        # Column (2,3) above singleton 1. Its first mate stays isolated below 1.
        # Any location of the remaining columns is allowed subject to these.
        for perm in permutations([1,2,4,6]):
            r={v:i for i,v in enumerate(perm)}
            if not r[6]>r[1]>max(r[2],r[4]):continue
            r[blocks.X]=-1
            z=blocks.w.projections(False)[0][2,4]
            self.assertLessEqual(len(blocks.surviving(r,z)),1)

    def test_ratios(self):
        z=blocks.factors()
        self.assertEqual(len(z),336)
        for row in z:self.assertGreater(F(row["p"]),0)

    def test_powers(self):
        for u in (2,37,1<<16):
            for a in (0,7,10):
                for j in (0,1,2,3,44):
                    x=F(a,10)**j
                    self.assertLessEqual(grid.power(a,10,j,u,False),x*u)
                    self.assertGreaterEqual(grid.power(a,10,j,u,True),x*u)
        self.assertEqual(grid.rounded(F(-21,10),True),-2)

    def test_dense_exterior_grid(self):
        g=16
        t,n=1<<(2*g),1<<(3*g)
        rows={key:grid.row(t,n,g,key,mode,limit)
              for key,mode,limit in grid.designs(t,g)}
        for x,y in (("one","complete"),("complete","terminal"),("three","one"),
                    ("drift","terminal"),("one","drift")):
            self.assertLess(rows[x]["upper12"],rows[y]["lo12"])
        self.assertLess(rows["drift"]["upper12"],-7*grid.OUT)
        self.assertGreater(rows["drift"]["lo12"],-9*grid.OUT)

    def test_late_leader(self):
        for t in (3,6,13,21):
            for p in (3,t):
                mode=("shift",p,0)
                c=k.inc(t,mode)
                self.assertEqual(c[2,3],8*(t-1)-4*(p-2))
                self.assertEqual(c[3,4],48*comb(t-p,2))
                n=10**7
                # A direct check of the leading deficit of this lower bound.
                amount=(2-k.expected(t,n,c))*n
                self.assertLess(abs(amount-4*(p-2)),F(1,500))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Keep assertions")
    unittest.main()
