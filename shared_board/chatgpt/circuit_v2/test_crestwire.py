"""Regression suite for the four-level transmission protocol."""
import unittest
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import crestwire as c
import markwire_cases as cases


class Direct(unittest.TestCase):
    def test_all_pairs(self):
        # Noisy receipt of g_h(1+g_i) determines the triple count,
        # even when h has two contacts and i has only one retained.
        for a in range(8):
            for b in range(8):
                H={u for u in range(3)if a>>u&1}
                G={u for u in range(3)if b>>u&1}
                if len(H)>2:continue
                for i,j in ((0,1),(1,2),(2,0)):
                    y=sum((q in H)*(1+(q in G))for q in (i,j))
                    self.assertEqual(c.intersection(y,len(H),len(G&H)),len(H&G&{i,j}))

    def test_sides(self):
        for t in (F(1,8),F(1,800),F(1,10**40)):
            for a,b in product(range(2),repeat=2):
                self.assertGreaterEqual(c.active(1,a,1,t)-c.active(0,b,1,t),1+t)
            for a in range(2):
                self.assertGreaterEqual(abs(c.active(a,0,0,t)-c.active(a,1,0,t)),1+t)

    def test_intact(self):
        m=7
        for i in range(m):
            g,b=c.description(1<<(m+i),m,i)
            self.assertEqual(sum(g+b),0)
            for t in range(1<<i):
                r=c.description(t<<m,m,i)[1]
                self.assertEqual(sum(r)%2,1)

    def test_bad_tag(self):
        with self.assertRaises(AssertionError):c.intersection(3,2,0)
        with self.assertRaises(AssertionError):c.intersection(2,1,0)

    def test_parallel(self):
        # One deleted mark followed by two equal sets, with a final
        # coordinate intersecting several earlier ones in one site.
        e=[(0,3),(1,2),(2,1),(2,3),(1,2),(2,3),(3,1),(1,2)]
        w=cases.build(4,0,e)[0]
        def view(r,sites,floor):
            if len(r.reports)>=4:
                self.assertEqual(r.rep,(True,True,False,True))
                self.assertEqual(r.dots[1][2],2)
                self.assertEqual(r.dots[0][3],1)
                self.assertEqual(r.dots[1][3],1)
        for idle in (0,1):
            y=list(c.simulate(w,7,4,idle,lambda e,h:(-1)**(e+h),trace=view))
            self.assertEqual([int(q>0)for q in y[-1]],list(cases.forward(w,8)[-1]))

    def test_all_signs_two_by_four(self):
        # Shorter k=3, m=2 under the P=3 noise, not the P=2 claim.
        w=cases.build(4,0,[(0,1),(2,1),(3,0),(1,0)])[0]
        target=cases.forward(w,4)[-1]
        for idle,signs in product((0,1),range(256)):
            y=list(c.simulate(w,3,2,idle,lambda e,h:1-2*((signs>>(2*e+h))&1)))[-1]
            self.assertEqual(tuple(int(q>0)for q in y),target)

    def test_long_word(self):
        k,m=57,29
        w=cases.build(4,1,[(0,1),(2,1),(1,3),(1,2)]*14+[(0,3),(0,2)])[0]
        for idle in (0,1):
            z=c.simulate(w,k,m,idle,lambda e,h:-1,10**40,K=1001,regime="beyond")
            y=list(z)[-1]
            self.assertEqual(tuple(int(q>0)for q in y),cases.forward(w,k+1)[-1]+(0,))

    def test_opening_contact(self):
        for q in range(7):
            e=[(0,1) if t==q else (1,2) for t in range(6)]
            w=cases.build(4,0,e)[0]
            for idle in (0,1):
                path=c.simulate(w,5,3,idle,lambda e,h:F(2,3))
                for v,y in zip(path,cases.forward(w,6)[1:],strict=True):
                    self.assertEqual(tuple(int(a>0)for a in v),y)


if __name__=="__main__":
    unittest.main()
