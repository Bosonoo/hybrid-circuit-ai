"""Checks for FOURCORNERSR comparison. No private files or numerical packages."""
from collections import Counter
from itertools import permutations, product
from pathlib import Path
from random import Random
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import fourcornersr_compare as a


class Check(unittest.TestCase):
    def test_all_tiny(self):
        for n in (1,2,3):
            full=list(product(range(n),repeat=2))
            for mask in range(1<<len(full)):
                g=[x for i,x in enumerate(full) if mask&(1<<i)]
                k=sum(all((j,y) in g for j,y in enumerate(p)) for p in permutations(range(n)))
                for reverse in (True,False):
                    self.assertEqual(a.matching_count(n,g,reverse),k)
        with self.assertRaises(AssertionError):
            a.matching_count(3,[(0,0),(0,0)])

    def test_top_decision(self):
        r=Random(1031)
        for n in (4,5,6):
            g=[(i,j) for i,j in product(range(n),repeat=2) if i>=2 or j>=2]
            p=(0,1,0,1,0,1)
            for _ in range(15):
                models=[[r.randrange(n) for _ in g] for _ in range(2)]
                kept=a.keep(g,p,*models)
                count=0
                for f in permutations(range(n)):
                    if not all((j,q) in g for j,q in enumerate(f)):
                        continue
                    good=True
                    for i,j,m in product(range(2),repeat=3):
                        row=g.index((i,f[i]))
                        col=g.index((f.index(j),j))
                        good &= (i^j^m) not in (models[m][row],models[m][col])
                    count+=good
                self.assertEqual(count,a.matching_count(n,kept))

    def test_one_bad_side(self):
        g=[(0,3),(2,1),(2,2),(4,3)]
        block=(0,1,0,1,3,4)
        self.assertEqual(a.keep(g,block,[5,3,4,3],[4,5,3,4]),g[2:])
        self.assertEqual(a.keep(g,block,[5,5,4,3],[5,5,3,4]),g)

    def test_distribution(self):
        self.assertEqual(a.moments({0:9,1:4,2:3,33:7}),(23,14,2,21,(11,3,0,0,0,7)))
        self.assertEqual(a.moments({0:5}),(5,0,0,0,(0,)*6))
        for invalid in (Counter(),{64:3},{-1:2},{1:-3}):
            with self.assertRaises(AssertionError):
                a.moments(invalid)

    def test_boundaries(self):
        self.assertEqual(a.flags(20,10,3,12,2,2,True,True),
                         dict(primary=1,majority=0,strength=0,controls_zero=0))
        self.assertTrue(all(a.flags(20,11,3,13,0,0,True,True).values()))
        for u,v,p,q in ((11,0,True,True),(2,3,True,True),
                        (3,1,False,True),(1,2,True,False)):
            self.assertEqual(a.flags(20,11,3,13,u,v,p,q)["primary"],0)

    def test_tie(self):
        self.assertEqual(a.decode("aw.x",3),(0,22,23))
        with self.assertRaises(AssertionError):
            a.decode("aby",3)


if __name__=="__main__":
    unittest.main()
