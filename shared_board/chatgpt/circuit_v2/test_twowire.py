"""Proof defenses and exchange checks for TWOWIRE."""
import sys
import unittest
from fractions import Fraction as F
from pathlib import Path
from itertools import product
sys.path.insert(0,str(Path(__file__).resolve().parent))

import twowire as t
import twowire_check as g
import twowire_confirm as v
import twowire_span as p


class Symbols(unittest.TestCase):
    def test_small(self):
        expected=((3,2),(5,4,3),(7,6,5,4),(9,8,8,7,7),(11,10,10,10,10,10))
        for q,u in enumerate(expected,2):
            for s,a in enumerate(u):
                den,ok=t.threshold(q,s)
                self.assertEqual(den,a)
                self.assertEqual(not ok,(q,s)in ((3,2),(4,3),(5,3),(5,4)))

    def test_ambiguous(self):
        d=t.make(5,3)
        self.assertEqual(d.labels[d.d(2,1)],(2,1))
        self.assertNotEqual(d.d(2,1),d.d(2,0))
        self.assertEqual(d.d(3,1),d.d(3,0))
        self.assertEqual(d.panels[2][0][d.d(2,1)],0)
        self.assertEqual(d.panels[2][0][d.d(1,1)],1)

    def test_duplicate(self):
        d=t.make(6,4)
        self.assertEqual(d.panels[4][0][:2],(4,4))
        self.assertEqual(d.panels[4][1],0)
        self.assertTrue(any(-1 in row for row,cut in d.panels.values()))

    def test_ruler(self):
        for q in (5,6):
            u=p.certificate(q,7 if q==5 else 10,0,q-1)
            tree=bytes.fromhex(u["tree"])
            self.assertEqual(v.check(q,u["bound"],{0,q-1},False,tree,True)[0],u["nodes"])
            with self.assertRaises(AssertionError):
                v.check(q,u["bound"],{0,q-1},False,tree+b"\0",False)

    def test_relax(self):
        # For five labels the ruler 0,1,2,4,7 has span seven. We must
        # not prove that span strictly below eight is impossible.
        with self.assertRaises(ValueError):
            p.certificate(5,8,0,1)
        with self.assertRaises(AssertionError):
            v.check(5,8,{0,1},False,b"\0",False)
        with self.assertRaises(AssertionError):v.valid([])

    def test_grid(self):
        for q in (2,3,5,7,14):
            for s in range(q):
                r=g.panels(q,s)
                self.assertEqual(r["records"]+r["merged"],2*q)
                self.assertEqual(r["unused"]+r["identical"],r["closed"]*r["sums"])

    def test_repeat(self):
        for q,s in ((2,1),(3,2),(4,2),(4,3),(5,3),(5,4),(6,5)):
            d=t.make(q,s)
            a=g.inventory(q,s,5)
            u=F(1,2*d.P)*(1 if d.closed else 1-F(1,10**18))
            for e,f in product((-1,1),repeat=2):
                one,two=t.simulate(a,(1,len(a)-1),(len(a)-1,1),d,e*u,f*u,10**21)
                self.assertEqual(tuple(v.index(max(v))for v in two),a+(0,))

    def test_closed_impossible(self):
        for q in (3,4):
            for h in range(q+1):
                possible=sum(abs(z-h)==1 for z in range(q+1))
                self.assertLess(possible,q)

    def test_q(self):
        with self.assertRaises(ValueError):t.make(3,3)
        with self.assertRaises(ValueError):t.make(1,0)


if __name__=="__main__":unittest.main()
