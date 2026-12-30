"""Independent discrete, interval and asymptotic checks for TIDEWAY."""
import itertools as it
from collections import Counter
from fractions import Fraction as F
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import tideway as t
import tideway_grade as g

S=t.S
YES="111"


class Labels(unittest.TestCase):
    def setUp(self):
        self.deck=g.make()

    def test_agree(self):
        for row,item in zip(self.deck,t.pair.histories(6),strict=True):
            who,first,last,r,s,k=item
            self.assertEqual((row["a"],row["b"]),first)
            self.assertEqual((row["c"],row["d"]),last)
            self.assertEqual((row["real"],row["second"]),(r,s))
            self.assertEqual(k,g.copies(row,6))
            v,p=t.plan(item)
            self.assertEqual(row["truth"],"".join(g.ROLES[j] for j in p))
            self.assertEqual(len(v),12)

    def test_explicit(self):
        for n in range(6,12):
            edges=list(it.combinations(range(n),2))
            count=Counter(g.category(a,b) for a,b in it.product(edges,repeat=2))
            self.assertEqual(len(count),9)
            for m in self.deck:
                q=(m["a"],m["b"]),(m["c"],m["d"])
                self.assertEqual(count[q],g.copies(m,n))

    def test_disjoint(self):
        for n in (6,20,1000):
            count=lambda pred:sum(g.copies(q,n) for q in self.deck if pred(q))
            raw=count(lambda q:q["disjoint"])
            active=count(lambda q:q["disjoint"] and q["moved"])
            self.assertEqual(raw,4*math.comb(n,2)*math.comb(n-2,2))
            self.assertEqual(F(active,raw),F(2,n))
            g.finite(self.deck,[YES]*36,n)

    def test_no_move(self):
        values=[YES if not m["moved"] else "100" for m in self.deck]
        self.assertEqual(g.limit(self.deck,values),(1,0,0,2))
        for n in g.WIDTHS:
            a=g.finite(self.deck,values,n)
            self.assertEqual(a["right"]+a["moves"],a["total"])
            self.assertEqual(a["active"],0)

    def test_optimal(self):
        # Use only the opening bit, a local real mark and public time.
        values=[]
        for m in self.deck:
            high={0}
            middle=set()
            used=False
            picks="a"
            for a,b,c in (("a","b","real"),("c","d","second")):
                if m[c]:
                    edge={m[a],m[b]}
                    high.difference_update(edge)
                    if not used:
                        middle=edge-{0}
                    used=True
                out=high or middle
                picks+=g.ROLES[next(iter(out))] if len(out)==1 else "x"
            values.append(g.judge(m["truth"],picks))
        self.assertEqual(g.limit(self.deck,values),(1,F(3,4),F(1,2),F(1,2)))

    def test_reject(self):
        with self.assertRaises(AssertionError):
            g.limit(self.deck,[YES]*36)
        self.assertEqual(g.limit(self.deck,["1u1"]*36),(-1,)*4)

    def test_intervals(self):
        data=[(S//8,S//4),(S//8,S//2),(S//4,S//2)]
        for lo,hi in ((6,6),(6,10),(7,0)):
            bound=t.grouped(data,lo,hi)
            for n in range(lo,(hi or 200)+1):
                for a,b,c in it.product(*data):
                    q=F(a+b+(n-2)*c,n)
                    self.assertLessEqual(bound[0],q)
                    self.assertGreaterEqual(bound[1],q)

    def test_strict(self):
        low=S//(12*10**6)
        path=[[(x,y),(0,0)] for x,y in ((low,low),(low,low+1),(low+1,low+1))]
        self.assertEqual(t.classify(path,(0,0,0))[0],"0u1")
        self.assertEqual(g.joins([(6,6),(7,11),(21,0)]),[(6,11),(21,0)])

    def test_unbounded(self):
        s=[dict(low=6,high=9,right="101"),dict(low=10,high=0,right="110")]
        for n,z in ((6,"101"),(9,"101"),(10,"110"),(0,"110"),(10**80,"110")):
            self.assertEqual(g.get(s,n),z)


if __name__=="__main__":
    t.old.setup()
    unittest.main()
