"""Small finite tests for the two SCOREPOOL calculations."""
from collections import Counter
from itertools import product,permutations
from pathlib import Path
from random import Random
import math
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import scorepool as a
import scorepool_check as b


def labels():
    return {(i,j):(i^j,1^i^j) for i,j in product(range(2),repeat=2)}


def score(v,w,y,gap=None):
    return bool(a.rivals(v,y,gap)&a.rivals(w,y,gap))


class Checks(unittest.TestCase):
    def test_second_and_competitor(self):
        v,w=[1,2,-3],[1,-3,2]
        self.assertFalse(score(v,w,0))
        self.assertGreater(v[0]+w[0],max(x+y for x,y in zip(v[1:],w[1:])))
        self.assertTrue(score(v,[1,4,-3],0))
        self.assertTrue(score(v,[1,1,3],0))
        self.assertFalse(score(v,[1,1,3],0,0))
        self.assertFalse(score(v,[1,2,3],0,1))
        self.assertTrue(score(v,[1,2,3],0,0))
        self.assertTrue(score([2,2],[3,3],0))

    def test_finite_certificates(self):
        for n in (2,3,4):
            for items in product(range(3),repeat=2*n):
                x,z=items[:n],items[n:]
                for i in range(n):
                    best=max(min(x[k]-x[i],z[k]-z[i]) for k in range(n) if k!=i)
                    self.assertEqual(score(x,z,i),best>=0)
                    self.assertEqual(b.dominated(x,z,i),best>=0)

    def test_precision(self):
        for x in (1.0,-1.0,0.0,-0.,2.**-149,2.**-126,2.**127):
            c=a.code(x)
            self.assertEqual(a.scaled(c),int(x*a.UNIT))
            self.assertEqual(b.read_scalar(c),x)
        with self.assertRaises(AssertionError):
            a.scaled(0x7fc00000)
        with self.assertRaises(AssertionError):
            a.code(math.inf)
        v=[0,a.GAP]
        self.assertTrue(score(v,v,0))
        self.assertFalse(score(v,v,0,a.GAP))
        v[1]+=1
        self.assertTrue(score(v,v,0,a.GAP))

    def test_dfs(self):
        rng=Random(12)
        for n in range(2,8):
            edges=[(x,y)for x,y in product(range(n),repeat=2) if rng.randrange(3)]
            choices={tuple(edges.index(p) for p in enumerate(perm))
                     for perm in permutations(range(n)) if all(p in edges for p in enumerate(perm))}
            for reverse in (False,True):
                seen=[]
                for rows,cols in b.sources(n,edges,reverse,lambda:None,cap=5):
                    self.assertTrue(all(set(x)==set(y)for x,y in zip(rows,cols)))
                    seen.extend(map(tuple,rows))
                self.assertEqual(len(choices),len(seen))
                self.assertEqual(set(seen),choices)

    def test_bitmap_bruteforce(self):
        rng=Random(7133)
        for n in range(4,8):
            lab=labels()
            edges=[p for p in product(range(n),repeat=2) if p not in lab]
            cells=[list(lab)]
            idx=(1,1,1)
            op=(*idx,"show")
            for k in range(5):
                values=[[[rng.randrange(7)for _ in range(5)]for _ in edges]for _ in range(2)]
                if k in (0,1):
                    values=[[[1,2,4,3,0]if k else [4,3,0,1,2] for _ in edges]for _ in range(2)]
                m=len(edges)
                hits=np.array([k<2 or bool(rng.randrange(2)) for _ in range(m*m)]).reshape(m,m)
                bad=np.zeros((m,m),dtype=bool)
                for i,(x,_) in enumerate(edges):
                    for j,(_,y) in enumerate(edges):
                        if (x,y) in lab:
                            for p,h in enumerate(lab[x,y]):
                                v=values[p]
                                bad[i,j]|=any(v[f][h]==max(v[f]) and v[f].count(v[f][h])==1 for f in (i,j))
                d=a.flags(edges,cells,lab,values)
                r=a.flags(edges,cells,lab,values,0)
                old={tag:Counter() for tag in ("all","eligible","both","complete")}
                mass=Counter()
                for f in permutations(range(n)):
                    if any(g not in edges for g in enumerate(f)):
                        continue
                    step=0
                    won,clean=True,True
                    for (x,y),goals in lab.items():
                        i=edges.index((x,f[x]))
                        j=edges.index((f.index(y),y))
                        won &= hits[i,j]
                        clean &= not bad[i,j]
                        step+=sum(b.dominated(v[i],v[j],h) for v,h in zip(values,goals))
                    for name,ok in (("all",True),("eligible",clean),
                                    ("complete",won),("both",won and clean)):
                        if ok:
                            old[name][step]+=1
                    mass[int(won and step==8)]+=1
                for backward in (True,False):
                    count,here,tot=a.levels_by_case(n,edges,cells,{op:hits},{idx:bad},
                                    {idx:d},{idx:r},backward,lambda:None,cap=23)
                    self.assertEqual(count,sum(mass.values()))
                    for key in old:
                        self.assertEqual(old[key],here[op,key])
                    self.assertEqual(mass,tot[op,"exact"])
                if k<2:
                    self.assertEqual(mass[k],count)

    def test_simultaneous(self):
        good=[0b111,0b101]
        level=[[0]*8+[0b101],[0]*8+[0b001]]
        self.assertEqual(a.coverage(good,level,7),Counter({2:1,1:1,0:1}))
        self.assertEqual(a.moments(Counter({2:1,1:1,0:1})),(2,2,3))


if __name__=="__main__":
    unittest.main()
