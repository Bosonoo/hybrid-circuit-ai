"""FOURCORNERS. Small cases with known loss contrasts and perturbation costs."""
from itertools import permutations, product
from math import exp, log
from pathlib import Path
import random
import sys
import unittest

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fourcorners_margin as gap
from fourcorners_cases import sites
from exception_sources import Audit
from fourcorners_scores import select_sources


def brute(n,edges,groups,leads):
    index={p:j for j,p in enumerate(edges)}
    rows=[]
    for m in permutations(range(n)):
        if not all((i,j) in index for i,j in enumerate(m)):
            continue
        w=[]
        for square in groups:
            w.append(min(leads[index[i,m[i]]*len(edges)+index[m.index(j),j]] for i,j in square))
        rows.append(w)
    return (max(map(min,zip(*rows))),min(map(max,rows)),max(map(max,rows))),len(rows)


class Margins(unittest.TestCase):
    def check(self,n,edges,groups,values):
        tick=lambda:None
        wanted=brute(n,edges,groups,values)
        for flip in (True,False):
            g=Audit(n,edges,flip)
            options=[select_sources(g,group) for group in groups]
            ans=gap.compare_forced(g,options,values)
            direct=gap.compare_all(n,edges,groups,values,flip,tick,17)
            self.assertEqual(direct,wanted)
            self.assertEqual(ans,direct[0])
        return wanted[0]

    def test_three_different_radii(self):
        n=6
        groups=[sites((0,1,0,1)),sites((2,3,2,3))]
        first=(2,3,4,5,0,1)
        other=(4,2,5,0,1,3)
        edges=sorted(set(enumerate(first))|set(enumerate(other)))
        d=len(edges)
        values={i:0 for i in range(d*d)}
        for m,weights in [(first,[7,1]),(other,[3,5])]:
            for group,v in zip(groups,weights,strict=True):
                for i,j in group:
                    p=edges.index((i,m[i]))*d+edges.index((m.index(j),j))
                    values[p]=gap.GAP+2*v
        result=self.check(n,edges,groups,values)
        self.assertEqual(tuple(map(gap.radius,result)),(6,10,14))

    def test_exact_zero_and_tie(self):
        for v in [-10,0,gap.GAP-1,gap.GAP]:
            self.assertEqual(gap.radius(v),0)
        self.assertEqual(gap.radius(gap.GAP+1),1)
        self.assertEqual(gap.units(float(np.float32(2.**-149))),1)
        for d,expected in [(0.,23),(1.e-6,23),(1.000001e-6,0),(-1.000001e-6,1)]:
            self.assertEqual(gap.entry([d,0]+[-1.]*21,1,0,1,0,0)["winner"],expected)

    def test_loss_and_projection(self):
        z=[[4.,1.,8.],[1.,8.,0.],[-9.,2.,0.],[3.,-5.,1.]]
        def loss(order):
            return sum(log(sum(map(exp,x)))-x[i] for i,x in zip(order,z))/len(z)
        q=[1,-1,-1,1]
        def contrast(t):
            return sum(k*(a-b) for k,(a,b,_) in zip(q,t))
        value=contrast(z)
        self.assertAlmostEqual(loss([1,0,0,1])-loss([0,1,1,0]),value/4,12)
        changed=[[a-k*value/8,b+k*value/8,c] for k,(a,b,c) in zip(q,z)]
        self.assertEqual(contrast(changed),0)
        self.assertEqual(max(abs(a-b) for i,j in zip(z,changed) for a,b in zip(i,j)),abs(value)/8)

    def test_partial(self):
        rng=random.Random(44336)
        n=6
        groups=[sites((0,1,0,1)),sites((2,3,2,3)),sites((4,5,4,5))]
        skip=set().union(*groups)
        base=[p for p in product(range(n),repeat=2) if p not in skip]
        for j in range(12):
            edges=[p for p in base if rng.random()<.77 or (p[0]+2)%n==p[1]]
            rng.shuffle(edges)
            margins={i:gap.GAP+rng.randint(-8,16) for i in range(len(edges)**2)}
            self.check(n,edges,groups,margins)


if __name__=="__main__":
    unittest.main()
