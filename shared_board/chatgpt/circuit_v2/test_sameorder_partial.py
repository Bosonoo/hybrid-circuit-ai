"""Small exhaustive checks. Does not load neural results."""
from collections import Counter
from itertools import permutations, product
from pathlib import Path
import sys
import random
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import sameorder_partial as p


class Partial(unittest.TestCase):
    def test_sharp(self):
        # A=0, B=1, C=2, D=3. Path interiors at 4,...,9.
        whole={(i,(i+1)%4):1 for i in range(4)}
        open_paths={}
        groups=list(range(4))
        for i in range(3):
            x=4+2*i
            groups.extend(((i+2)%4,(i+3)%4))
            route=[i+1,x,x+1,i]
            for a,b in zip(route,route[1:]):
                open_paths[a,b]=3
        whole.update(open_paths)
        # Supply unique isolated fillers and check actual realized hits.
        visits=[tuple(range(4))]
        for a,b in open_paths:
            for _ in range(3):
                q=list(range(100+4*len(visits),104+4*len(visits)))
                q[groups[a]]=a
                q[groups[b]]=b
                visits.append(tuple(q))
        self.assertEqual(len(set(visits)),28)
        hist=Counter()
        for j,seq in enumerate(visits):
            hits=[z for z in zip(seq,seq[1:]+seq[:1]) if z in whole]
            self.assertEqual(len(hits),1 if j else 4)
            hist.update(hits)
        self.assertEqual(hist,whole)
        best,order=p.exact.solve(10,whole)
        self.assertEqual(best,3)
        self.assertEqual(p.certify(10,whole,open_paths,1,best,order)[:2],(0,2))
        # Exhaust all 10! orders. Isolated filler vertices are irrelevant.
        both,only,checked=51,51,0
        for v in permutations(range(10)):
            # v gives the position of each vertex rather than vice versa.
            partial=sum(w for (u,z),w in open_paths.items() if v[u]>v[z])
            x=partial+sum(v[i]>v[(i+1)%4] for i in range(4))
            if x<both:
                both=x
            if partial<only:
                only=partial
            checked+=1
        self.assertEqual((checked,both,only),(3628800,3,0))

    def test_two_contexts(self):
        edges=[(0,2),(0,3),(1,2),(1,3),(2,0),(3,1)]
        arcs,squares=p.orient(p.op.roles(edges,(0,1,0,1)))
        sel=p.choices(squares,lambda _,a,b:edges[a][1]==2)
        total,mass,all4,hits=p.tally(4,edges,[(6,arcs,squares)],{(0,):sel},
                                       False,lambda:None,1)
        self.assertEqual((total,all4[0,]),(2,0))
        g=p.by_arc(arcs,mass,sel)
        opt,order=p.exact.solve(6,g)
        self.assertEqual(p.certify(6,g,p.by_arc(arcs,hits[0,],sel),0,opt,order)[:2],(1,0))

    def test_irregular(self):
        rng=random.Random(811901)
        for n in (4,5,6,7):
            for it in range(9):
                forced={(k,(k+2)%n) for k in range(n)}
                edges=sorted({(r,c)for r,c in product(range(n),repeat=2)
                              if (r>=2 or c>=2) and rng.random()<.77}|forced)
                groups=p.op.roles(edges,(0,1,0,1))
                arcs,squares=p.orient(groups)
                z=sum(map(len,groups))
                h={q for q in arcs if rng.random()<(.15+.1*it)}
                gold=Counter()
                remain=Counter()
                L=N=0
                for v in permutations(range(n)):
                    if not all(t in edges for t in enumerate(v)):
                        continue
                    N+=1
                    selected=[edges.index(t) for t in enumerate(v)]
                    row=[t for t in selected if edges[t][0]<2]
                    col=[t for t in selected if edges[t][1]<2]
                    active=h.intersection(product(row,col))
                    gold.update(active)
                    if len(active)<4:
                        remain.update(active)
                    else:
                        L+=1
                for reverse in (False,True):
                    total,mass,complete,hits=p.tally(n,edges,[(z,arcs,squares)],{(0,):h},
                                                      reverse,lambda:None,11)
                    self.assertEqual((total,complete[0,]),(N,L))
                    self.assertEqual(Counter({q:mass[q] for q in h}),gold)
                    self.assertEqual(hits[0,],gold-remain if reverse else remain)
                g=p.by_arc(arcs,gold,h)
                opt,order=p.exact.solve(z,g)
                p.certify(z,g,p.by_arc(arcs,remain,h),L,opt,order)

    def test_uniform(self):
        for d,e in ((2,2),(2,3),(3,2),(3,3)):
            sub=list(product(range(d),range(e)))
            for mask in range(1<<(d*e)):
                active={v for j,v in enumerate(sub) if mask>>j&1}
                g=Counter()
                residual=Counter()
                L=0
                for a,b in permutations(range(d),2):
                    for c,f in permutations(range(e),2):
                        seq=(a,2*d+c,d+b,2*d+e+f)
                        pairs=[(a,c),(b,c),(b,f),(a,f)]
                        q=[(seq[i],seq[(i+1)%4])for i,z in enumerate(pairs) if z in active]
                        g.update(q)
                        if len(q)==4:
                            L+=1
                        else:
                            residual.update(q)
                n=2*(d+e)
                S,order=p.exact.solve(n,g)
                self.assertEqual(S,len(active)*(d-1)*(e-1))
                self.assertEqual(p.certify(n,g,residual,L,S,order)[:2],(S-L,0))

    def test_bad_counts(self):
        with self.assertRaises(AssertionError):
            p.certify(2,{(0,1):3},{(0,1):4},0,0,[0,1])
        with self.assertRaises(AssertionError):
            p.certify(2,{(0,1):3},{(1,0):3},0,0,[0,1])


if __name__=="__main__":
    unittest.main()
