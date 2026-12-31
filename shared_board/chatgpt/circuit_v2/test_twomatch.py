"""Small exhaustive comparisons for TWOMATCH."""
from collections import Counter
from itertools import permutations,combinations,product
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import twomatch_count as c
import twomatch_rank as r
import twomatch_check as audit
import twomatch as tm
import sameorder_exact as old

BOX=(0,1,0,1,8,14)


def examples(n,edges):
    ids={a:j for j,a in enumerate(edges)}
    return [tuple(ids[i,y] for i,y in enumerate(p)) for p in permutations(range(n))
            if all(a in ids for a in enumerate(p))]


def slow(assignments,edges,box,options):
    def test(a,b,d):
        return (a,b) in options
    groups=[r.local(edges,a,box) for a in assignments]
    full=kept=live=0
    links=[]
    for q in groups:
        bits=r.signature(q,test)
        arcs=r.constraints(q,bits)
        assert not r.conflict(arcs)
        full+=int(all(bits))
        kept+=len(arcs)
        if any(x[1]==y[0] or y[1]==x[0] for x,y in combinations(arcs,2)):
            live+=1
        links.append(arcs)
    pairs=Counter()
    blocked=Counter()
    for i,j in combinations(range(len(groups)),2):
        if not r.conflict(links[i]|links[j]):
            continue
        x,y=groups[i],groups[j]
        if x[:2]==y[:2]:
            side=1
            clash=edges[x[2]][0]==edges[y[3]][0] if (1,x[2]) in {
                a for a,b in links[i]} and (1,x[2]) in {b for a,b in links[i]} else edges[y[2]][0]==edges[x[3]][0]
        else:
            assert x[2:]==y[2:]
            side=0
            clash=edges[x[0]][1]==edges[y[1]][1] if (0,x[0]) in {
                a for a,b in links[i]} and (0,x[0]) in {b for a,b in links[i]} else edges[y[0]][1]==edges[x[1]][1]
        blocked[side]+=int(clash)
        pairs[side]+=1
    arr=(len(groups),full,kept,live,pairs[0],pairs[1],blocked[0],blocked[1])
    w=Counter(groups)
    z=c.count(w,test,edges)
    assert z==audit.repeated(w,test,edges)
    assert arr==z[0][:8]
    return z,links


class Tests(unittest.TestCase):
    def test_all_tiny(self):
        n=4
        edges=[(i,j)for i,j in product(range(n),repeat=2) if (i<2)!=(j<2)]
        a=examples(n,edges)
        keys=list(product(range(4),range(4,8)))
        seen=set()
        for mask in range(1<<len(keys)):
            positive={key for i,key in enumerate(keys)if (mask>>i)&1}
            (totals,first),_=slow(a,edges,BOX,positive)
            seen.add(totals[4]+totals[5])
        self.assertEqual(seen,{0,1,2,3,4})

    def test_projection(self):
        rnd=random.Random(811)
        for n in (4,5,6):
            for _ in range(12):
                edges=[(i,j)for i,j in product(range(n),repeat=2)
                       if (i>=2 or j>=2) and rnd.random()<.81]
                rnd.shuffle(edges)
                a=examples(n,edges)
                if not a:
                    continue
                weights=Counter(r.local(edges,u,BOX) for u in a)
                self.assertEqual(weights,c.project(n,edges,[BOX],lambda:None)[0])
                self.assertEqual(weights,audit.minors(n,edges,BOX,lambda:None))
                seeker=r.Ranks(n,edges)
                self.assertEqual(seeker.total,len(a))
                self.assertEqual(set(a),{tuple(sorted(seeker.unrank(k+1),key=lambda i:edges[i][0]))
                                         for k in range(len(a))})
                for q in weights:
                    self.assertEqual(q,r.local(edges,seeker.unrank(seeker.extend(q)),BOX))
                for _ in range(4):
                    keys={p for q in weights for p in product(q[:2],q[2:]) if rnd.random()<.55}
                    (out,witness),links=slow(a,edges,BOX,keys)
                    if witness:
                        _,x,y=witness
                        r.verify(seeker,BOX,seeker.extend(x),seeker.extend(y),
                                 lambda i,j,d:(i,j)in keys)
                    if n<=5:
                        arcs=Counter(v for z in links for v in z)
                        ids={u:i for i,u in enumerate(sorted({v for p in arcs for v in p}))}
                        costs={(ids[x],ids[y]):v for (x,y),v in arcs.items()}
                        actual=old.solve(len(ids),costs)[0] if costs else 0
                        self.assertLessEqual(out[-1],actual)

    def test_scale(self):
        edges=[(0,2),(1,3),(2,0),(3,1),(0,3),(1,2)]
        a,b=(0,1,2,3),(4,5,2,3)
        m=2**42
        for x,y in ((m,m),(1,m),(m,3*m)):
            w={a:x,b:y}
            hit=lambda i,j,d: edges[i][1]==2
            first=c.count(w,hit,edges)
            self.assertEqual(first,audit.repeated(w,hit,edges))
            nums,_=first
            self.assertEqual(nums,(x+y,0,2*(x+y),x+y,x*y,0,x*y,0,min(x,y),0,min(x,y),min(x,y)))
            self.assertEqual(c.count(w,lambda *z:True,edges)[0][:5],(x+y,x+y,0,0,0))
            self.assertEqual(c.count(w,lambda *z:False,edges)[0][:5],(x+y,0,0,0,0))

    def test_numerics(self):
        for n in range(65):
            for v in range(n*n//4+1):
                self.assertEqual(c.lower(n,v),next(j for j in range(n//2+1) if j*(n-j)>=v))

    def test_permissions(self):
        raw=[[23]*115**2 for _ in range(2)]
        intact=[[3]*115 for _ in range(2)]
        ok=r.checker(raw,intact,intact,(8,14),False)
        strict=r.checker(raw,intact,intact,(8,14),True)
        self.assertFalse(ok(1,2,True))
        raw[0][117],raw[1][117]=8,14
        self.assertTrue(ok(1,2,True) and strict(1,2,True))
        self.assertFalse(ok(2,1,True) or ok(1,2,False))
        intact[1][2]=14
        self.assertFalse(strict(1,2,True))
        self.assertTrue(ok(1,2,True))
        self.assertTrue(r.checker(raw,intact,intact,(8,14),False,True)(2,1,True))
        self.assertEqual([tm.flag(n,k,z) for n,k,z in
                         ((4,0,(1,1)),(4,0,(1,0)),(3,0,(1,1)),(4,1,(2,1)))],[1,0,0,0])

    def test_reject(self):
        ranks=r.Ranks(3,list(product(range(3),repeat=2)))
        for k in (0,7):
            with self.assertRaises(ValueError):
                ranks.unrank(k)
        with self.assertRaises(ValueError):
            ranks.extend((0,1))
        with self.assertRaises(ValueError):
            r.verify(ranks,BOX,1,1,lambda *args:True)


if __name__=="__main__":
    unittest.main()
