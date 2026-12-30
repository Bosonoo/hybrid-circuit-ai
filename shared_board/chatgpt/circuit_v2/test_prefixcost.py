"""Exact small instances for the two PREFIXCOST programs."""
import itertools
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prefixcost_price as money
import prefixcost_proof as proof
import prefixcost_study as study
import prefixcost_support as graph
import freedonor_core as opt


def sample(n, rng, upto=3):
    m = [(i,i) for i in range(n)]
    for i,j in itertools.product(range(n),repeat=2):
        if i==j or rng.random()<0.35:
            continue
        a,b = zip(*m)
        if a.count(i)<upto and b.count(j)<upto:
            m.append((i,j))
    rng.shuffle(m)
    rows = [[k for k,e in enumerate(m) if e[0]==i] for i in range(n)]
    cols = [[k for k,e in enumerate(m) if e[1]==j] for j in range(n)]
    A = rng.integers(0,2,size=(len(m),len(m)),dtype=np.int32)
    for s,(i,_) in enumerate(m):
        for t,(_,j) in enumerate(m):
            if (i,j) in m:
                A[s,t]=0
    D = money.edges_charged([j for i,j in m])
    return m,rows,cols,A,D


def brute(X,Y,A):
    for x in itertools.product(*X):
        for y in itertools.product(*Y):
            q=sum(int(A[u,v]) for u in x for v in y)
            yield len(set(x+y))-len(x),q,x,y


def pairs(n, m):
    result=set()
    for p in itertools.permutations(range(n)):
        got=[i for i,(u,v) in enumerate(m) if p[u]==v]
        if len(got)==n:
            result.update(itertools.product(got,repeat=2))
    return result


class Checks(unittest.TestCase):
    def test_graphs(self):
        # Every 3 by 3 graph, including the empty graph.
        e = list(itertools.product(range(3),repeat=2))
        for mask in range(512):
            m = [v for j,v in enumerate(e) if (mask>>j)&1]
            ans=pairs(3,m)
            self.assertEqual(ans,graph.support(3,m))
            graph.audit(3,m,ans)
            self.assertEqual(ans,proof.load_graph(3,m))

    def test_cost(self):
        rng=np.random.default_rng(6198)
        for n in (2,3,4):
            for _ in range(5):
                m,X,Y,A,D=sample(n,rng)
                for q,k,x,y in brute(X,Y,A):
                    self.assertEqual(q,proof.matrix_sum(x,y,D))
                    self.assertEqual(q,opt.value(D,x,y))
                    self.assertEqual(q,opt.value(D.T,y,x))

    def test_finish(self):
        rng=np.random.default_rng(2853)
        for n in (2,3,4):
            for _ in range(4):
                m,X,Y,A,D=sample(n,rng)
                atlas=list(brute(X,Y,A))
                right=opt.groups([np.array(d) for d in Y])
                for k in {q[1] for q in atlas}:
                    best=min(z[:2]for z in atlas if z[1]<=k)
                    # Tied sizes need not have identical taught counts.
                    found=money.compact(A,X,right,k,7)
                    self.assertEqual(found[0],best[0])
                    self.assertEqual(opt.value(A,found[2],found[3]),found[1])
                    self.assertLessEqual(found[1],k)
                    for x in itertools.product(*X):
                        got=money.finish(A,list(x),right,k)
                        keep=[z[:2] for z in atlas if z[1]<=k and z[2]==x]
                        self.assertEqual(None if got is None else got[:2],min(keep,default=None))

    def test_support_optima(self):
        rng=np.random.default_rng(8154)
        for n in (3,4):
            for _ in range(8):
                m,X,Y,A,D=sample(n,rng)
                sg,ex,meta=graph.filters(n,m,True)
                for ban in (set(),ex):
                    options=[q for _,q,x,y in brute(X,Y,A) if set(x+y)<=sg
                             and not set(itertools.product(x,y))&ban]
                    val,l,r=study.exact(A,X,Y,sg,ban)
                    self.assertEqual(val,min(options))
                    B=A.tolist()
                    for a,b in ban:
                        B[a][b]=301
                    U,V=[[[v for v in g if v in sg] for g in side] for side in (X,Y)]
                    self.assertTrue(proof.check_count(B,U,V,val))
                    self.assertFalse(proof.check_count(B,U,V,val+1))

    def test_conditional(self):
        rng=np.random.default_rng(4553)
        for _ in range(12):
            m,X,Y,A,D=sample(4,rng)
            atlas=list(brute(X,Y,A))
            r,s=map(int,rng.integers(1,9,size=2))
            target=min(v[1] for v in atlas)+1
            row,col=[[np.array(e) for e in g] for g in (X,Y)]
            _,est,_,_=money.estimate(A,D,row,col,target,[(r,s)],16)
            check=proof.check_terms(A.tolist(),D.tolist(),X,Y,(r,s),10000,18)
            for d,q,x,y in atlas:
                for i,t in enumerate(x+y):
                    a=(X+Y)[i].index(t)
                    self.assertLessEqual(check[i][a],r*q+s*d)
                    if q<=target:
                        self.assertLessEqual(est[i][a],d)

    def test_budget(self):
        rng=np.random.default_rng(5719)
        for n in (2,3,4):
            for _ in range(8):
                m,X,Y,A,D=sample(n,rng)
                atlas=list(brute(X,Y,A))
                cap=min(z[1] for z in atlas)+int(rng.integers(0,2))
                ready=[z for z in atlas if z[1]<=cap]
                d,q,x,y=max(ready)
                exact=min(ready)[0]
                low,best,_,_=money.search(A,X,Y,cap,(x,y))
                self.assertEqual((low,best[0]),(exact,exact))
                for allowance in (exact-1,exact):
                    if allowance<0:
                        continue
                    ok=proof.refute(A.tolist(),D.tolist(),X,Y,cap,allowance,(2,1),lambda:None)
                    self.assertEqual(ok[0],allowance<exact)

    def test_local_vs_common(self):
        # One source per diagonal and successor edge of a cycle.
        m=[(i,i)for i in range(4)]+[(i,(i+1)%4)for i in range(4)]
        ok=graph.support(4,m)
        self.assertEqual(len(ok),32)
        self.assertIn((0,2),ok)
        self.assertIn((4,5),ok)
        self.assertNotIn((0,5),ok)


if __name__=="__main__":
    unittest.main()
