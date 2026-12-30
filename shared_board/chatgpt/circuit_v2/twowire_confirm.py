"""TWOWIRE. Stand-alone integer proof checker. No imports from the search."""
from collections import deque
import csv
from itertools import combinations
from pathlib import Path


def valid(rows,reversed_order=False):
    required=set()
    for q in range(5,14):
        for a,b in combinations(range(q),2):
            if a+b>q-1:continue
            required.add((q,7 if q==5 else 2*q-2,"ordinary",a,b))
            if q==5:required.add((q,8,"square",a,b))
    nodes=leaves=0
    for r in rows:
        q,limit,a,b=[int(r[name])for name in ("q","bound","left","right")]
        special=r["kind"]=="square"
        key=(q,limit,r["kind"],a,b)
        assert key in required,key
        required.remove(key)
        result=check(q,limit,{a,b},special,bytes.fromhex(r["tree"]),reversed_order)
        assert result==tuple(int(r[name])for name in ("nodes","leaves","depth"))
        nodes+=result[0]
        leaves+=result[1]
    assert not required
    return nodes,leaves


def check(q,limit,pair,square,tree,reversed_order):
    # Store integer intervals for both signs of each distance separately.
    # lb[d] and lb[-d] give the lower bound and minus the upper bound.
    n=q*q
    def diff(i,j):
        assert i!=j
        return (i*q+j) if i<j else -(j*q+i)
    base=[-limit+1]*(2*n)
    initial=[False]*(2*n)
    for i,j in combinations(range(q),2):
        base[diff(i,j)]=1
        initial[diff(i,j)]=True
    # A clause is an alternative between two bundles of inequalities.
    # A bundle is a conjunction. Each row requires sum of terms >= rhs.
    clauses=[]
    for i,j,k in combinations(range(q),3):
        z=(diff(i,k),diff(j,i),diff(k,j))
        clauses.append((((0,z),(-1,tuple(-u for u in z))),))
    # Generate comparisons from feasible pairs of edges. Shared endpoints
    # are settled by the one-unit spacing of the ordered labels.
    edges=list(combinations(range(q),2))
    if square:edges.extend((i,i)for i in range(q)if i not in pair)
    for e,g in combinations(edges,2):
        if set(e)&set(g) or not pair.intersection(e+g):continue
        if max(e)<max(g) and min(e)<min(g) or min(g)<min(e) and max(g)<max(e):continue
        z=((diff(e[0],g[0]),diff(e[1],g[1])),
           (diff(e[0],g[1]),diff(e[1],g[0])))
        # If a real difference d is one larger than e, then floor(d)
        # is larger than floor(e). Orient the labels before taking floors.
        assert all(x*y<0 for x,y in z)
        clauses.append((tuple((1,t)for t in z),tuple((1,tuple(-u for u in t))for t in z)))
    if reversed_order:clauses.reverse()
    affected=[[]for _ in base]
    for index,cl in enumerate(clauses):
        for v in {*(-t for bundle in cl for _,terms in bundle for t in terms)}:
            affected[v].append(index)

    def close(bounds,changed=None):
        pending=deque(range(len(clauses))if changed is None else
                      affected[changed]+affected[-changed])
        scheduled=set(pending)
        while pending:
            ind=pending.popleft()
            scheduled.discard(ind)
            both=clauses[ind]
            if len(both)==2:
                def possible(bundle):
                    return all(-bounds[-terms[0]]-bounds[-terms[1]]>=goal for goal,terms in bundle)
                if possible(both[0]) and possible(both[1]):continue
                forced=both[1] if not possible(both[0]) else both[0]
            else:forced=both[0]
            for goal,terms in forced:
                minimum=goal+sum(bounds[-z]for z in terms)
                if minimum>0:return False
                for z in terms:
                    needed=minimum-bounds[-z]
                    if needed<=bounds[z]:continue
                    bounds[z]=needed
                    for item in affected[z]:
                        if item not in scheduled:
                            scheduled.add(item)
                            pending.append(item)
        return True
    it=iter(tree)
    stats=[0,0,0]
    def examine(bounds,which,level):
        stats[0]+=1
        stats[2]=max(stats[2],level)
        ok=close(bounds,which)
        idx=next(it)
        if idx==0:
            stats[1]+=1
            assert not ok,("unjustified leaf",q,limit,pair)
            return
        low,high=next(it),next(it)
        assert initial[idx] and 1<=low<=high<limit
        # Every still possible integer must appear in this branch.
        if ok:assert low<=bounds[idx] and high>=-bounds[-idx]
        for d in range(low,high+1):
            child=bounds.copy()
            child[idx]=max(bounds[idx],d)
            child[-idx]=max(bounds[-idx],-d)
            examine(child,idx,level+1)
    examine(base,None,0)
    assert next(it,None)is None
    return tuple(stats)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions")
    path=Path(__file__).resolve().parent/"metrics"/"pairwire_two_proofs_001.csv"
    with path.open("r",encoding="ascii")as f:
        rows=list(csv.DictReader(f))
    print(len(rows),"roots",valid(rows),"nodes and contradictions")
    print(len(rows),"roots",valid(rows[::-1],True),"reverse")
