"""Count two-assignment obstructions on incomplete rectangles."""
from collections import Counter, defaultdict
from itertools import product
from math import isqrt
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from twomatch_rank import signature


def classes(edges,block):
    groups=tuple(tuple(k for k,p in enumerate(edges) if p[idx//2]==v)
                 for idx,v in enumerate(block[:4]))
    assert len(set(sum(groups,())))==sum(len(x)for x in groups)
    return groups


def project(n,edges,blocks,tick):
    """Count projected perfect matchings via bit intersections."""
    import transversal_cover as cv
    totals=[Counter()for _ in blocks]
    groups=[classes(edges,b) for b in blocks]
    total=0
    for size,bits in cv.blocks(n,edges,False,cap=2**17):
        total+=size
        for counts,(a,b,c,d) in zip(totals,groups,strict=True):
            first={(i,j):bits[i]&bits[j] for i,j in product(a,b)}
            last={(i,j):bits[i]&bits[j] for i,j in product(c,d)}
            for p,x in first.items():
                if x:
                    for q,y in last.items():
                        if y and (k:=(x&y).bit_count()):
                            counts[p+q]+=k
            assert sum(counts.values())==total
            tick()
    return totals


def lower(n,p):
    """Smallest k in [0,floor(n/2)] with k(n-k) >= p."""
    assert 0<=4*p<=n*n
    j=(n-isqrt(n*n-4*p)+1)//2
    assert 0<=2*j<=n and j*(n-j)>=p
    assert j==0 or (j-1)*(n-j+1)<p
    return j


def count(weights,hit,edges):
    # Keep two keyed collections of paths. On an incomplete pattern
    # there is at most one full row and at most one full column.
    bags=defaultdict(lambda:[Counter(),Counter()])
    example={}
    complete=success=active=0
    n=sum(weights.values())
    for q,h in weights.items():
        a,b,d,e=signature(q,hit)
        if a and b and d and e:
            complete+=h
            continue
        success+=h*(a+b+d+e)
        if a*b or d*e or a*d or b*e:
            active+=h
        for flag,side,role in ((a*b,0,0),(d*e,0,1),(a*d,1,0),(b*e,1,1)):
            if not flag:
                continue
            # side 0 means rows provide opposite two-edge paths, so the
            # two column donors must agree. Collision needs the same
            # source column on the two row paths (and conversely).
            pair=q[2:] if not side else q[:2]
            mid=edges[q[side*2+role]][1-side]
            bags[side,pair][role][mid]+=h
            k=side,pair,role
            if k not in example or q<example[k]:
                example[k]=q
    total=[0,0]
    forced=[0,0]
    bound=[0,0]
    show=None
    for (side,pair),(a,b) in sorted(bags.items()):
        x,y=sum(a.values()),sum(b.values())
        total[side]+=x*y
        forced[side]+=sum(v*b[i] for i,v in a.items())
        bound[side]+=min(x,y)
        if x*y and show is None:
            show=(side,example[side,pair,0],example[side,pair,1])
    p=sum(total)
    k=lower(active,p)
    return (n,complete,success,active,*total,*forced,*bound,k,max(k,*bound)),show


def scalar(t,s,d,reverse_mask,split,models,monitor,block,strict):
    a,b=block[-2:]
    data=[]
    for model in ("left","right"):
        job=t,s,model if d else model+"0"
        data.append((models[*job,split],monitor[job]))
    def hit(x,y,diag):
        labels=(a,b) if diag else (b,a)
        ix=115*y+x if reverse_mask else 115*x+y
        return all(raw[ix]==z and (not strict or (m[x]!=z and m[y]!=z))
                   for (raw,m),z in zip(data,labels,strict=True))
    return hit
