"""SMOOTHWIRE. Exploratory integer separations before the general proof.

The experiment never uses failed iterations as an infeasibility certificate.
The alternating-input lower bound is independent of the search.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from smoothwire import roster, holder, table

def worlds(k):
    """bit 0 = starting holder. bit j>=1 marks participation in swap j."""
    q={((1,),1)}
    for j in range(1,k+1):
        v=set()
        for word,h in q:
            n=len(word)
            p=word+(0,0)
            for a in range(n+1):
                for b in range(a+1,n+2):
                    if a<n and b==n+1: continue
                    t=list(p)
                    at=t.index(h)
                    goal=b if a==at else a if b==at else at
                    t[a]+=1<<j
                    t[b]+=1<<j
                    ans=t[goal]
                    assert t.count(ans)==1
                    v.add((tuple(sorted(w for w in t if w)),ans))
        q=v
    return sorted(q)

def wordspec(word,d):
    # member z=[count of word w]. multivariate binomial basis.
    c=Counter(word)
    raw=sorted(c)
    powers={():1}
    for w in raw:
        p={}
        for m,f in powers.items():
            for j in range(1,min(c[w],d-len(m))+1):
                key=m+(w,)*j
                p[key]=f*math.comb(c[w],j)
        powers.update(p)
    return powers

def pairs(k):
    return [(w,g,b) for w,g in worlds(k) for b in sorted(set(w)-{g})]

def matrix(k,d):
    rows=[]
    lut={}
    universe=pairs(k)
    for w,g,b in universe:
        p=wordspec(w,d)
        row={}
        for v,u in [(g,1),(b,-1)]:
            for m,f in p.items():
                key=(v,m)
                row[lut.setdefault(key,len(lut))]=f*u
        rows.append(row)
    return universe,lut,rows


def attempt(k,d,limit=80):
    # Active words only. An extra inactive site can be given a constant
    # score one below the smallest winner score on this finite input set.
    listed=roster(k)
    assert [(w,w[holder(w,k)])for w in listed]==worlds(k)
    cases,cols,rows=matrix(k,d)
    weights=[0]*len(cols)
    updates=0
    checks=0
    for epoch in range(1,limit+1):
        bad=0
        for row in rows:
            checks+=1
            if sum(weights[j]*b for j,b in row.items())<=0:
                for j,b in row.items():
                    weights[j]+=b
                bad+=1
        updates+=bad
        if not bad:
            break
    gaps=[]
    hist=None
    best=0
    for (w,g,b),row in zip(cases,rows,strict=True):
        if w!=hist:
            hist=w
            expansion=wordspec(w,d)
            def evaluate(v):
                return sum(weights[cols[v,m]]*count for m,count in expansion.items())
            scores={v:evaluate(v) for v in set(w)}
            best=min(best,scores[g])
        gap=scores[g]-scores[b]
        assert gap==sum(weights[j]*m for j,m in row.items())
        gaps.append(gap)
    assert (min(gaps)>0)==(bad==0)
    digest=hashlib.sha256(json.dumps(sorted((v,m,weights[i]) for (v,m),i in cols.items()
                                           if weights[i])).encode("ascii")).hexdigest()
    return dict(t=k,d=d,worlds=len(listed),rows=len(rows),columns=len(cols),
                nonzero=sum(w!=0 for w in weights),peak=max(map(abs,weights)),background=best-1,
                epochs=epoch,updates=updates,checks=checks,errors=sum(g<=0 for g in gaps),
                least=min(gaps),certificate=int(min(gaps)>0),system=digest)


def run(reverse,write):
    tests=((1,0),(2,0),(2,1),(3,1),(3,2),(4,1),(4,2),(5,2))
    # Reverse jobs only. The perceptron itself is order dependent.
    rows=[]
    for k,d in (tests[::-1] if reverse else tests):
        rec=attempt(k,d)
        assert rec["certificate"]==int(d>=k//2)
        rows.append(rec)
        print(k,d,rec["epochs"],rec["updates"],rec["errors"],rec["least"],flush=True)
    table("smooth_search",sorted(rows,key=lambda r:(r['t'],r['d'])),write)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write",action="store_true")
    p.add_argument("--reverse",action="store_true")
    a=p.parse_args()
    run(a.reverse,a.write)
