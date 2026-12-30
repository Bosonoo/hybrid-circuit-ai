"""WAKEWIRE. Local obstructions, checked by projecting to three active dates.

Masks 1,2,4 are successive date marks. The optional pair of singletons
of mask 8 stands for the highest extra isolated date. The first priority
is the largest of the three singletons, subject to beating that pair.
Any other exterior singleton is below both copies of the extra record.
"""
from collections import Counter
from itertools import permutations,combinations
from pathlib import Path
import argparse
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pairwire import table

A=(1,2,4)
AB=tuple(combinations(A,2))


def exchange(cols):
    assert all(sum(bool(x&date) for x in cols)==2 for date in A)
    home=list(range(len(cols)))
    for date in A+(8,):
        mates=[i for i,x in enumerate(cols) if x&date]
        if mates:
            u,v=mates
            home[u],home[v]=home[v],home[u]
    return tuple(home.index(i) for i in range(len(cols)))


def candidates(ranks,case,prefix=()):
    """Maximal possible set of displaced wins after omitting the opening site."""
    cols,out=case
    score=[ranks[i]for i in cols]
    best=[]
    for origin,target in enumerate(out):
        if origin==target:continue
        if prefix and cols[origin]in prefix:continue
        if all(score[x]<score[target] for x in range(len(cols)) if x not in (origin,target)):
            best.append(cols[origin])
    assert len(best)<=2
    return tuple(best)


def projections(extra):
    def pair(a):
        x=tuple(sorted(a+((8,8) if extra else ())))
        return x,exchange(x)
    overlap={}
    double={}
    chain={}
    for i,j in AB:
        u=7-i-j
        overlap[i,j]=pair((i|j,i,j,u,u))
        double[i,j]=pair((i|j,i|j,u,u))
    for s in A:
        i,j=[t for t in A if t!=s]
        chain[s]=pair((i|s,j|s,i,j))
    return overlap,double,chain,pair((*A,7))


def record(order,extra,devices):
    overlap,double,path,hub=devices
    rank={x:i for i,x in enumerate(order)}
    singles=sorted(A+((8,) if extra else ()),key=rank.get,reverse=True)
    s,b=singles[:2]
    if s==8:return None
    # Necessary to avoid an earlier loss of order 1/n^2.
    trial={key:candidates(rank,o) for key,o in overlap.items()}
    if min(map(len,trial.values()))<2:return None
    high=[]
    low=[]
    first=[]
    for i,j in AB:
        v=i|j
        assert len(candidates(rank,double[i,j]))<=2
        if s not in (i,j):
            assert rank[v]<rank[s]
            continue
        if s==j:
            assert rank[s]>rank[v]>max(rank[t] for t in singles if t!=s)
            assert set(trial[i,j])=={i,s}
            first.append(i)
        elif rank[v]>rank[s]:
            assert set(trial[i,j])=={v,j}
            high.append(j)
        else:
            assert b==j and rank[v]<rank[j]
            assert set(trial[i,j])=={v,s}
            low.append(j)
        if s==j or j in high:
            assert not candidates(rank,double[i,j])
    assert len(low)<=1
    # Below, each charge uses either one shape or an incompatible
    # requirement on the opening score in a distinct repeated edge.
    if len(first)==2 or len(high)==2:
        assert len(candidates(rank,path[s]))<=1
    if s==2:
        if low:
            assert len(candidates(rank,path[s]))<=1
        elif b!=4:
            assert len(candidates(rank,hub))<=1
        else:
            # A full pair of wins needs the {1,4} opener below singleton 2.
            # In a repeat of 1,4 both returns instead require that opener above 2.
            at=candidates(rank,path[1])
            if len(at)==2:
                assert 5 in at
                cols,perm=path[1]
                assert cols[perm[cols.index(5)]]==s
                assert s in double[1,4][0]
    if s==1:
        # On the path centered at date 3 the site marked just on date 2
        # cannot have succeeded at date 2, since dates 1 and 2 were disjoint.
        if 4 in high:
            assert len(candidates(rank,path[4],(2,)))<=1
        if 2 in low and extra and rank[4]<rank[8]:
            assert len(candidates(rank,path[2]))<=1
    return (int(extra),s,b,sum(high),sum(low),sum(first))


def certify(reverse=False):
    result=Counter()
    total=0
    for extra in ((1,0)if reverse else (0,1)):
        p=projections(extra)
        for order in permutations(sorted(range(1,8+extra),reverse=reverse)):
            total+=1
            group=record(order,extra,p)
            if group:result[group]+=1
    assert total==45360 and set(group[1] for group in result)==set(A)
    return [dict(outer=d,first=s,second=b,high=h,low=l,prior=a,n=c)
            for (d,s,b,h,l,a),c in sorted(result.items())]


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Keep assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--reverse",action="store_true")
    p=parser.parse_args()
    start=time.monotonic()
    v=certify(p.reverse)
    table("wake_orders",v,p.write)
    print(len(v),"groups",sum(x["n"] for x in v),"of 45360 records",
          round(time.monotonic()-start,3))
