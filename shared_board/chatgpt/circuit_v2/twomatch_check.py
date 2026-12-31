"""A second computation by fixed-edge minors and grouped path comparisons."""
from collections import Counter,defaultdict
from functools import cache
from itertools import product


def minors(n,edges,block,tick):
    # The fixed roles are two rows and two columns. Process the transpose.
    # For each distinct pair of row choices delete their columns and the
    # two target columns. Then a shared residual DP gives the counts for
    # every pair of column suppliers. No complete matching is enumerated.
    r,s,c,d=block[:4]
    ids={edge:i for i,edge in enumerate(edges)}
    assert len(ids)==len(edges) and not any(p in ids for p in product((r,s),(c,d)))
    rows=[sum(1<<x for x,y in edges if y==j) for j in range(n)]
    rev=[sorted((i for i,p in enumerate(edges) if p[1]==v),reverse=True)
         for v in (c,d)]
    out={}
    for k,l in product(range(n-1,-1,-1),repeat=2):
        if k==l or (r,k) not in ids or (s,l) not in ids:
            continue
        i,j=ids[r,k],ids[s,l]
        mask=(1<<n)-1-(1<<r)-(1<<s)
        todo=sorted(set(range(n))-{c,d,k,l},
                    key=lambda v:((rows[v]&mask).bit_count(),-v))
        @cache
        def ways(available):
            if not available:
                return 1
            remaining=rows[todo[len(todo)-available.bit_count()]]&available
            val=0
            while remaining:
                bit=1<<(remaining.bit_length()-1)
                remaining^=bit
                val+=ways(available^bit)
            return val
        for u,v in product(*rev):
            x,y=edges[u][0],edges[v][0]
            if x!=y:
                m=ways(mask-(1<<x)-(1<<y))
                if m:
                    out[i,j,u,v]=m
        ways.cache_clear()
        tick()
    return out


def repeated(weights,test,edges):
    good=defaultdict(list)
    n=full=kept=active=0
    for q,w in reversed(sorted(weights.items())):
        n+=w
        choices={(i,j) for i in (0,1) for j in (0,1)
                 if test(q[i],q[2+j],i==j)}
        if len(choices)==4:
            full+=w
            continue
        kept+=w*len(choices)
        useful=False
        for side in (1,0):
            # Complete path in the chosen orientation iff two corners
            # share the indicated donor. Count both endpoints directly.
            for k in (1,0):
                if sum(1 for label in choices if label[side]==k)==2:
                    ends=q[:2] if side else q[2:]
                    good[side,ends].append((k,q,w))
                    useful=True
        active+=int(useful)*w
    first=None
    pairs=Counter()
    blocked=Counter()
    cover=Counter()
    deg=Counter()
    for key in sorted(good):
        side,ends=key
        both=[[item for k,*item in good[key]if k==j]for j in range(2)]
        if not all(both):
            continue
        cover[side]+=min(sum(w for q,w in part)for part in both)
        if first is None:
            first=side,min(both[0])[0],min(both[1])[0]
        for (a,m),(b,r) in product(*both):
            assert a!=b and sum(i==j for i,j in zip(a,b))==2
            x=edges[a[2*side]][1-side]
            y=edges[b[2*side+1]][1-side]
            pairs[side]+=m*r
            blocked[side]+=int(x==y)*m*r
            deg[a]+=r
            deg[b]+=m
    p=pairs[0]+pairs[1]
    assert sum(w*deg[q]for q,w in weights.items())==2*p
    lo,hi=0,active//2
    while lo<hi:
        mid=(lo+hi)//2
        if mid*(active-mid)<p:
            lo=mid+1
        else:
            hi=mid
    assert lo*(active-lo)>=p
    return (n,full,kept,active,pairs[0],pairs[1],blocked[0],blocked[1],
            cover[0],cover[1],lo,max(lo,cover[0],cover[1])),first
