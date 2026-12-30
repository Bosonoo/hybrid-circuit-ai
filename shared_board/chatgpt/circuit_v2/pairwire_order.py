"""PAIRWIRE. Addressed protocols. Exact finite schedules and converse checks."""
from fractions import Fraction as Q
import argparse
import itertools as it
import math
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pairwire import table, closed

RATIOS=(Q(1),Q(3,2),Q(2),Q(4),Q(9))
SIZES=(*range(4,17),21,32,48,64)


def count(n):
    d=1
    while math.comb(d,d//2)<n:
        d+=1
    return d


def schedule(n):
    d=count(n)
    c=[sum(1<<t for t in index)
       for index in it.islice(it.combinations(range(d),d//2),n)]
    assert len(set(c))==n and all(a&~b for a,b in it.permutations(c,2))
    return d,c


def limit(n,r):
    # Separation, twice the critical disturbance.
    return 2*r/(2*r+n-2)


def bound(n,r):
    # One convenient cut at the midpoint of the allowed weight range.
    z=(r+1)/2
    return max((r+z)/(r+z+n-2),2*r/(2*r+n-3+z))


def direct(n,r,d,c):
    # Equivalent integer channels. Numerator and denominator in units
    # of 1/r.denominator. "positive" stores the number of active sites.
    threshold=limit(n,r)/2
    e=Q(999,1000)*threshold
    a,b=r.numerator,r.denominator
    clean=[Q(i*a,i*a+(n-i)*b) for i in range(4)]
    accept=[v-e>threshold for v in clean]
    reject=[v+e<threshold for v in clean]
    trials=0
    checked=0
    margin=None
    for p,q in it.combinations(range(n),2):
        for holder in range(n):
            # Only a marked empty site and an unmarked holder can send one.
            tracks=[c[k] for k in (p,q) if k!=holder]
            if holder not in (p,q):
                tracks.append((1<<d)-1)
            nums=[sum((m>>j)&1 for m in tracks) for j in range(d)]
            score=[]
            for x in (p,q):
                if x==holder:
                    continue
                use=[nums[j] for j in range(d) if not (c[x]>>j)&1]
                high=max(use)
                if holder in (p,q):
                    # Every admissible error gives a received value below
                    # threshold on every column in the selected subset.
                    assert high==0 and all(reject[k] for k in use)
                    score.append(x)
                else:
                    assert high==2 and any(accept[k] for k in use)
                m=abs(clean[high]-threshold)
                margin=m if margin is None else min(m,margin)
                checked+=len(use)
            if holder not in (p,q):
                score.append(holder)
            assert score==[p+q-holder if holder in (p,q) else holder]
            trials+=1
    assert trials==n*math.comb(n,2) and margin==threshold
    return trials,checked


def compare(n,r):
    _,u,v,w=closed(n,r)
    h=bound(n,r)
    g=limit(n,r)
    # (u - 2 sqrt(v)) / w <= h. This is an upper bound on the anonymous
    # gap even for rational r. No floating-point root or floor.
    if u>w*h:
        assert (u-w*h)**2<=4*v
    if r>1:
        assert h<g
    else:
        assert h==g
    return h,g


def small(n,r,d,c):
    # Independently construct full outgoing messages, given only local data,
    # and cross distances between the two local decision classes at every receiver.
    t=limit(n,r)
    x=bound(n,r)
    heavy=(r+1)/2
    if n>10:
        return 0,0
    targets={i:[[],[]] for i in range(n)}
    for p,q in it.combinations(range(n),2):
        for h in range(n):
            events={h}
            masks={p,q}
            word=[]
            for j in range(d):
                num=den=0
                for i in range(n):
                    bit=int(i in events)
                    marked=int(i in masks)
                    select=(c[i]>>j)&1
                    value=(marked and not bit and select) or (not marked and bit)
                    weight=r if value else Q(1)
                    num+=weight*value
                    den+=weight
                word.append(num/den)
            for i in (p,q):
                if i!=h:
                    targets[i][int(h in masks)].append(word)
    comparisons=0
    endpoints=0
    for a,b in targets.values():
        least=1
        for v,w in it.product(a,b):
            dif=max(abs(s-u) for s,u in zip(v,w))
            least=min(least,dif)
            comparisons+=1
            endpoints+=int(dif==t)
        assert least==t
    # Check the separation dichotomy with a three-weight grid at both
    # positions and a third at a shared site. Remaining sites have weight 1.
    weights=(Q(1),heavy,r)
    for u,v,s in it.product(weights,repeat=3):
        gap=(u+v)/(n-3+s+u+v)
        assert gap<=t
        if gap>x:
            assert min(u,v)>heavy and s<=heavy
    return comparisons,endpoints


def needed(n):
    # Each coordinate is specified by just two bit masks. A identifies
    # heavy marked empty senders, B heavy unmarked empty senders.
    routes=list(it.permutations(range(n),3))
    full=(1<<(2*len(routes)))-1
    signatures=set()
    for a,b in it.product(range(1<<n),repeat=2):
        covers=0
        for j,(i,p,z) in enumerate(routes):
            others=((1<<n)-1)^(1<<i)^(1<<p)^(1<<z)
            common=(a>>i)&1 or b&others
            if common:
                continue
            # Receiver i with partner p and external alternative z.
            if (a>>p)&1 or (b>>z)&1:
                covers|=1<<(2*j)
            # Holder z fixed. Change its mark and the partner's mark.
            if (a>>p)&1 or (b>>p)&1:
                covers|=1<<(2*j+1)
        if covers:
            signatures.add(covers)
    return signatures,full


def minimal(n):
    """Prune only pointwise contained coverage. Exact on the two
    necessary conditions for n=4,5. The two heavy-site requirements
    are applied separately, so even this search relaxes the channel."""
    masks,goal=needed(n)
    undominated=sorted(w for w in masks if not any((w|q)==q and q!=w for q in masks))
    d=count(n)
    for size in range(1,d):
        for choice in it.combinations(undominated,size):
            cover=0
            for a in choice:
                cover|=a
            assert cover!=goal
    # Witness using the same active sets as the constructive part.
    k,code=schedule(n)
    assert k==d
    covered=0
    for j in range(d):
        a=sum(int(s>>j&1)<<i for i,s in enumerate(code))
        trial=0
        for t,(i,p,z) in enumerate(it.permutations(range(n),3)):
            if (a>>p&1) and not (a>>i&1):
                trial|=3<<(2*t)
        assert trial in masks
        covered|=trial
    assert covered==goal
    return dict(n=n,criteria=goal.bit_count(),assignments=4**n,distinct=len(masks),
                remain=len(undominated),shorter=sum(math.comb(len(undominated),m)
                    for m in range(1,d)),minimum=d)


def grade(reverse,write):
    rows=[]
    order=list(it.product(SIZES,RATIOS))
    for n,r in (order[::-1] if reverse else order):
        d,c=schedule(n)
        h,g=compare(n,r)
        histories,tests=direct(n,r,d,c)
        checks,tight=small(n,r,d,c)
        rows.append(dict(n=n,R=str(r),columns=d,threshold=str(h),separation=str(g),
                         assignments=histories,active=tests,comparisons=checks,tight=tight))
    if reverse:
        rows.reverse()
    cases=[minimal(n) for n in ((5,4) if reverse else (4,5))]
    table("address",rows,write)
    table("address_cover",sorted(cases,key=lambda r:r["n"]),write)
    print(cases)
    print({k:sum(r[k] for r in rows) for k in ("assignments","active","comparisons","tight")})


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--reverse",action="store_true")
    arg.add_argument("--write",action="store_true")
    opt=arg.parse_args()
    started=time.monotonic()
    grade(opt.reverse,opt.write)
    print(round(time.monotonic()-started,4))
