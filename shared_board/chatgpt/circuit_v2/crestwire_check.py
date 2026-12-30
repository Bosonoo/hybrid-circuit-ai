"""CRESTWIRE. Compare the scaled public reconstruction with full chronological records."""
import argparse
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from pathlib import Path
import sys
from time import monotonic

sys.path.insert(0,str(Path(__file__).resolve().parent))
import markwire_cases as cases
from pairwire import table
import crestwire as cw


def scenarios(k,m,mode):
    T=k+1
    if mode=="three":
        for actions in product(((0,1),(0,2),(1,2)),repeat=T):
            yield cases.build(3,0,actions)[0],0,1
        return
    samples=list(cases.paired(T))
    samples.append(cases.build(2,0,[(0,1)]*T)[0])
    for t in range(4):
        pairs=[(1+((j+t)%4),1+(j+1+t)%4)if j<t else (0,1)if j==t
               else (j%3,3+(j*j+3*t)%5) for j in range(T)]
        samples.append(cases.build(8,0,pairs)[0])
    # Repeated prefix sites, one long exposed cohort, a terminal contact
    # with an intact opening holder, and a late change of the opening state.
    for d in (m-1,m,T-1,T):
        patients=[(1,2+(i*7+3)%5)for i in range(T)]
        if d<T:patients[d]=(0,2)
        samples.append(cases.build(7,0,patients)[0])
    for q,pat in product(samples,range(-1,3)):
        yield q,(10**28+7 if pat>0 else 0),pat


def noise(pattern):
    if pattern==-1:return lambda e,h:-1
    if pattern==0:return lambda e,h:1
    if pattern==1:return lambda e,h:1 if (e+h)%2 else -1
    if pattern==2:return lambda e,h:F(((e*7+h*5+3)%23)-11,11)
    raise ValueError(pattern)


def check(k,m,mode,idle,regime,reverse):
    assert 3**m<=2**k<4**m
    deck=list(scenarios(k,m,mode))
    stamps=[]
    scored=ties=checks=pairs=found=0
    def monitor(P,sites,floor):
        nonlocal checks,pairs,found
        when=len(P.reports)
        if when<m:return
        # Reconstruct the retained marks using an independent site loop.
        C=[set()for _ in range(m)]
        for r,w in enumerate(sites):
            stays=bool(w&1)
            for i in range(m):
                if w&(2<<i):
                    if not stays:C[i].add(r)
                    stays=False
        if when==m:
            for i,a in enumerate(C):
                for h,b in enumerate(C):
                    assert P.dots[i][h]==len(a&b)
                    checks+=1
        else:
            i=when-m-1
            on=[w for w in sites if w&(2<<(when-1))]
            assert len(on)==2
            for h in range(i+1,m):
                expected=sum(1 for r in C[i]&C[h] if sites[r]&(2<<(when-1)))
                assert expected==P.tags[i][h]
                found+=len(C[i]&C[h])==1
                checks+=1
            for w,y in (on,on[::-1]):
                def private(a):
                    opening=a&1
                    z=(a%(1<<when))>>1
                    if not opening:return z
                    if not z:return 1<<(when-1)
                    return z-2**min(j for j in range(when-1)if a&(2<<j))
                mine=private(w)
                if mine<1<<(when-1):
                    P.low=P.x
                    assert P.lookup(P.reports[-1],i,mine)==private(y)
                    assert P.low>=floor
                    pairs+=1
    for w,extra,pat in (deck[::-1] if reverse else deck):
        truth=cases.forward(w,k+1)
        n=len(w)+extra
        K=17 if pat==1 else 1
        t=min(F(K,n),F(1,2))/4
        s=dict(clean=1,half=F(1,2),small=F(1,10**27),closed=0,beyond=-t/2)[regime]
        floor=(s+t)/(2*n)
        predictions=cw.simulate(w,k,m,idle,noise(pat),extra,K,regime,monitor)
        item=[str(w),str(pat),str(extra)]
        for y,goals in zip(predictions,truth[1:],strict=True):
            expected=goals+(0,)*bool(extra)
            for actual,bit in zip(y,expected,strict=True):
                assert actual*(2*bit-1)>=floor
                ties+=abs(actual)==floor
                scored+=1
            item.append(str(y))
        stamps.append(sha256("|".join(item).encode("ascii")).digest())
    return dict(k=k,m=m,mode=mode,idle=idle,regime=regime,
                histories=len(deck),entries=checks,singles=found,partners=pairs,
                scores=scored,equal=ties,digest=sha256(b"".join(sorted(stamps))).hexdigest())


def grade(reverse):
    jobs=[]
    for idle in range(2):
        jobs.append((5,3,"three",idle,"closed"))
        for k,m in ((5,3),(7,4),(8,5),(9,5),(11,6),(12,7),(13,8),(15,8),(17,9),(23,12)):
            for tag in ("clean","half","small","closed","beyond"):
                jobs.append((k,m,"examples",idle,tag))
    if reverse:jobs.reverse()
    ans=[check(*job,reverse)for job in jobs]
    return list(reversed(ans))if reverse else ans


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--reverse",action="store_true")
    args=parser.parse_args()
    assert not(args.write and args.reverse)
    t=monotonic()
    records=grade(args.reverse)
    table("crest_scores",records,args.write)
    print({k:sum(r[k]for r in records)for k in
           ("histories","entries","singles","partners","scores","equal")})
    print("Seconds",round(monotonic()-t,3))
