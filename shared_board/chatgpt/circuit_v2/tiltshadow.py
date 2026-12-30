"""Check TILTSHADOW in fresh CPython, no dependencies beyond the standard library."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product
from math import comb, prod
from pathlib import Path
import argparse
import csv
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from tiltcut import graph, interval, ppm, UNIT
from tiltcut_check import report


def bound(k,D):
    if D==0:
        return F(1)
    if k==1 or D==1:
        return F(D+1)
    return D*F(k,k-1)**(k-1)


def fields():
    return {"tree":(6,graph()),"slice":(5,tuple(combinations(range(5),2))),
            "trits":(6,tuple(product(range(3),range(3,6)))),
            "bits":(8,tuple(product(*(range(2*i,2*i+2) for i in range(4)))))}


def degree(base):
    b=list(map(frozenset,base))
    return max(sum(len(x-y)==1 for y in b) for x in b)


def shadow(tag,weighted,rev):
    fields_n,base=fields()[tag]
    k=len(base[0])
    wt=(2,7,1,3,2,5,11,13)[:fields_n] if weighted else (1,)*fields_n
    measure=[prod(wt[i] for i in t) for t in base]
    lower=Counter()
    by_base=[]
    for b,w in zip(base,measure):
        subsets=tuple(combinations(b,k-1))
        by_base.append(subsets)
        for t in subsets:
            lower[t]+=w
    Z=sum(measure)
    assert sum(lower.values())==k*Z
    n=len(base)
    equality=checked=0
    for mask in (range(2**n-1,0,-1) if rev else range(1,2**n)):
        indices=[i for i in range(n) if mask>>i&1]
        u=sum(measure[i] for i in indices)
        sites={x for i in indices for x in by_base[i]}
        v=sum(lower[x] for x in sites)
        # (v/(kZ))^k >= (u/Z)^(k-1)
        a,b=v**k,u**(k-1)*k**k*Z
        assert a>=b, (tag,weighted,mask)
        equality+=int(a==b)
        checked+=1
    assert checked==2**n-1
    return dict(family=tag,weighted=weighted,rank=k,vertices=n,D=degree(base),
                families=checked,equalities=equality)


def old(rev):
    tree=degree(fields()["tree"][1])
    src=HERE/"metrics"/"tiltcut_weights_001.csv"
    from hashlib import sha256
    raw=src.read_bytes()
    assert sha256(raw).hexdigest()=="a05f4a1e6871a4b0b4f5f22bcdbdfa5faa870ce92964d641d0e8914240f62240"
    data=list(csv.DictReader(raw.decode("ascii").splitlines()))
    assert len(data)==36
    out=[]
    for r in (data[::-1] if rev else data):
        d,k,x=int(r["d"]),int(r["k"]),r["family"]
        D=tree if x=="tree" else int(r["degree_bound"])
        rank=d if x=="cube" else min(k,d-k)
        c=bound(rank,D)
        top=F(int(r["max_hi_ppm"]),UNIT)
        assert top<=c, (r,c)
        out.append(dict(family=x,d=d,k=k,rank=rank,D=D,
                        factor_num=c.numerator,factor_den=c.denominator,
                        upper_ppm=r["max_hi_ppm"],meets=int(top==c),
                        exact=int(top==F(int(r["max_lo_ppm"]),UNIT))))
    return out


def unique(k,m):
    """Convolve score polynomials, then certify the minimizing argument."""
    assert k>=2 and m>=2
    co=[1]
    for _ in range(k):
        co=[(m-1)*a+b for a,b in zip(co+[0],[0]+co)]
    assert co==[comb(k,j)*(m-1)**(k-j) for j in range(k+1)]
    if k<=8 and m==2:
        direct=Counter(sum(bits) for bits in product((0,1),repeat=k))
        assert all(direct[i]==a for i,a in enumerate(co))
    z=(k-1)*(m-1)
    t=k-1
    assert sum((i-t)*a*z**i for i,a in enumerate(co))==0 and z>=1
    x=F(sum(a*z**i for i,a in enumerate(co)),z**t)
    D=k*(m-1)
    assert x==bound(k,D)
    a,b=interval(tuple(enumerate(co)),t)
    assert a<=x<=b
    lo,hi=ppm(x,x)
    states=m**k
    assert sum(co)==states
    return dict(k=k,m=m,D=D,states=states,z=z,
                lo_ppm=lo,hi_ppm=hi,degree_lo_ppm=lo//D,degree_hi_ppm=-(-hi//D))


def profile(slots):
    p=Counter(sum(row) for row in product(*slots))
    return tuple(sorted(p.items()))


def fresh(rev):
    choices=[(0,i,j) for i in range(4) for j in range(i,4)]
    inputs=list(product(choices,repeat=3))
    data=Counter()
    smax=F(0)
    seen=Counter()
    for slots in (inputs[::-1] if rev else inputs):
        spec=profile(slots)
        data[spec]+=1
        if len(spec)==1:
            continue
        for j,_ in (spec[:-1][::-1] if rev else spec[:-1]):
            lo,hi=interval(spec,j,43)
            limit=bound(3,6)
            if hi>limit:
                # Include tied maxima: the candidate z=4 is an exact
                # certificate if scores step by one. For larger steps use
                # the integer-scaled two-level polynomial instead.
                assert all(a==b and b<c for a,b,c in slots)
                assert len({c for a,b,c in slots})==1 and j==2*slots[0][2]
                assert unique(3,3)["z"]==4
                assert lo<=limit<=hi
                lo=hi=limit
            assert lo<=hi<=limit, (slots,j,lo,hi)
            smax=max(lo,smax)
            seen[spec,j]+=1
    assert len(inputs)==1000 and sum(data.values())==1000
    assert smax<=limit
    assert sum((len(s)-1)*n for s,n in data.items())==sum(seen.values())
    # The slots (0,0,1) repeated three times give the limiting equality.
    witness=profile(((0,0,1),)*3)
    assert seen[witness,2]>0 and unique(3,3)["lo_ppm"]==UNIT*limit
    return dict(k=3,m=3,D=6,assignments=len(inputs),distinct=len(data),
                constant=sum(n for s,n in data.items() if len(s)==1),
                cuts=sum(seen.values()),distinct_cuts=len(seen),
                maximum_num=limit.numerator,maximum_den=limit.denominator)


def run(rev,write):
    def order(seq):
        return list(seq)[::-1] if rev else seq
    answers={}
    for stage in order(["old","deletion","product","ternary"]):
        start=time.monotonic()
        if stage=="old":
            answers[stage]=old(rev),("family","d","k")
        elif stage=="product":
            answers[stage]=[unique(k,m) for k,m in
                    order(product((2,3,4,8,16,32,64),(2,3,5,9)))],("k","m")
        elif stage=="deletion":
            answers[stage]=[shadow(name,c,rev) for name,c in
                    order(product(fields(),(0,1)))],("family","weighted")
        else:
            answers[stage]=[fresh(rev)],("k","m")
        print(stage,"seconds",round(time.monotonic()-start,3),flush=True)
    for name,(data,keys) in answers.items():
        report("shadow_"+name,data,keys,write)
    print(sum(r["families"] for r in answers["deletion"][0]),"families")
    print(answers["ternary"][0])
    print([(r["family"],r["weighted"],r["equalities"]) for r in answers["deletion"][0]])


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write",action="store_true")
    ap.add_argument("--reverse",action="store_true")
    args=ap.parse_args()
    run(args.reverse,args.write)
