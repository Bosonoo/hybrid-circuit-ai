"""VERGEWIRE. Rational confidence under two-sided variations in the error budget."""
import argparse
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations,product
from pathlib import Path
import sys
from time import monotonic

sys.path.insert(0,str(Path(__file__).resolve().parent))
import markwire_cases as cases
import vergewire as v
from pairwire import table


def settings():
    return [(0,1),(1,3),(2,3),(1,1),(2,1),(2,2),(3,3),(4,2),(5,1),
            (6,2),(7,2),(10,3),(17,6)]


def examples(k):
    t=k+1
    if t<=3:
        for moves in product(combinations(range(3),2),repeat=t):
            yield cases.build(3,0,moves)[0]
    else:
        yield from cases.paired(t)
        yield cases.build(4,0,[(1,2)]*(t-1)+[(0,3)])[0]
        yield cases.build(4,0,[(1,2)]*t)[0]


def guards(mode,t):
    return {"clean":1,"half":F(1,2),"near":F(1,10**35),"closed":0,
            "past":-t/2}[mode]


def exercise(k,m,idle,mode,reverse=False):
    p=v.channels(2**k+1,m)
    assert mode in ("near","clean","half") or p>1
    cap=F(1+idle,2*p)
    scores=runs=equal=0
    records=[]
    jobs=list(product(examples(k),((0,1),(10**23,31)),(1,-1,0)))
    for w,(extra,K),sgn in (jobs[::-1]if reverse else jobs):
        x=F(1,len(w)+extra)
        t=v.step(K,x,p)
        s=guards(mode,t)
        margin=x*(s+t)/2
        assert margin>0
        def noise(j,i):
            return (sgn or (-1)**(i+j))*cap*(1-s)
        proof=[]
        results=v.simulate(w,k,m,idle,extra,K,noise)
        for row,bits in zip(results,cases.forward(w,k+1)[1:],strict=True):
            for q,h in zip(row,bits+(0,)*bool(extra),strict=True):
                assert type(q)==F and x>=(2*h-1)*q>=margin
                equal+=abs(q)==margin
                scores+=1
            proof.append(row)
        records.append(sha256(repr((w,K,extra,sgn,proof)).encode("ascii")).digest())
        runs+=1
    return dict(k=k,m=m,p=p,idle=idle,mode=mode,runs=runs,scores=scores,equal=equal,
                digest=sha256(b"".join(sorted(records))).hexdigest())


def close(p,idle,n,K,mode):
    # Two sites with least-distance ordinary records. The opener already
    # traded at date 1. Inspect the two legal receipt bands seen by a
    # common, previously inactive receiver at the last exchange.
    k=p.bit_length()-1
    assert 1<<k==p
    x=F(1,n)
    t=v.step(K,x,p)
    s=guards(mode,t)
    opening,early=cases.competing(k+1,0,1)
    rows=[]
    for origin,sgn in ((0,1),(1,-1)):
        w,answer=cases.build(7,opening,early+[(2,origin)])
        assert int(answer[-1]==2)==origin
        r=list(v.simulate(w,k,1,idle,n-7,K,lambda j,i:sgn*F(1+idle,2*p)*(1-s)))
        q=r[-1][2]
        assert q==(2*origin-1)*x*(s+t)/2
        rows.append(q)
    assert rows[1]-rows[0]==x*(s+t)>0
    return dict(p=p,idle=idle,n=n,K=K,mode=mode,
                gap_numerator=(rows[1]-rows[0]).numerator,
                gap_denominator=(rows[1]-rows[0]).denominator)


def run(reverse=False,write=False):
    params=[(k,m,d,q)for k,m in settings() for d in (0,1)
            for q in (("clean","half","near")if k<m else ("clean","half","near","closed","past"))]
    scales=list(product((2,4,8,16,32,64),range(2),(7,29,257,10**27),(1,31),
                        ("half","near","closed","past")))
    if reverse:params.reverse();scales.reverse()
    data=[exercise(*u,reverse)for u in params]
    report=[close(*t)for t in scales]
    if reverse:data.reverse();report.reverse()
    assert {d["p"]for d in data}=={1,2,4,8,11,10,7,32}
    table("verge_scores",data,write)
    table("verge_pairs",report,write)
    for name in ("runs","scores","equal"):
        print(name,sum(d[name]for d in data))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions")
    start=monotonic()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reverse",action="store_true")
    p.add_argument("--write",action="store_true")
    a=p.parse_args()
    assert not(a.reverse and a.write)
    run(a.reverse,a.write)
    print("Total seconds",round(monotonic()-start,4))
