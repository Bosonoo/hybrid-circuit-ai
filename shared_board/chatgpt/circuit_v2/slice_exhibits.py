"""ROWSLICE and SLICECAP. Recompute publication data from the five small CSVs.

A separate recurrence for the overlap law and a separate extraction of the
example strings guard against errors in the tabulation. This script
does not import the audit or the LP solver. It cannot verify a theorem.
"""
from collections import Counter
from fractions import Fraction as Q
from itertools import product
from math import comb
from pathlib import Path
import argparse
import csv
import json

METRICS = Path(__file__).resolve().parent / "metrics"


def rows(prefix):
    with (METRICS/(prefix+"_001.csv")).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def integer_matrix(data):
    return [[f"{x:,}" if type(x) is int else str(x) for x in r] for r in data]


def upper_bit(x):
    return (int((x.numerator+x.denominator-1)//x.denominator)-1).bit_length()


def hyper(L):
    """Compute overlap with one fixed r-set as a function of the m-set.

    Reverse the varying and fixed objects in the registered hinge comparison.
    Compute the coefficients directly up to L=2048. For larger powers,
    start with k=0 and use adjacent ratios in increasing order.
    """
    m,r,k = L*7//16,L//4,L//16
    assert L%16==0
    value=comb(L-r,m)
    total=0
    for i in range(k+1):
        if i:
            value,d=divmod(value*(r-i+1)*(m-i+1),i*(L-r-m+i))
            assert d==0
        if L<=2048:
            assert value==comb(r,i)*comb(L-r,m-i)
        total+=(k+1-i)*value
    assert value==comb(r,k)*comb(L-r,m-k)
    population=comb(L,m)
    return (max((L-1).bit_length(),upper_bit(Q(population,total))),
            min((comb(L,r)-1).bit_length(),upper_bit(Q(12*L*population,value))))


def read_bits():
    old=rows("rowslice_bits")
    current=rows("slicecap_bits")
    assert len(old)==len(current)==12
    data=[]
    for a,b in zip(old,current):
        L=int(a["length"])
        assert int(b["length"])==L==2**(3+len(data))
        assert a["lower"]==b["old_lower"] and a["upper"]==b["old_upper"]
        limits=(3,3) if L==8 else hyper(L)
        assert (int(b["lower"]),int(b["upper"])) == limits
        assert int(a["all"]) == (comb(L,L//4)-1).bit_length()
        data.append([L,int(a["all"]),int(a["lower"]),int(a["upper"]),*limits])
    return integer_matrix(data)


def finite():
    h=rows("rowslice_constant")
    assert len(h)==24
    data=[]
    for L in range(5,11):
        found=[]
        literals=L*(L-1)//2
        for t in map(Q,["1/4","1/2","2/3","9/10"]):
            rec,=[v for v in h if int(v["length"])==L and t==Q(v["t"])]
            assert (rec["r"],int(rec["words"]),int(rec["rows"]))==("2",literals,L)
            u=(2*t+(L-2)*max(0,2*t-1))/L
            assert Q(rec["u"])==u
            found.append(str(u))
        data.append([L,literals,L,*found])
    return integer_matrix(data)


def recount():
    h=rows("rowslice_orbits")
    assert len(h)==1738
    totals,levels,supports=[],[],[]
    seen=set()
    for L,R in [(2,3),(3,2),(4,2)]:
        panel=[x for x in h if x["length"]==str(L)]
        mass=sum(int(x["mult"]) for x in panel)
        for x in panel:
            key=(L,int(x["mask"]),x["t"])
            assert key not in seen and int(x["rivals"])==R
            seen.add(key)
            K=int(x["words"])
            assert K==key[1].bit_count() and key[1] < 1<<(R**L)
            assert 1<=int(x["rows"])<=K
            tau,q,t,u=map(Q,(x["fractional"],x["q"],x["t"],x["u"]))
            assert int(x["integral"])<=tau<=min(K,L)
            assert q==(max(2,tau) if K>1 else 1)
            floor=max(0,2*t-1)
            assert u==floor+(t-floor)/q
            assert Q(x["gain"])==t/(1+t)-u/(1+u)
            b=min(L,K)
            tight=int(x['tight'])
            expected=(1<<min(max(2,int(x["integral"])),b))-1
            assert tight==(expected if t in (Q(1,2),Q(2,3)) else -1)
        include=[x for x in panel if x["t"]=="1/2"]
        assert set(x["t"] for x in panel)==({"1/2","2/3"} if L==2
                                             else {"1/4","1/2","2/3","9/10"})
        count=2**(R**L)-1
        assert len(panel)==len(include)*(2 if L==2 else 4)
        assert mass==count*(2 if L==2 else 4)
        assert sum(int(x["mult"]) for x in include)==count
        totals.append([L,R,count,len(include),len(panel),mass])
        cnt=Counter()
        for x in include:
            cnt[x['q']]+=int(x['mult'])
        levels.append([L,*[cnt[v]for v in ('1','2','5/2','3','4')]])
        for k in range(2,L+1):
            eligible=[x for x in include if int(x['words'])>=k]
            eq=[x for x in eligible if int(x['tight']) >> (k-1) & 1]
            supports.append([L,k,len(eligible),len(eq),
                             sum(int(x['mult'])for x in eligible),
                             sum(int(x['mult'])for x in eq)])
    return {k:integer_matrix(z) for k,z in [('orbit',totals),('level',levels),('support',supports)]}


def example():
    mask=360
    A=[w for i,w in enumerate(product([1,2],repeat=4)) if mask&(1<<i)]
    entries=[x for x in rows('rowslice_orbits') if int(x['length'])==4 and int(x['mask'])==mask]
    assert len(entries)==4 and {x['fractional']for x in entries}=={'5/2'}
    assert {x['integral']for x in entries}=={'2'}
    out=[]
    for word in A:
        y=[Q(1,2) if a==2 else Q(0) for a in word]
        assert 2*y[0]+sum(y[1:])==1
        out.append([''.join(map(str,word)),*map(str,y)])
    return out


def collect():
    return dict(**recount(),finite=finite(),bits=read_bits(),hits=example())


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",type=Path)
    opt=p.parse_args()
    tab=collect()
    if opt.check:
        figs=json.loads(opt.check.read_bytes())
        tables={k:v["data"] for k,v in figs.items() if "heads" in v}
        assert tables==tab
        print(len(tab),"tables match source measurements")
    else:
        print(json.dumps(tab))
