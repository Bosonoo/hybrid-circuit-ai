"""TILTRANK. Count product outputs at the information mean, including ties."""
import argparse
from collections import Counter
from fractions import Fraction as F
from itertools import combinations_with_replacement
from math import comb, prod
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from tiltscale import ln, bounds, UNIT, exponent, target, power
from tiltcut_check import report
from tiltedge import order

LENGTHS={2:10,3:6,4:4}
VALUES=(F(3,2),F(2),F(5,2),F(3),F(4),F(16),F(256))
DEPTHS=(1,2,3,4,6,12,100,1000)
BASES=((1,2,5),(5,2,1))


def palette(q):
    return sorted(tuple(reversed(z)) for z in
                  combinations_with_replacement(range(9),q) if sum(z)==8)


def interval(rec,name,a,b,places=6):
    """Endpoints in units 10^-places. Arguments carry scale UNIT."""
    assert a<=b
    lo=int(a*10**places//UNIT)
    hi=int(-(-b*10**places//UNIT))
    assert hi-lo<=2
    rec[name+"_lo"]=lo
    rec[name+"_hi"]=hi


def integer_count(sites,rev=False):
    """Return L = product of w^w, M, tied words and positive words."""
    L=1
    counts={1:1}
    support=1
    for site in order(sites,rev):
        L*=prod(w**w for w in site if w)
        d=Counter()
        for w in order(site,rev):
            if w:
                for i,m in counts.items():
                    d[i*w]+=m
        support*=sum(w>0 for w in site)
        counts=d
    assert sum(i*m for i,m in counts.items())==8**len(sites)
    assert sum(counts.values())==support
    M=sum(m for i,m in counts.items() if i**8>=L)
    ties=sum(m for i,m in counts.items() if i**8==L)
    assert 1<=M<=support
    return L,M,ties,support


def entropy(n,L):
    a,b=bounds(8**(8*n),L)
    return F(a,8),F(b,8)


def classify(lo,hi,y,z):
    assert lo<=hi and y<=z
    return "strict" if hi<y else "contradiction" if lo>z else "open"


def word_case(q,n,rev):
    palette_q=palette(q)
    cases=list(combinations_with_replacement(range(len(palette_q)),n))
    assert len(cases)==comb(len(palette_q)+n-1,n)
    count=Counter()
    best=[None]*(n+1)
    for ids in order(cases,rev):
        sites=tuple(palette_q[i] for i in ids)
        L,M,ties,support=integer_count(sites,rev)
        # M <= exp H with equality tested without rounding.
        assert M**8*L<=8**(8*n)
        assert (M**8*L==8**(8*n))==(M==support==ties)
        count["lists"]+=1
        count["ties"]+=int(ties>0)
        count["ties_partial"]+=int(0<ties<support)
        count["left_equal"]+=int(M==support)
        count["zeros"]+=int(support<q**n)
        count["noninteger"]+=int(power(F(q),q**n,M)<0)
        endpoint,y,z=target(F(q),F(M,q**n))
        count["interior"]+=int(not endpoint)
        if M==q**n:
            assert L*M**8==8**(8*n)
            count["equal"]+=1
        else:
            a,b=entropy(n,L)
            c,d=bounds(M,1)
            count[classify(a-d,b-c,y,z)]+=1
        value=(L,ids,M,ties)
        for j in range(n+1):
            limit=q**(n-j)
            if M<=limit:
                if best[j] is None or value<best[j]:
                    best[j]=value

    row=dict(q=q,n=n)
    for k in ("lists","zeros","ties","ties_partial","left_equal","noninteger",
              "interior","equal","strict","contradiction","open"):
        row[k]=count[k]
    assert row["lists"]==sum(row[k] for k in ("equal","strict","contradiction","open"))
    caps=[]
    for j,(L,ids,M,ties) in enumerate(best):
        limit=q**(n-j)
        ceiling=limit*exponent(F(q),j)
        delta=L*ceiling**8-8**(8*n)
        mark="strict" if delta>0 else "equal" if delta==0 else "contradiction"
        record=dict(q=q,n=n,j=j,cap=limit,M=M,tied=ties,
                    sites="s"+"".join(format(i,"x") for i in ids),result=mark,
                    exact_L=L,cap_num=ceiling.numerator,cap_den=ceiling.denominator)
        interval(record,"source",*entropy(n,L))
        interval(record,"limit",*ln(ceiling))
        caps.append(record)
    return row,caps


def reference_count(sites,mu,rev=False):
    """L = exp(8D), Q, p, and reference mass at equality."""
    Q=F(1)
    L=F(1)
    out={F(1):1}
    for site in order(sites,rev):
        joint=sorted([(F(w,u),u,w) for w,u in zip(site,mu,strict=True)],reverse=True)
        remain=sum(mu)
        temp=Counter()
        for a,b,w in joint:
            Q=max(Q,F(remain,b))
            remain-=b
            if w:
                L*=a**w
            for u,m in out.items():
                temp[a*u]+=b*m
        out=temp
    assert 1<Q and L>=1
    N=8**len(sites)
    assert sum(out.values())==N and sum(a*m for a,m in out.items())==N
    p=F(sum(t for u,t in out.items() if u**8>=L),N)
    ties=F(sum(t for u,t in out.items() if u**8==L),N)
    assert 0<p<=1 and 0<=ties<=p
    return L,Q,p,ties


def likelihood(mu,n,rev):
    decks=list(combinations_with_replacement(palette(3),n))
    data={}
    for sites in order(decks,rev):
        L,Q,p,ties=reference_count(sites,mu,rev)
        c=data.setdefault(Q,Counter())
        c["lists"]+=1
        c["ties"]+=int(ties>0)
        c["zeros"]+=int(any(0 in site for site in sites))
        c["noninteger"]+=int(power(Q,p.denominator,p.numerator)<0)
        endpoint,y,z=target(Q,p)
        c["interior"]+=int(not endpoint)
        a,b=ln(1/p)
        f,g=ln(L)
        assert 1<=L<=(1/p)**8
        if p==1:
            assert L==1 and ties==1
            c["equal"]+=1
        else:
            c[classify(a-F(g,8),b-F(f,8),y,z)]+=1
    rows=[]
    for Q,c in sorted(data.items()):
        row=dict(first=mu[0],n=n,q=Q.numerator,base=Q.denominator)
        for k in ("lists","ties","zeros","noninteger","interior",
                  "equal","strict","contradiction","open"):
            row[k]=c[k]
        assert row["lists"]==sum(row[k] for k in ("equal","strict","contradiction","open"))
        rows.append(row)
    assert sum(r["lists"] for r in rows)==comb(len(palette(3))+n-1,n)
    return rows


def approach(Q,j,rev):
    Q=F(Q)
    r=1-1/Q
    opt=min(r,F(1,j))
    y,z=ln(exponent(Q,j))
    b,c=ln(Q)
    low,high=j*b-z,j*c-y
    if opt==r:
        assert low<=0<=high
        low=high=0
    rows=[]
    intervals={}
    for k in order((2,4,6),rev):
        a=opt*(1-F(1,10**k))
        assert 0<a<r and 0<j*a<1
        # The log likelihood ratio decreases strictly with error count.
        hit=(1-a)/(1-r)
        miss=a/r
        assert hit>1>miss
        u,w=ln(hit)
        f,g=ln(miss)
        vmin=j*((1-a)*u+a*f)
        vmax=j*((1-a)*w+a*g)
        assert (j-1)*w+g<vmin<=vmax<j*u
        assert vmin>high
        row=dict(q=Q.numerator,base=Q.denominator,j=j,digits=k,
                 error_num=a.numerator,error_den=a.denominator)
        interval(row,"entropy_cost",vmin,vmax,15)
        interval(row,"limit",low,high,15)
        interval(row,"gap",vmin-high,vmax-low,15)
        intervals[k]=(vmin,vmax)
        rows.append(row)
    assert intervals[2][0]>intervals[4][1]>intervals[6][1]
    assert intervals[4][0]>intervals[6][1]
    return rows


def dependent(n):
    N=2**n
    # Effective count is (N+1) / 2^(2/(N+1)) and the single word
    # of weight two is the only word reaching the information mean.
    assert 1<4<2**(N+1)
    lim=exponent(F(2),n)
    actual=F(N+1,1)/lim
    difference=actual**(N+1)-4
    label="fails" if difference>0 else "holds" if difference<0 else "equal"
    row=dict(n=n,M=1,result=label)
    a,b=bounds(N+1,1)
    c,d=bounds(2,1)
    interval(row,"entropy",a-F(2*d,N+1),b-F(2*c,N+1))
    interval(row,"false",*ln(lim))
    return row


def main(rev,write):
    tic=time.monotonic()
    def clock():
        t=time.monotonic()-tic
        assert t<3600
        return round(t,3)
    def check(name,rows,keys):
        report("rank"+name,rows,keys,write)
        print(len(rows),clock())
    def totals(rows):
        keys=("lists","ties","zeros","noninteger","interior",
              "equal","strict","contradiction","open")
        print({k:sum(row[k] for row in rows) for k in keys})
        assert not any(row["contradiction"] or row["open"] for row in rows)
    def counts():
        panels=[]
        faces=[]
        for q in order(tuple(LENGTHS),rev):
            for n in order(range(1,LENGTHS[q]+1),rev):
                row,cap=word_case(q,n,rev)
                panels.append(row)
                faces.extend(cap)
        check("",panels,("q","n"))
        check("_caps",faces,("q","n","j"))
        totals(panels)
        print(Counter(r["result"] for r in faces))
        assert not any(r["result"]=="contradiction" for r in faces)

    def comparisons():
        rows=[s for mu in order(BASES,rev) for n in order(range(1,5),rev)
              for s in likelihood(mu,n,rev)]
        check("_likelihood",rows,("first","n","q","base"))
        totals(rows)

    def examples():
        rows=[r for q in order(VALUES,rev) for j in order(DEPTHS,rev)
              for r in approach(q,j,rev)]
        check("_limit",rows,("q","base","j","digits"))
        exceptions=[dependent(n) for n in order((3,4,5,6,8,12),rev)]
        check("_negative",exceptions,("n",))
        print(Counter(r["result"] for r in exceptions))
        assert any(r["result"]=="fails" for r in exceptions)

    for job in order((counts,comparisons,examples),rev):
        job()
    print("seconds",clock())


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write",action="store_true")
    cli.add_argument("--reverse",action="store_true")
    args=cli.parse_args()
    main(args.reverse,args.write)
