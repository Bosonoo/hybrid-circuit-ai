"""Rational checks for SLICESHIFT. Run with assertions and -I -B."""
from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement
from math import comb, ceil, floor
from pathlib import Path
import argparse
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from rowload import csv_file
from rowslice_bits import bounds, ceil_bits
from slicecap import coeffs


def moments(values,k):
    n=len(values)
    assert 0<k<n
    xs=[n*x-sum(values) for x in values]
    sums=[sum(t) for t in combinations(xs,k)]
    total=comb(n,k)
    assert len(sums)==total and sum(sums)==0
    p,q,r,s=(F(comb(k,j),comb(n,j)) if j<=k else F(0) for j in range(1,5))
    B=sum(i*i for i in xs)
    A=sum(i**4 for i in xs)
    second=(p-q)*B
    fourth=p*A-4*q*A+3*q*(B*B-A)+6*r*(2*A-B*B)+s*(3*B*B-6*A)
    assert second*total==sum(x*x for x in sums)
    assert fourth*total==sum(x**4 for x in sums)
    u=p*(1-p)
    assert second>=u*B and fourth<=19*B*B
    hits=sum(x>=0 for x in sums)
    assert F(hits,total)>=u*u/76
    return total,hits


def moment_grid(n,rev):
    samples=[(0,)+x for x in combinations_with_replacement(range(5),n-1) if x[-1]>0]
    assert len(samples)==comb(n+3,4)-1
    ks=list(range(1,n))
    if rev:
        samples.reverse()
        ks.reverse()
    data=[]
    for k in ks:
        results=[moments(x,k) for x in samples]
        v=min(F(a,b) for b,a in results)
        data.append(dict(n=n,k=k,sets=len(samples),subsets=sum(r[0] for r in results),
                         least=str(v),sign_floor=str((F(k,n)*(1-F(k,n)))**2/76)))
    return data


def overlap(L,r,k,m):
    p,q=F(k,r),F(m-k,L-r)
    assert 0<p<q<1
    pi=F(comb(r,k)*comb(L-r,m-k),comb(L,m))
    assert pi==F(comb(m,k)*comb(L-m,r-k),comb(L,r))
    return p,q,pi


def usable(L,r,k,m):
    return 0<F(k,r)<F(m-k,L-r)<1


def lower(L,r,k,m):
    p,q,pi=overlap(L,r,k,m)
    z=p*(1-q)/q/(1-p)
    hinge,at=coeffs(L,r,k,m)
    assert F(at,comb(L,r))==pi
    # Dual orientation: vary the m-set and keep the r-set fixed.
    h2,a2=coeffs(L,m,k,r)
    assert F(a2,comb(L,m))==pi
    value=F(comb(L,r),hinge)
    assert value==F(comb(L,m),h2)
    if L<=20:
        val=sum((k+1-i)*comb(r,i)*comb(L-r,m-i)
                for i in range(max(0,r+m-L),k+1))
        assert val==h2
    assert (1-z)**2/pi<=value<=1/pi
    return ceil(value)


def upper(L,r,k,m,c,a,b):
    p,q,pi=overlap(L,r,k,m)
    v=min(p*(1-p),q*(1-q))
    w=(1-c)/(1-F(m,L))
    shifted=1-w*(1-p)
    assert shifted<=a
    g=(c-a)/(c-shifted)
    def move(x):
        return c+g*(1-w*(1-x)-c)
    assert 0<w<=1 and 0<g<=1 and 0<=move(0)<move(1)<=1
    assert move(p)==a and move(q)==b and move(F(m,L))==c
    assert move(0)*(L-m)+move(1)*m==c*L
    val=228*L/(pi*v*v)
    assert ceil(val)-1<val<=ceil(val)
    return ceil(val)


def rounded(L,r,a,b):
    assert 0<a<b<1 and 0<r<L
    c=(r*a+(L-r)*b)/L
    m=floor(L*c)
    w=(1-c)/(1-F(m,L))
    kp=ceil(r*a)
    km=floor(r*(1-(1-a)/w))
    assert km<=kp
    lo=lower(L,r,kp,m) if usable(L,r,kp,m) else -1
    hi=upper(L,r,km,m,c,a,b) if usable(L,r,km,m) else -1
    n=comb(L,r)
    if hi!=-1:
        assert lo<=hi
        n=min(n,hi)
    if b-r*(b-a)>=0 or L*c<=1:
        n=min(n,L)
    assert max(L,lo)<=n
    return dict(L=L,r=r,a=str(a),b=str(b),m=m,plus=kp,minus=km,
                hinge=-1 if lo<0 else ceil_bits(lo),
                moment=-1 if hi<0 else ceil_bits(hi),
                low=ceil_bits(max(L,lo)),high=ceil_bits(n))


def odd(L):
    r=L//4
    a,b=F(1,4),F(1,2)
    assert (L-1)%16==0 and L%16==1
    val=rounded(L,r,a,b)
    old=bounds(L,r,a,b)
    assert val["hinge"]>=0 and val["moment"]>=0
    low=max(val["low"],old["lower"])
    high=min(val["high"],old["upper"])
    assert low<=high
    return dict(**val,old_lower=old["lower"],old_upper=old["upper"],
                new_lower=low,new_upper=high)


def run(rev,write):
    def order(xs):
        return list(xs)[::-1] if rev else xs
    result={}
    for part in order(("moments","grid","odd")):
        start=time.monotonic()
        if part=="moments":
            rows=[y for n in order(range(2,10)) for y in moment_grid(n,rev)]
            rows.sort(key=lambda r:(r["n"],r["k"]))
            print(sum(x["sets"] for x in rows),sum(x["subsets"] for x in rows))
        elif part=="grid":
            inputs=[(L,r,F(a,8),F(b,8)) for L in range(3,21) for r in range(1,L)
                    for a,b in combinations(range(1,8),2)]
            rows=[rounded(*args) for args in order(inputs)]
            rows.sort(key=lambda x:(x["L"],x["r"],F(x["a"]),F(x["b"])))
            for i in (0,1):
                for j in (0,1):
                    print(i,j,sum((r["hinge"]>=0)==i and (r["moment"]>=0)==j
                                  for r in rows))
        else:
            rows=[odd(2**x+1) for x in order(range(5,15))]
            rows.sort(key=lambda r:r["L"])
            print([(r["L"],r["old_lower"],r["old_upper"],r["new_lower"],
                    r["new_upper"]) for r in rows])
        result[part]=rows
        print(part,"seconds",round(time.monotonic()-start,3),flush=True)
    for name,rows in result.items():
        csv_file(rows,HERE/"metrics"/("sliceshift_"+name+"_001.csv"),write)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write",action="store_true")
    ap.add_argument("--reverse",action="store_true")
    a=ap.parse_args()
    run(a.reverse,a.write)
