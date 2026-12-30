"""PIVOTGAIN. Price of restricting the decision to the first execution.

We work on 0<=x<=12/5. Raise exact rational bounds on integrals of
(-F)_+ from ODDSWIRE and certify the unique maximum of the gain.
"""
from fractions import Fraction as F
from math import factorial
from functools import lru_cache
from time import monotonic
from pathlib import Path
import argparse
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pairwire import table
import oddswire_limit as v


def signed(x,h,upper):
    """h-th repeated integral from 0 of minus F, h=1,2."""
    assert h in (1,2)and 0<=x<=v.BOUND
    hsum=sum(x**j/factorial(j)for j in range(h))
    y=(x**h/factorial(h)-v.exponential(x)[int(not upper)]+hsum)/4
    for i in range(-1,8):
        a=v.crossing(i)[int(not upper)] if i>=0 else F()
        b=min(x,v.crossing(i+1)[int(upper)])
        if b>a:
            j=h+i+1
            y+=v.primitive(b,x,j,upper)-v.primitive(a,x,j,not upper)
    return y


@lru_cache(None)
def windows():
    """Two interior intervals, omitted length < 10^(-17)."""
    x=[]
    for row in v.roots():
        a,b=F(row["low"],row["denom"]),F(row["high"],row["denom"])
        for _ in range(12):
            m=(a+b)/2
            u,t=v.limit(m)
            assert u<=t and u*t>0
            if (u>0)==bool(row["up"]):b=m
            else:a=m
        x.append((a,b))
    assert sum(b-a for a,b in x)<F(1,10**17)
    assert v.exponential(v.BOUND)[1]<12
    return ((F(),x[0][0]),(x[1][1],x[2][0]))


@lru_cache(None)
def mass(x,h,upper):
    """Q1 = integral of (-F)_+, Q2 = second integral."""
    assert 0<=x<=v.BOUND and h in (1,2)
    s=F()
    for a,b in windows():
        b=min(x,b)
        if a<b:
            s+=signed(b,h,upper)-signed(a,h,not upper)
            if h==2:
                s+=(x-b)*signed(b,1,upper)-(x-a)*signed(a,1,not upper)
    # I(x) <= exp(x)-1, |F| <= 16, 0 <= x-t <= 12/5.
    if upper:s+=F(40,10**17)
    return s


def direction(a,b):
    """Enclose Q1(x)-Q2(x) on a whole interval."""
    assert F()<=a<=b<=v.BOUND
    return mass(a,1,False)-mass(b,2,True),mass(b,1,True)-mass(a,2,False)


def falling(a,b):
    """Upper bound on (-F)_+ - Q1 throughout [a,b]."""
    assert v.z(a)>=0
    return max(0,(2-v.exponential(a)[0])/4+v.integral(b,True))-mass(a,1,False)


def cells(a,b,test,reverse):
    if test=="fall":
        ok=falling(a,b)<0
    else:
        x,y=direction(a,b)
        assert x<=y
        ok=x>0 if test=="up"else y<0
    if ok:
        yield dict(test=test,low=str(a),high=str(b))
    else:
        assert b-a>F(1,100000)
        m=(a+b)/2
        for j,k in (((m,b),(a,m))if reverse else ((a,m),(m,b))):
            yield from cells(j,k,test,reverse)


def peak(reverse=False):
    left,right=F(224,100),F(225,100)
    groups=((F(1),left,"up"),(left,right,"fall"),(right,v.BOUND,"down"))
    rows=[]
    for a,b,z in groups[::(-1 if reverse else 1)]:rows+=cells(a,b,z,reverse)
    rows.sort(key=lambda r:F(r["low"]))
    assert all(r["high"]==s["low"] for r,s in zip(rows,rows[1:]))
    assert rows[0]["low"]=="1"and rows[-1]["high"]=="12/5"
    assert direction(left,left)[0]>0>direction(right,right)[1]
    for _ in range(33):
        t=(left+right)/2
        x,y=direction(t,t)
        assert x<=y and x*y>0
        if x>0:left=t
        else:right=t
    l=F(10**11)
    lo=F(left*l//1,l)
    hi=F(1+right*l//1,l)
    assert direction(lo,lo)[0]>0>direction(hi,hi)[1]
    def bracket(name,x,y):
        assert x<=y
        return dict(test=name,denom=int(l),low=int(x*l//1),high=int(y*l//1+1))
    h=bracket("gain",16*mass(lo,2,False)/v.exponential(hi)[1],
              16*mass(hi,2,True)/v.exponential(lo)[0])
    pos=bracket("position",left,right)
    a=v.BOUND
    m=bracket("area",mass(a,1,False),mass(a,1,True))
    b=bracket("moment",a*mass(a,1,False)-mass(a,2,True),
              a*mass(a,1,True)-mass(a,2,False))
    return rows,[pos,h,m,b]


def main(args):
    t=monotonic()
    rows,stats=peak(args.reverse)
    table("pivotgain_intervals",rows,args.write)
    table("pivotgain_peak",stats,args.write)
    print(stats,round(monotonic()-t,3))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Keep assertions")
    z=argparse.ArgumentParser(description=__doc__)
    z.add_argument("--write",action="store_true")
    z.add_argument("--reverse",action="store_true")
    main(z.parse_args())
