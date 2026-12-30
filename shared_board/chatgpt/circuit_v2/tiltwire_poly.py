"""TILTWIRE. Signs on (0,1] of an exact rational polynomial.

Coefficients in increasing order. Empty tuple denotes zero. Distinct interior
roots are counted by a Sturm chain after removal of any endpoint factors.
Positive Bernstein tests on the whole interval are independent checks.
"""
from fractions import Fraction as F
from math import comb


def clean(p):
    v=list(map(F,p))
    while v and not v[-1]:v.pop()
    return tuple(v)


def value(p,t):
    a=F()
    for b in p[::-1]:
        a=a*t+b
    return a


def plus(a,b):
    c=[F(0)]*max(len(a),len(b))
    for s in (a,b):
        for i,v in enumerate(s):c[i]+=v
    return clean(c)


def times(a,b):
    c=[F(0)]*(len(a)+len(b))
    for i,x in enumerate(a):
        for j,y in enumerate(b):c[i+j]+=x*y
    return clean(c)


def prod(factors):
    a=(F(1),)
    for p in factors:a=times(a,p)
    return a


def divide(p,q):
    x=clean(p)
    a=[F(0)]*max(0,len(p)-len(q)+1)
    assert q and q[-1]
    while len(x)>=len(q):
        i=len(x)-len(q)
        a[i]=x[-1]/q[-1]
        x=plus(x,(F(0),)*i+tuple(-a[i]*v for v in q))
    return clean(a),x


def sturm(p):
    v=[clean(p)]
    if len(p)<2:return v
    v.append(tuple(i*p[i]for i in range(1,len(p))))
    while True:
        _,r=divide(*v[-2:])
        if not r:return v
        v.append(tuple(-x/abs(r[-1])for x in r))


def sign(v):
    return int(v>0)-int(v<0)


def changes(chain,t):
    s=[a for p in chain if (a:=sign(value(p,t)))]
    return sum(a!=b for a,b in zip(s,s[1:]))


def strip(p):
    # Remove q and 1-q powers. Neither changes the interior sign.
    p=clean(p)
    left=right=0
    while p and p[0]==0:
        left+=1
        p=p[1:]
    while p and value(p,F(1))==0:
        right+=1
        p,r=divide(p,(1,-1))
        assert not r
    return p,left,right


def intervals(p):
    """Return disjoint intervals containing one zero each (0<q<1).

    At an exact midpoint root of any multiplicity, factor all copies before
    splitting to preserve nonzero endpoints of every subsequent count.
    """
    def isolate(poly,a,b,l):
        assert value(poly,a)and value(poly,b)
        s=sturm(poly)
        count=changes(s,a)-changes(s,b)
        assert 0<=count<len(poly)and l<=192
        if count==0:return []
        if l>=45 and count==1 and value(p,a) and value(p,b)and a>0 and b<1:
            return [(a,b)]
        c=(a+b)/2
        add=[]
        while value(poly,c)==0:
            poly,r=divide(poly,(-c,1))
            assert not r
            add=[(c,c)]
        out=isolate(poly,a,c,l+1)+add+isolate(poly,c,b,l+1)
        assert len(out)==count
        return out
    if not p:return []
    roots=isolate(p,F(0),F(1),0)
    for a,b in zip(roots,roots[1:]):assert a[1]<=b[0]
    return roots


def analyze(f):
    f=clean(f)
    p,l,r=strip(f)
    if not p:return ("zero",0,0,0,0,0),[]
    n=len(p)-1
    b=[sum(p[i]*comb(j,i)/comb(n,i)for i in range(j+1))for j in range(n+1)]
    brackets=intervals(p)
    x,y=sign(p[0]),sign(value(p,F(1)))
    assert x*y
    if all(x*t>=0 for t in b):
        assert not brackets and x==y
    marker="has_root"if brackets else "plus"if x==1 else "minus"
    roots=[(a,c,sign(value(p,a)),sign(value(p,c))) for a,c in brackets]
    return (marker,l,r,x,y,len(roots)),roots
