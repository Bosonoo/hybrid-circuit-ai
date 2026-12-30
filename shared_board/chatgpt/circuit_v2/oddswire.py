"""ODDSWIRE. Two windows of strict second-pivot preference.

Fixed q in (0,1), w=q/(1-q). m counts dates after the second execution.
The expression called e(m) is (J2-J1)(1+w)^m/4 from SECONDWIRE.
All interval tests use exact integer or rational operations.
"""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from math import comb

BASE=10**9
BOTTOM=BASE//100
L=88*(BASE//1000)
H=89*(BASE//1000)


def znum(l,n,d):
    # Four times z_l, in units d^(-l).
    if l==0:return -1
    return 4*(d+n)**l-5*d**l-3*l*n*d**(l-1)


def positive_part(z,cap):
    return min(max(z,0),cap)


def scale(n,d,m):
    """Return 4 d^m times the convolution, plus the numerator of 4 z_m."""
    assert min(m,n,d)>0
    value=0
    for l in range(1,m):
        z=znum(l,n,d)
        if z<=0:continue
        cap=4*d**l
        for i in range(min(m-l,(z+cap-1)//cap)):
            val=min(z-i*cap,cap)
            value+=comb(m-l-1,i)*n**(i+1)*d**(m-l-1-i)*val
    return value,znum(m,n,d)


def scaled(m,w):
    assert m>=0 and isinstance(w,F) and w>0
    if not m:return F()
    n,d=w.numerator,w.denominator
    mass,z=scale(n,d,m)
    return F((d+n)**m-2*d**m-min(z,0)-mass,d**m)


def delta(m,w):
    """Exact difference of the conditional costs."""
    return 4*scaled(m,w)/(1+w)**m


@lru_cache(maxsize=100000)
def quantities(n,m):
    value,z=scale(n,BASE,m)
    return (BASE+n)**m-2*BASE**m,value,z


def sign(m,a,b):
    """Sufficient strict sign on an entire rational odds interval, m>=2."""
    assert 0<a<=b and m>=2
    x,r,p=quantities(a,m)
    y,s,q=quantities(b,m)
    if p>=0 and x>s:return 1
    if q<0 or y<r:return -1
    return 0


def lower_slope(m,a,b):
    # Test B_m>0 after saturation of g_0, with denominator 4 BASE^m.
    d=BASE
    assert znum(m,a,d)>=4*d**m
    value=-2*d**m
    for l in range(1,m):
        za=znum(l,a,d)
        if za<=0:continue
        zb=znum(l,b,d)
        cap=4*d**l
        # h_i=g_i-g_{i+1}. Only these (at most two) i may have a
        # positive lower bound. Dropping terms preserves a lower bound.
        for i in {max(0,za//cap-1),za//cap}:
            if i>=m-l:continue
            val=positive_part(za-i*cap,cap)-positive_part(zb-(i+1)*cap,cap)
            if val>0:
                value+=comb(m-l-1,i)*a**(i+1)*d**(m-l-1-i)*val
    return value


def early(a,b):
    """A positive and then a negative witness, strictly after m=2."""
    i=(196*BASE+50*(a+b))//(100*(a+b))
    j=max(20,(320*BASE+50*(a+b))//(100*(a+b)))
    assert j>i>2
    if sign(i,a,b)>0 and sign(j,a,b)<0:return (i,j)


def late(a,b):
    """Certify no new negative block, except for the polynomial at m=20."""
    prefix=0
    for m in range(3,23):
        if m==20 and b<=H:continue
        if sign(m,a,b)>0:continue
        if sign(m-1,a,b)<0:
            prefix|=1<<(m-3)
            continue
        return None
    if sign(22,a,b)<=0 or lower_slope(22,a,b)<=0:return None
    # The bit at index m-3 records reliance on the predecessor test.
    return (prefix,22)


def boxes(a,b,which,reverse=False):
    assert which in ("small","middle","upper")
    z=early(a,b)if which=="small"else late(a,b)
    if z:
        yield dict(test=which,a=a,b=b,first=z[0],second=z[1])
        return
    c=(a+b)//2
    assert a<c<b,(a,b,which)
    for u,v in (((c,b),(a,c))if reverse else ((a,c),(c,b))):
        yield from boxes(u,v,which,reverse)


def certificates(reverse=False):
    groups=[(BOTTOM,L,"small"),(L,H,"middle"),(H,BASE,"upper")]
    rows=[]
    for low,hi,mode in (reversed(groups)if reverse else groups):
        done=sorted(boxes(low,hi,mode,reverse),key=lambda a:a["a"])
        assert done[0]["a"]==low and done[-1]["b"]==hi
        assert all(a["b"]==b["a"] for a,b in zip(done,done[1:]))
        rows.extend(done)
    return sorted(rows,key=lambda z:z["a"])


def polynomial():
    """Coefficients in increasing powers of w for E_20, unchanged cells."""
    m=20
    assert znum(m,L,BASE)>0
    c=[comb(m,j)for j in range(m+1)]
    c[0]-=2
    for l in range(1,m):
        cap=4*BASE**l
        for i in range(m-l):
            r=znum(l,L,BASE)-i*cap
            s=znum(l,H,BASE)-i*cap
            assert r<=s
            if s<=0:continue
            if r>=cap:
                z=[4]
            else:
                assert 0<r<=s<cap,(i,l,r,s)
                z=[4*comb(l,j)for j in range(l+1)]
                z[0]-=5+4*i
                z[1]-=3*l
            for j,x in enumerate(z):
                c[j+i+1]-=x*comb(m-l-1,i)
    return tuple(c)


def horner(vals,x):
    value=0
    for v in reversed(vals):value=value*x+v
    return value


def slope(vals,x,y):
    # Positive coefficients are multiplied at the lower endpoint.
    return sum(i*v*(x if v>=0 else y)**(i-1)for i,v in enumerate(vals)if i)


def root(rev=False):
    c=polynomial()
    a,b=F(L,BASE),F(H,BASE)
    assert horner(c,a)<0<horner(c,b)
    segments=64
    step=(b-a)/segments
    bound=min(slope(c,a+i*step,a+(i+1)*step)
              for i in sorted(range(segments),reverse=rev))
    assert bound>0,bound
    for n in (a,(a+b)/2,b):assert horner(c,n)==scaled(20,n)
    lo,hi=F(8094197828257,10**14),F(8094197828258,10**14)
    assert a<lo/(1-lo)<hi/(1-hi)<b
    assert horner(c,lo/(1-lo))<0<horner(c,hi/(1-hi))
    return c,bound,lo,hi
