"""ODDSWIRE. Rare flags, exact witnesses and transition points.

Only integer and rational arithmetic. The integrals use the ramp derivative.
"""
from fractions import Fraction as F
from functools import lru_cache
from math import factorial

BOUND=F(12,5)
A=F(3,4)
FIVE=F(5,4)
P=F(95,100)
N=F(16,10)
TICK=F(1,100)


@lru_cache(maxsize=12288)
def exponential(x,digits=35,terms=44):
    """Return a rational enclosure with a geometric upper bound for the tail."""
    assert F()<=x<=BOUND and isinstance(x,F)
    a,b=x.numerator,x.denominator
    # Partial sum through order t multiplied by b**t t!
    v=1
    power=1
    for i in range(1,terms+1):
        power*=a
        v=v*i*b+power
    bot=b**terms*factorial(terms)
    d=10**digits
    excess=F(power*a*(terms+2),((terms+2)*b-a)*(terms+1))
    return F(v*d//bot,d),F(1+int((v+excess)*d//bot),d)


def z(t,upper=False,minus=False):
    if minus:assert not upper
    return exponential(t)[int(upper)]*(1-t*TICK/2 if minus else 1)-FIVE-A*t


def cell_sum(upper,resolution=1000,reverse=False):
    """Bound the positive or negative witness integral by rectangles."""
    h=F(1,resolution)
    total=0
    if upper:
        assert z(P+TICK,True)<5
    for i in sorted(range(5),reverse=reverse):
        stop=P+TICK if upper else N-TICK*(i+1)
        assert stop%h==0
        for j in sorted(range(int(stop//h)),reverse=reverse):
            left=j*h
            right=left+h
            v=z(right,True)if upper else z(left,False,True)
            g=min(1,max(0,v-i))
            if g:total+=g*(stop-(left if upper else right))**i*h/factorial(i)
    return total


def witnesses(reverse=False,resolution=1000):
    positive=exponential(P)[0]*(1-P*TICK/2)
    assert positive-FIVE-A*(P+TICK)>0
    assert exponential(N)[0]*(1-N*TICK/2)-FIVE-A*(N+TICK)>0
    low=(positive-2)/4-cell_sum(True,resolution,reverse)
    high=(exponential(N+TICK)[1]-2)/4-cell_sum(False,resolution,reverse)
    assert low>0>high
    return low,high


@lru_cache(None)
def crossing(i):
    """Enclose the solution of exp(u)-5/4-3u/4=i, or the right boundary."""
    a,b=F(),BOUND
    if z(b,True)<i:return b,b
    assert z(a,True)<i<z(b)
    for _ in range(67):
        c=(a+b)/2
        if z(c,True)<i:
            a=c
        else:
            assert z(c)>i
            b=c
    return a,b


def primitive(u,x,j,upper):
    assert 0<=u<=x and j>=1
    b=x-u
    scale=sum(b**t/factorial(t)for t in range(j+1))
    return scale*exponential(u)[int(upper)]+A*b**(j+1)/factorial(j+1)


def integral(x,upper,reverse=False):
    # Each term is the integral of (e^u - 3/4)(x-u)^j/j!
    # over the (possibly truncated) ramp of G_{j-1}.
    assert 0<=x<=BOUND and z(BOUND,True)<8
    v=F()
    for j in sorted(range(1,9),reverse=reverse):
        a=crossing(j-1)[int(not upper)]
        b=min(x,crossing(j)[int(upper)])
        if b>a:
            v+=primitive(b,x,j,upper)-primitive(a,x,j,not upper)
    return v


def limit(x,reverse=False):
    """Enclose F(x), with Delta_m tending to 16 exp(-x) F(x)."""
    assert isinstance(x,F)
    if z(x,True)<0:
        a,b=exponential(x)
        return -A*(b-1-x),-A*(a-1-x)
    assert z(x)>=0
    return tuple((exponential(x)[int(u)]-2)/4-integral(x,not u,reverse)
                 for u in (False,True))


def roots(reverse=False):
    rows=[]
    for j,(a,b)in enumerate(((7,9),(10,13),(20,24)),1):
        a,b=F(a,10),F(b,10)
        rising=j!=2
        assert (limit(a)[1]<0<limit(b)[0]if rising else limit(b)[1]<0<limit(a)[0])
        for _ in range(52):
            c=(a+b)/2
            low,high=limit(c,reverse)
            assert low<=high and (low>0 or high<0)
            if (high<0)==rising:a=c
            else:b=c
        d=10**14
        left,right=int(a*d),int(b*d)+1
        assert right-left<=2
        lower=limit(F(left,d),reverse)
        upper=limit(F(right,d),reverse)
        assert (lower[1]<0<upper[0]if rising else upper[1]<0<lower[0])
        rows.append(dict(index=j,denom=d,low=left,high=right,up=int(rising)))
    return rows
