"""PINWIRE. Taylor coefficients with outward-rounded dyadic endpoints.

A series stores Taylor coefficients (ordinary powers, no factorial left to
divide out). At every finite composition truncate after order r. Higher
powers cannot affect any lower one. The only interval evaluations of
elementary functions are at order zero, via masswire_bound.py.
"""
from functools import lru_cache
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import masswire_bound as I
import smoothwire as lanes


def plus(a,b):
    return tuple(I.plus(q,w) for q,w in zip(a,b,strict=True))


def sub(a,b):
    return tuple(I.sub(q,w) for q,w in zip(a,b,strict=True))


def times(a,k):
    return tuple(I.times(q,k) for q in a)


def ratio(a,k):
    return tuple(I.ratio(q,k) for q in a)


def term(a,b,t):
    val=I.ZERO
    for j in range(t+1):
        val=I.plus(val,I.mul(a[j],b[t-j]))
    return val


def product(a,b):
    assert len(a)==len(b)
    return tuple(term(a,b,i) for i in range(len(a)))


def shift(a):
    return (I.ZERO,)+a[:-1]


def jet(a,logistic=False):
    """y' = u' (y - y^2) or u' (1-y^2). Triangular recursion."""
    out=[I.sig(a[0]) if logistic else I.tanh(a[0])]
    gain=[]
    for j in range(1,len(a)):
        left=out[-1] if logistic else (I.ONE if j==1 else I.ZERO)
        gain.append(I.sub(left,term(out,out,j-1)))
        dy=I.ZERO
        for k in range(1,j+1):
            dy=I.plus(dy,I.times(I.mul(a[k],gain[j-k]),k))
        out.append(I.ratio(dy,j))
    return tuple(out)


def sigma(a):
    return jet(a,True)


def linear(layer,vec):
    mat,bias=layer
    blank=[0]*len(bias)
    return tuple(zip(*(I.affine(mat,bias if j==0 else blank,column)
                       for j,column in enumerate(zip(*vec,strict=True))),strict=True))


def layer_step(net,p,m,h,v):
    one=(I.ONE,)+(I.ZERO,)*(len(p)-1)
    middle=tuple(jet(q) for q in linear(net.front,(p,m,h)+v))
    x,y,z=linear(net.last,middle)
    if net.rc:
        g=sigma(x)
        target=sigma(sub(y,times(product(sigma(z),h),2)))
        return plus(product(sub(one,g),p),product(g,target))
    a,b,c=linear(net.back,(sub(times(p,2),one),))
    reset=sigma(plus(x,a))
    keep=sigma(plus(y,b))
    candidate=ratio(plus(one,jet(plus(z,product(reset,c)))),2)
    return plus(product(keep,p),product(sub(one,keep),candidate))


def histories(r,rev):
    return range((1<<r)-1,-1,-1) if rev else range(1<<r)


def bits(r,j):
    assert 0<=j<1<<r
    return tuple((j>>i)&1 for i in range(r))


def enclose(model,r,rev=False):
    """r+1 coefficients of D over all histories. No frequency variable
    exists in the actual learner. Here it varies background multiplicity."""
    net=I.Interval(model)
    zero=(I.ZERO,)*(r+1)
    one=(I.ONE,)+(I.ZERO,)*r
    @lru_cache(maxsize=8192)
    def step(p,m,h,flags):
        v=tuple(one if b else zero for b in flags)
        return layer_step(net,p,m,h,v)
    out={}
    for j in histories(r,rev):
        w=lanes.local(r,"even",bits(r,j))
        assert len(w)==2*r+2 and all(w)
        state=(zero,)*(len(w)+1)
        h=zero
        for t in range(4*(2*r+1)):
            start=t<3
            lit=t%4!=3
            # p_bg + x sum_active(p_i-p_bg)
            delta=times(state[-1],-len(w))
            for p in state[:-1]:
                delta=plus(delta,p)
            m=plus(state[-1],shift(delta))
            def flags(v):
                mark=lit and t>=4 and (v>>(t//4))&1
                return (start and v&1,mark,start,t>=4 and lit,0,not lit)
            state=tuple(step(p,m,h,flags(v)) for p,v in zip(state,w+(0,),strict=True))
            h=ratio(plus(h,times(m,9)),10)
        out[j]=times(sub(state[2*r],state[2*r+1]),12)
    step.cache_clear()
    return out


def coefficients(data,r):
    assert sorted(data)==list(range(1<<r)) and all(len(s)==r+1 for s in data.values())
    # All possible zero-order intervals must overlap. The true zero-order
    # difference is independent of the history in the common-background limit.
    lo=max(row[0][0] for row in data.values())
    hi=min(row[0][1] for row in data.values())
    assert lo<=hi
    series=(I.ZERO,)*(r+1)
    for j,v in data.items():
        series=plus(series,times(v,(-1)**j.bit_count()))
    series=ratio(series,1<<r)
    assert all(a<=0<=b for a,b in series[:r])
    return (lo,hi),series
