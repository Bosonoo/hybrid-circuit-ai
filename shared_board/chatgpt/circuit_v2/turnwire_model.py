"""Supplementary TURNWIRE. Polynomial models with a validated uniform remainder.

Each scalar is a polynomial on [-1,1] with outward-rounded interval
coefficients followed by an interval for the additive error. The last
component is never treated as the next known Taylor coefficient.
"""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import masswire_bound as I
import pinwire_jet as J
from pinwire_jet import plus, sub, times, ratio
from turnwire_grade import states

S=I.S
O=I.ZERO


def mag(u):
    return max(abs(u[0]),abs(u[1]))


def energy(h):
    return sum(mag(t) for t in h)


def symmetric(x):
    if x>(S<<16):
        raise ArithmeticError("split the domain")
    return -x,x


def evaluate(series,x=(-S,S)):
    assert mag(x)<=S and len(series)>=2
    out=series[-2]
    for v in reversed(series[:-2]):
        out=I.plus(v,I.mul(x,out))
    return I.plus(out,series[-1])


def product(a,b):
    """Sum of all omitted absolute products is an error bound on [-1,1]."""
    d=len(a)-1
    assert d==len(b)-1 and d>=2
    c=[J.term(a,b,i) for i in range(d)]
    t=bound=0
    for x,y in zip(a,reversed(b),strict=True):
        t+=mag(y)
        bound+=mag(x)*t
    return (*c,symmetric(I.up(bound,S)))


def coefficients(init,d,logistic):
    # f'(u)=f(u)-f(u)^2 or 1-f(u)^2. Holds for real centers and
    # interval arguments. Return normalized derivatives f^(k)/k!.
    out=[I.sig(init) if logistic else I.tanh(init)]
    for k in range(d):
        z=out[k] if logistic else (I.ONE if k==0 else O)
        out.append(I.ratio(I.sub(z,J.term(out,out,k)),k+1))
    return out


def function(u,logistic=True):
    d=len(u)-1
    assert d>=2
    c=u[0]
    dist=energy(u[1:])
    enclose=I.plus(c,symmetric(dist))
    exact=coefficients(c,d-1,logistic)
    rest=mag(coefficients(enclose,d,logistic)[d])
    # Start with the unknown dth normalized derivative for the mean
    # value form of Taylor's theorem. Its influence is multiplied by
    # the full input difference once on each pass through Horner's rule.
    p=(O,)*d+(symmetric(rest),)
    v=(O,*u[1:])
    for z in reversed(exact):
        p=product(p,v)
        assert p[0]==O
        p=(z,*p[1:])
    return p


def update(net,one,p,m,h,lit):
    hidden=tuple(function(q,False) for q in J.linear(net.front,(p,m,h)+lit))
    x,y,z=J.linear(net.last,hidden)
    if net.rc:
        gate=function(x)
        target=function(sub(y,times(product(function(z),h),2)))
        return plus(p,product(gate,sub(target,p)))
    a,b,c=J.linear(net.back,(sub(times(p,2),one),))
    release=function(plus(x,a))
    hold=function(plus(y,b))
    cand=ratio(plus(one,function(plus(z,product(release,c)),False)),2)
    return plus(cand,product(hold,sub(p,cand)))


def axis(a,b):
    lo=S//b
    hi=I.up(S,a)
    mid=(lo+hi)//2
    return mid,hi-mid


def segment(a,b,axis_pair):
    center,radius=axis_pair
    assert radius>0
    return (max(-S,(S//b-center)*S//radius),min(S,I.up((I.up(S,a)-center)*S,radius)))


def formula(plan,net,r,d,x0,panels=None):
    c,radius=x0
    initial=(O,)*(d+1)
    one=(I.ONE,)+(O,)*d
    x=((c,c),(radius,radius))+(O,)*(d-1)
    state=(initial,)*len(plan[0])
    h=initial
    for index,row in enumerate(plan):
        v=state[-1]
        delta=times(v,1-len(row))
        for p in state[:-1]:
            delta=plus(delta,p)
        m=plus(v,product(delta,x))
        buf={}
        z=[]
        for p,u in zip(state,row,strict=True):
            key=p,u
            if key not in buf:
                flags=tuple((w,)+(O,)*d for w in u)
                buf[key]=update(net,one,p,m,h,flags)
            z.append(buf[key])
        state=tuple(z)
        if panels is not None and index%4==3:
            panels.append(state)
        h=ratio(plus(h,times(m,9)),10)
    return times(sub(state[2*r],state[2*r+1]),12)
