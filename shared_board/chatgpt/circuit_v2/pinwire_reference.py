"""PINWIRE. Independent numerical check using decimal coefficients.

Implements exp and reciprocal on truncated power series directly. The same
code in the degree-zero case checks finite rosters by weighted counting.
This module neither imports the interval arithmetic nor the input generator.
"""
from decimal import Decimal as D, localcontext
from functools import lru_cache

PRECISION = 88


def model_weights(net):
    def convert(arr):
        return tuple(map(convert,arr)) if isinstance(arr,list) else D.from_float(arr)
    return {n:convert(v.tolist()) for n,v in net.state_dict().items()}


def addition(a,b):
    return tuple(u+v for u,v in zip(a,b,strict=True))


def mult(a,b):
    return tuple(sum(x*y for x,y in zip(a,b[j::-1])) for j in range(len(b)))


def scalar(a,t):
    return tuple(z*t for z in a)


def quotient(a,b):
    # Long division by a power series with nonzero constant.
    out=[]
    for j,t in enumerate(a):
        out.append((t-sum(q*p for q,p in zip(out,b[j::-1])))/b[0])
    return tuple(out)


def exp(a):
    # The formal identity (exp u)' = u' exp u.
    q=[a[0].exp()]
    u=tuple(k*v for k,v in enumerate(a))[1:]
    for j in range(1,len(a)):
        q.append(sum(v*t for v,t in zip(u,reversed(q)))/j)
    return tuple(q)


def visit(weights,r,n=None,reverse=False):
    """At n=None, full jets in x at zero. At integer n, scalar evaluation."""
    slots="p.learn.0.weight" in weights
    hidden="p.learn.0" if slots else "p.front.0"
    width=2*r+2
    zero=(D(0),)*(r+1 if n is None else 1)
    unity=(D(1),)+zero[1:]
    def linear(name,body,post=""):
        rows=weights[name+".weight"+post]
        bias=weights[name+".bias"+post]
        columns=list(zip(*body,strict=True))
        return tuple(tuple(sum(x*y for x,y in zip(row,col,strict=True))+
                           (offset if i==0 else 0) for i,col in enumerate(columns))
                     for row,offset in zip(rows,bias,strict=True))
    def g(body):
        return quotient(unity,addition(unity,exp(scalar(body,-1))))
    def squash(body):
        a=exp(scalar(body,2))
        return quotient(addition(a,scalar(unity,-1)),addition(a,unity))
    def minus(x,y):
        return tuple(p-q for p,q in zip(x,y,strict=True))
    @lru_cache(maxsize=8192)
    def cell(old,shared,filtered,channel):
        raw=[old,shared,filtered,*(unity if q else zero for q in channel)]
        z=tuple(squash(v) for v in linear(hidden,raw))
        if slots:
            beta,drive,inhibit=linear("p.learn.2",z)
            delta=minus(g(minus(drive,mult(scalar(filtered,2),g(inhibit)))),old)
            return addition(old,mult(g(beta),delta))
        state=minus(scalar(old,2),unity)
        rx,kx,hx=linear("p.cell",z,"_ih")
        rh,kh,hh=linear("p.cell",[state],"_hh")
        target=squash(addition(hx,mult(g(addition(rx,rh)),hh)))
        update=mult(g(addition(kx,kh)),minus(state,target))
        return scalar(addition(addition(target,update),unity),D("0.5"))
    out={}
    for j in (reversed(range(2**r)) if reverse else range(2**r)):
        signal=zero
        history=[zero]*(width+1)
        # Number the two sites at each level in increasing lane order.
        # Generate the pulses directly from the event number.
        for event in range(2*r+1):
            pair=()
            if event>0:
                level,lane=divmod(event-1,2)
                direction=lane if level==0 or j&(1<<level)==0 else 1-lane
                pair=(level*2+direction,level*2+lane+2)
            for lit in (True,True,True,False):
                total=tuple(sum(z) for z in zip(*history[:-1],strict=True))
                inactive=history[-1]
                if n is None:
                    shared=addition(inactive,(D(0),)+minus(total,scalar(inactive,width))[:-1])
                else:
                    assert n>=width
                    shared=((total[0]+inactive[0]*(n-width))/n,)
                current=[]
                for i,p in enumerate(history):
                    if lit:
                        channel=(event==0 and i==j%2,i in pair,event==0,event>0,False,False)
                    else:
                        channel=(False,False,False,False,False,True)
                    current.append(cell(p,shared,signal,channel))
                signal=addition(signal,scalar(minus(shared,signal),D("0.9")))
                history=current
        out[j]=minus(scalar(history[-3],12),scalar(history[-2],12))
    cell.cache_clear()
    return out


def audit(net,r,n=None,reverse=False):
    with localcontext() as ctx:
        ctx.prec=PRECISION
        all_rows=visit(model_weights(net),r,n,reverse)
        contrast=tuple(sum(y*((-1)**j.bit_count()) for j,y in zip(all_rows,vals,strict=True))/
                       (2**r) for vals in zip(*all_rows.values(),strict=True))
        return all_rows,contrast
