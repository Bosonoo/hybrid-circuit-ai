"""GRIDWIRE. Sharp closed endpoint when m divides the positive number T-1."""
from fractions import Fraction as F
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import markwire as g


def levels(k,m):
    assert k>=m>=1 and k%m==0
    return 1<<(k//m)


def earlier(w,j,m,P):
    return g.digits(w%(1<<j),m,P-1)


def adjusted(w,k,m,P,x,H):
    v=g.code(w%(1<<(k+1)),k+1)
    if v==1<<k:
        return [P]*m
    return [z*(1+(x-2*H)/(P-1)) for z in g.digits(v,m,P-1)]


def channel(words,extra,j,m,variable,P,fault,terminal):
    """Validation. Extra background sites are inactive throughout."""
    n=len(words)+extra
    denom=P if terminal else P-1
    marks=[(w>>j)&1 for w in words]
    assert sum(marks)==2
    out=[]
    for b in range(m):
        clean=F(extra*variable)
        for w,mark in zip(words,marks,strict=True):
            if terminal:
                x,H=terminal
                value=adjusted(w,j-1,m,P,x,H)[b]
            else:value=earlier(w,j,m,P)[b]
            c=F(value,denom)
            voltage=c if mark else variable*(1-c)
            assert 0<=voltage<=1
            clean+=voltage
        err=fault(j,b)
        assert abs(err)<=1
        out.append((clean+F(err,(2-variable)*P))/n)
    return out


def centered(y,x,z,p,variable):
    return (p*(y-1)+2*p*x+z)/2 if variable else p*y


def literal(receipts,x,k,m,variable):
    """Read the low bits, then fold the literal sums to deletion sums."""
    P=levels(k,m)
    a=k//m
    rho=F(P-1,2*P)
    remaining=x
    first=[]
    path=[]
    for j,row in enumerate(receipts,1):
        val=[]
        for b,y in enumerate(row):
            z=x*sum((1<<r)*(1 if h==0 else 2) for r in range(a) if (h:=b*a+r)<j)
            pair=centered(y,x,z,P-1,variable)
            val.append(g.greedy(pair,x,rho,a+1))
        opener=val[0][0]
        hit=min(remaining,opener)
        removed=g.dot([min(u,opener) for u in first])
        full=sum(g.dot(d)*(P**i) for i,d in enumerate(val))
        path.append(F(full-opener,2)+(1<<(j-1))*hit-removed)
        first.append(hit)
        remaining-=hit
    return first,remaining,path


def terminal(obs,x,m,variable,prior):
    first,H,_=prior
    k=len(first)
    P=levels(k,m)
    a=k//m
    result=[]
    for i,y in enumerate(obs):
        # Adjusted sum of this digit across all prior records, scaled by x.
        old=g.dot([2*x-v for v in first[i*a:(i+1)*a]])
        total=P*H+old*(1+(x-2*H)/(P-1))
        result.append(centered(y,x,total,P,variable))
    return result


def backwards(flags,path,u):
    """Scaled ordinary deletion bits. The special flag is zero initially."""
    flags.append(0)
    for j in range(len(path),0,-1):
        marked=flags[j-1]
        keep=flags[:j-1]+[flags[-1]]
        exchange=g.greedy(path[j-1]-g.dot(keep),u,F(0),j)
        flags=[min(u-marked,b)+min(marked,c) for b,c in zip(keep,exchange,strict=True)]
    return flags[0]


def score(w,x,m,prior,current):
    first,H,path=prior
    k=len(first)
    P=levels(k,m)
    a=k//m
    u=x*x/(P-1)
    if not (w>>(k+1))&1:
        immediate=g.from_sums(w%(1<<(k+1)),k,path,x,[F(0)]*k)
        return immediate*x/(P-1)
    own=adjusted(w,k,m,P,x,H)
    partner=[z-x*v for z,v in zip(current,own,strict=True)]
    is_special=g.clipped(partner[0]-(P-F(1,2))*x+u,u)
    flags=[]
    for y in partner:
        dots=[g.clipped(x/2+u-abs(y-d*(x+u)),u) for d in range(P)]
        flags.extend(sum(v for d,v in enumerate(dots) if d>>j&1) for j in range(a))
    moved=backwards(flags,[v*x/(P-1) for v in path],u)
    switch=H*x/(P-1)
    return 2*(min(switch,is_special)+min(u-switch,moved))-u


def simulate(words,k,m,variable,fault,extra=0):
    """Truth and receipt checks are external to all decisions."""
    assert variable in (0,1) and extra>=0 and sum(v&1 for v in words)==1
    x=F(1,len(words)+extra)
    P=levels(k,m)
    old=[channel(words,extra,j,m,variable,P,fault,None) for j in range(1,k+1)]
    prior=literal(old,x,k,m,variable)
    first,H,path=prior
    for j,s in enumerate(path,1):
        assert s==x*sum(g.code(w%(1<<j),j) for w in words if w>>j&1)
    assert sum(first)+H==x
    assert H==x*int(any(w%(1<<(k+1))==1 for w in words))
    y=channel(words,extra,k+1,m,variable,P,fault,(x,H))
    current=terminal(y,x,m,variable,prior)
    for active,origin in enumerate(current):
        exact=sum(adjusted(w,k,m,P,x,H)[active] for w in words if w>>(k+1)&1)
        assert abs(origin-exact*x)<=x/2
    out=[score(w,x,m,prior,current) for w in words]
    assert all(isinstance(v,F) for v in out)
    if extra:
        assert score(0,x,m,prior,current)==-x*x/(P-1)
    return out
