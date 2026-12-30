"""SHOALWIRE. Uniform bounds on priority scoring with arbitrary public flag laws.

Pair draws are independent of the flags and independent uniform without
replacement within each date. All calculations are exact rational operations.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations
from math import comb, factorial, prod, perm
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import wakewire as w


def calendars(k):
    """Full unlabelled edge lists with time-labelled incidences, no chosen origin."""
    assert k>=1
    found={()}
    for t in range(1,k+1):
        out=set()
        for x in found:
            y=(*x,(),())
            for i,j in combinations(range(len(y)),2):
                z=tuple(sorted(((*c,t) if q==i or q==j else c)
                               for q,c in enumerate(y) if c or q in (i,j)))
                out.add(z)
        found=out
    return sorted(found)


def orders(k,cols):
    """Multiplicity after orienting each pair, before embedding the sites."""
    q=prod(factorial(j) for j in Counter(cols).values())
    a,b=divmod(1<<k,q)
    assert a>=1 and b==0
    return a


def component(cols):
    """Dates in the connected component of the first exchange."""
    s={1}
    while True:
        old=len(s)
        for c in cols:
            if any(i in s for i in c):s.update(c)
        if len(s)==old:break
    size=sum(any(i in s for i in c) for c in cols)
    return len(s),size


def marked_probability(n,t,d):
    """Probability of an individual oriented partition with d identifications."""
    return F(perm(n,2*t-d),(n*(n-1))**t)


def expected_returns(n,k):
    return 1+(n-1)*(1-F(2,n-1))**k-n*(1-F(2,n))**k


def floor_case(k):
    return F(2*k*(k-1))


def accounting(n,t,k,selected,terminal=False):
    """For a schedule with k real dates. Bounds concern E[S] for k>=1.
    The upper bound uses the choice extracted from the policy.
    The lower bound uses the explicit schedule-compatible priority rule.
    """
    assert t>=2 and 1<=k<=t and n>=3*t*t
    c=w.third(k,selected,terminal)
    e=floor_case(k)
    whole=e-c
    p0,p1,p2=(marked_probability(n,t,d) for d in (0,1,2))
    assert 0<=whole<=10*t*t and abs(c)<=8*t*t
    assert p0>=p2*whole and 4*p1>=p2*whole
    lo=2+F(c,n**2)-144*F(t**4,n**3)
    hi=2+F(c,n**2)+21*F(t**4,n**3)
    ex=expected_returns(n,k)
    assert ex<=e/(n*(n-1))
    upper=2+ex-whole*p2
    edge=(2*(k-1)+48*comb(k-1,2))*2*k*k
    rare=F(edge,(n-1)**3)
    pk=marked_probability(n,k,2) if k>=2 else 0
    lower=2+pk*c-2*rare
    for probability in (p2,pk) if k>=2 else (p2,):
        assert abs(probability*n*n-1)<=F(2*t*t,n)
    assert lo<=lower<=upper<=hi
    return lower,upper,c,rare


def all_prob(n,k,totals):
    """Exact wins averaged over all (n(n-1))^k oriented labelled pair histories."""
    weight=lambda row:sum(count*perm(n,2*k-d) for d,count in row.items())
    den=(n*(n-1))**k
    assert weight(totals['weight'])==den
    assert F(weight(totals['fixed']),den)==expected_returns(n,k)
    assert F(weight(totals['moved']),den)==n*(1-(1-F(2,n))**k)
    return {key:F(weight(mass),den) for key,mass in totals.items()}


def count(k,reverse=False):
    cases=calendars(k)
    picks=[(False,0),*((False,j) for j in range(2,k+1)),(True,k if k>=2 else 0)]
    totals={key:Counter() for key in ('weight','moved','bad','fixed',*picks)}
    for cols in cases[::(-1 if reverse else 1)]:
        m=orders(k,cols)
        d=2*k-len(cols)
        totals['weight'][d]+=m
        totals['moved'][d]+=m*len(cols)
        edges,size=component(cols)
        special=(edges>=3 or (edges==2 and size==2))
        if special and d>=3:totals['bad'][d]+=m
        ret=None
        for terminal,b in picks[::(-1 if reverse else 1)]:
            hit,back=w.play(k,cols,b,terminal)
            assert 0<=hit<=2+back<=2+len(cols)
            if ret is None:ret=back
            assert ret==back
            if not special:assert hit>=2
            if d<2:assert hit==2
            totals[terminal,b][d]+=m*hit
        totals['fixed'][d]+=m*ret
    assert totals['weight'][2]==2*comb(k,2)+32*comb(k,3)+48*comb(k,4)
    for terminal,b in picks:
        assert totals[terminal,b][2]-2*totals['weight'][2]==w.third(k,b,terminal)
    return len(cases),picks,totals


def independent(chances):
    """Integrate over counts for independent, possibly nonidentical flags.
    Returns the penalty, all coefficient terms and the no-real-event mass.
    """
    assert chances and all(isinstance(q,F) and 0<=q<=1 for q in chances)
    t=len(chances)
    suffix=[(F(1),F(0))]
    for q in reversed(chances):
        u,v=suffix[-1]
        suffix.append(((1-q)*u,(1-q)*v+q*u))
    counts=[F(1)]
    regret=F()
    for i,q in enumerate(chances):
        u,v=suffix[t-i-1]
        a=16*(1-u)-12*v
        assert a>=0
        regret+=q*sum(p*min(a,(16*(l+1)-28)*u) for l,p in enumerate(counts) if l>=1)
        counts=[(1-q)*x+q*y for x,y in zip([*counts,0],[0,*counts],strict=True)]
    assert sum(counts)==1
    last=sum(p*w.third(k,k,True) for k,p in enumerate(counts))
    advance=sum(p*w.third(k,k) for k,p in enumerate(counts))
    return regret,last,advance,advance-regret,counts[0]


def arbitrary(law):
    """Exact recursion on a finite flag tree. Also return the per-date relaxation."""
    assert sum(law.values())==1 and all(isinstance(x,F) and x>=0 for x in law.values())
    lengths=set(len(x) for x in law)
    assert len(lengths)==1 and min(lengths)>0
    t=next(iter(lengths))
    info={}
    def solve(schedules,level,count,prefix):
        if not schedules:return F()
        if level==t:
            return sum(p*w.regret(count,0) for _,p in schedules)
        on=[]
        off=[]
        for flags,p in schedules:
            assert flags[level] in (0,1)
            (on if flags[level] else off).append((flags,p))
        left=solve(off,level+1,count,prefix+'0')
        right=solve(on,level+1,count+1,prefix+'1')
        if count>=1 and on:
            stop=sum(p*w.regret(sum(flags),count+1) for flags,p in on)
            a=sum(p*(4 if sum(flags)==count+2 else 16) for flags,p in on if sum(flags)>count+1)
            b=sum(p*w.regret(count+1,0) for flags,p in on if sum(flags)==count+1)
            info[prefix+'1']=(a,b,stop,right)
            right=min(right,stop)
        return left+right
    exact=solve(list(law.items()),0,0,'')
    relaxed=sum((min(a,b)for a,b,_,_ in info.values()),F())
    assert relaxed<=exact
    return exact,relaxed,info


def product_law(chances,rev=False):
    current={():F(1)}
    for q in chances:
        current={a+(c,):p*(q if c else 1-q)for a,p in current.items()
                 for c in ((1,0) if rev else (0,1)) if (q if c else 1-q)}
    return current
