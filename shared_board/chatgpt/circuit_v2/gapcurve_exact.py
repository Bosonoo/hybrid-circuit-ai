"""Closed forms and exact constructions for one and two positions.

No data or models. Use one target and K rivals at the first position.
In the two-position example there is also a (padded) second ternary site.
"""
from fractions import Fraction as F
from itertools import product,combinations_with_replacement
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sourcehull as sh


def cap(s, t):
    """Inverse static price at equality for a symmetric s-coordinate construction."""
    t = F(t)
    return max(t/s,t-(1-t)/s)


def score(t, m):
    t,m = F(t),F(m)
    return t/(1+t)-m/(1+m)


def frontier(n,k,mu,t):
    """Sharp inverse static price at one position. k counts shared rivals."""
    mu,t = F(mu),F(t)
    assert 0 < mu <= t <= 1 and n>=1 and k>=0
    return max(mu,min(cap(s,t) for s in range(1,max(1,min(n,k))+1)))


def optimum(n,k,mu):
    assert 0 < mu <= 1 and n>=1 and k>=0
    mu = F(mu)
    options = []
    for s in range(1,max(1,min(n,k))+1):
        t = max(F(1,s),(1+s*mu)/(1+s))
        m = max(mu,cap(s,t))
        options.append((score(t,m),t,m,s))
    return max(options)


def make(n,old,active,rivals,mu,t):
    """Construct the sharp bank. Rival indices are zero-based."""
    mu,t = F(mu),F(t)
    assert active and old|active <= set(range(rivals)) and 0<mu<=t<=1
    shared = sorted(old & active)
    k = len(shared)
    m = frontier(n,k,mu,t)
    s = min(range(1,max(1,min(n,k))+1),key=lambda j:cap(j,t))
    used = shared[:s]
    mass = F(0) if s==1 else (t-m)*s/(s-1)
    assert 0<=mass<=t and t+(s-1)*mass<=1
    points = [tuple(t-mass*int(c in used and c!=i) for c in range(rivals))
              for i in (used or [None])]
    points.extend([points[0]]*(n-len(points)))
    return tuple(points)


def two(t):
    t=F(t)
    if t<=F(1,5):
        return t/2
    if t<=F(1,2):
        return 4*t*t/(1+3*t)
    return (6*t-1)/5


def pair_bank(t,mu):
    """Target AA. Old words AA BA CB and empty. New words BB CB."""
    t,mu = F(t),F(mu)
    assert 0<mu<=t<=1
    m = two(t)
    if t<=F(1,5):
        first=(2*t,t,2*t)
    else:
        first=(t+(1-t)/4,(1-t)/4,(1-t)/2)
    second=(t,min(t,1-t),F(0))
    if mu>m:
        k = (mu-m)/(t-m)
        def lift(v):
            return tuple((1-k)*x+k*y for x,y in zip(v,(t,0,0)))
        first,second=map(lift,(first,second))
    assert min(first+second)>=0 and max(sum(first),sum(second))<=1
    return tuple((x-a,x-b,x+a-b,x+a) for x,a,b in (first,second))


def measured(points,harms):
    H = tuple(map(max,zip(*harms)))
    gap = sh.price(points,(1,)*len(H))[0]
    if gap is None:
        return None
    static = sh.price(points,H)[0]
    adaptive = max(sh.price(points,h)[0] for h in harms)
    assert gap >= static >= adaptive >= 1
    return 1/gap,1/static,1/adaptive


def one_grid():
    """All unordered three-row banks over the four symbols in thirds.

    Include empty mass and repeated rows. Every nonempty rival dictionary
    is tested on every strictly readable member.
    """
    atoms = [(1,0,0),(0,1,0),(0,0,1)]
    sets = [[i for i in range(3) if (j>>i)&1] for j in range(1,8)]
    columns = []
    for x,a,b,c in product(range(4),repeat=4):
        if x+a+b+c<=3:
            columns.append(tuple(F(x-z,3) for z in (a,b,c)))
    total = valid = at_cap = touches = 0
    best = F(0)
    for points in combinations_with_replacement(columns,3):
        total += 1
        inverse = sh.price(points,(1,1,1))[0]
        if inverse is None:
            continue
        valid += 1
        m=1/inverse
        v = {tuple(int(k in u) for k in range(3)):None for u in sets}
        for H in v:
            v[H]=sh.price(points,H)[0]
        for H,price in v.items():
            t=1/max(v[atoms[i]] for i,x in enumerate(H) if x)
            actual=score(t,1/price)
            k=sum(H)
            bound=optimum(3,k,m)[0]
            assert 1/price>=frontier(3,k,m,t)
            assert 0 <= actual <= bound <= F(3,20)
            best=max(best,actual)
            touches += actual==bound
            at_cap += actual == F(3,20)
    assert best == F(3,20)
    return dict(rows=len(columns),total=total,valid=valid,decisions=7*valid,
                equal=touches,maximum=best,at_cap=at_cap)


if __name__=="__main__":
    print(one_grid())
