"""Exact finite checks for TILTCUT. All cut bounds use rational inequalities.

A score spectrum is a tuple of (integer score, positive multiplicity) pairs.
Costs that differ by a translation have the same cut ratios. We keep the
actual spectra to count all distinct score polynomials in the stated grids.
"""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, product
from math import comb

UNIT = 10**6


def graph():
    """Label edges of K4 in lexicographic order, before assigning weights."""
    edges = tuple(combinations(range(4), 2))
    # Exactly three edges in a simple graph on four vertices. A spanning
    # tree is equivalent to covering all four vertices in this special case.
    trees = tuple(t for t in combinations(range(6), 3)
                  if len({v for j in t for v in edges[j]}) == 4)
    assert len(trees) == 16
    return trees


def cases():
    for d in range(2, 9):
        yield 'cube', d, 0
        for k in range(1, d):
            yield 'slice', d, k
    yield 'tree', 6, 3


def inputs(mode, d, k, reverse=False):
    if mode == 'tree':
        cases = [a for a in product(range(5), repeat=d) if min(a)==0<max(a)]
        family = graph()
        assert d == 6 and k == 3 and len(cases) == 5**6-4**6-1
    else:
        cases = [(0,)+tail for tail in combinations_with_replacement(range(5), d-1)
                 if tail[-1] > 0]
        assert len(cases) == comb(d+3, 4)-1
        family = tuple(combinations(range(d), k)) if mode == 'slice' else None
    if reverse and family is not None:
        family = family[::-1]
    for cost in (cases[::-1] if reverse else cases):
        if mode == 'cube':
            poly = Counter({0:1})
            for w in cost:
                # Include and exclude, preserving multiplicity at zero.
                poly.update({m+w:c for m,c in poly.items()})
        else:
            poly = Counter(sum(cost[i] for i in row) for row in family)
        assert sum(poly.values()) == (2**d if family is None else len(family))
        yield cost, tuple(sorted(poly.items()))


def signed_derivative(spec, cut, arg, scale):
    """Sign of dZ/db at exp(b)=arg/scale, clearing a positive denominator."""
    a, z = spec[0][0], spec[-1][0]
    return sum(n*(j-cut)*arg**(j-a)*scale**(z-j) for j,n in spec)


def cost_parts(spec, cut, arg, scale):
    """Each sign of the exponent has its own monotonicity in exp(b)."""
    a, z = spec[0][0], spec[-1][0]
    left = sum(n*arg**(j-a)*scale**(cut-j) for j,n in spec if j < cut)
    right = sum(n*arg**(j-cut)*scale**(z-j) for j,n in spec if j >= cut)
    return Fraction(left, arg**(cut-a)), Fraction(right, scale**(z-cut))


@lru_cache(maxsize=8192)
def interval(spec, cut, precision=39):
    """Infimum exponential bound divided by actual tail strictly above cut.

    Uses an exact dyadic bracket for the derivative root, or the endpoint.
    The infimum here is the limit for thresholds decreasing to cut from above.
    """
    below = sum(n for j,n in spec if j<=cut)
    above = sum(n for j,n in spec if j>cut)
    assert above > 0 and below > 0
    if signed_derivative(spec, cut, 1, 1) >= 0:
        return (Fraction(above+below, above),)*2
    lo = unit = 1 << precision
    hi = lo*2
    while signed_derivative(spec, cut, hi, unit)<0:
        lo,hi=hi,2*hi
    while hi-lo>1:
        mid=(lo+hi)//2
        if signed_derivative(spec, cut, mid, unit)<0:
            lo=mid
        else:
            hi=mid
    assert signed_derivative(spec,cut,lo,unit)<0<=signed_derivative(spec,cut,hi,unit)
    low_l, low_r = cost_parts(spec, cut, lo, unit)
    high_l, high_r = cost_parts(spec, cut, hi, unit)
    lower = (high_l + low_r)/above
    upper = min(high_l+high_r,low_l+low_r)/above
    assert 1<=lower<=upper
    return lower,upper


def ppm(lo, hi):
    return int(lo*UNIT), -(-hi.numerator*UNIT//hi.denominator)


def spectrum_check(mode, d, k, reverse):
    degree = d if mode=='cube' else k*(d-k)
    weights = Counter()
    first = {}
    for cost,spec in inputs(mode, d, k, reverse):
        weights[spec]+=1
        first[spec]=min(cost,first.get(spec,cost))
    best = None
    worst_upper=cuts=unique=0
    for spec,times in weights.items():
        for cut,_ in (spec[:-1][::-1] if reverse else spec[:-1]):
            cuts+=times
            unique+=1
            a,b=interval(spec, cut)
            assert a>=1 and b<=4*degree, (mode,d,k,spec,cut,a,b)
            candidate=(a,first[spec],cut,b)
            if best is None or best<candidate:
                best=candidate
            worst_upper=max(worst_upper,b)
    lo,choice,cut,hi=best
    lo_ppm,hi_ppm=ppm(lo,worst_upper)
    assert hi_ppm-lo_ppm<=2
    return dict(family=mode,d=d,k=k,degree_bound=degree,assignments=sum(weights.values()),
                polynomials=len(weights),cuts=cuts,distinct_cuts=unique,
                max_lo_ppm=lo_ppm,max_hi_ppm=hi_ppm,weights=''.join(map(str,choice)),
                after=cut,witness_hi_ppm=ppm(lo,hi)[1])


def shell(mode, d, k):
    """Score = negative distance (one exchange counts as one step)."""
    if mode == 'cube':
        return tuple((-j,comb(d,j)) for j in range(d,-1,-1))
    assert mode == 'slice'
    return tuple((-j,comb(k,j)*comb(d-k,j)) for j in range(min(k,d-k),-1,-1))


def one_vertex(mode,d,k):
    spec=shell(mode,d,k)
    D=d if mode=='cube' else k*(d-k)
    assert spec[-2:]==((-1,D),(0,1))
    # Independent bracket using the descending variable z=exp(-b).
    # Objective 1/z + D + sum_{h>=2} c_h z^(h-1). Differentiate after
    # multiplying the derivative by z^2. Keep exact signs at endpoints.
    coeff=[c for j,c in spec[::-1]]
    def deriv(a,b):
        return sum((i-1)*c*a**i*b**(len(coeff)-1-i) for i,c in enumerate(coeff))
    if deriv(1,1)<=0:
        low=high=Fraction(sum(coeff))
    else:
        unit = 1<<62
        left,right=0,unit
        while right-left>1:
            middle=(left+right)//2
            if deriv(middle,unit)<0:
                left=middle
            else:
                right=middle
        assert 0<left<right and deriv(left,unit)<0<=deriv(right,unit)
        low,hi=Fraction(left,unit),Fraction(right,unit)
        fixed=sum(c*low**(i-1) for i,c in enumerate(coeff) if i)
        low,high=fixed+1/hi,fixed+1/low
    x,y=interval(spec,-1,48)
    assert max(low,x,D)<=min(high,y,4*D)
    assert D<=low<=high<=4*D and D<=x<=y<=4*D
    a,b=ppm(max(x,low),min(y,high))
    assert b-a<=2
    return dict(family=mode,d=d,k=k,degree=D,states=sum(coeff),
                lo_ppm=a,hi_ppm=b,ratio_D_lo_ppm=a//D,ratio_D_hi_ppm=-(-b//D))
