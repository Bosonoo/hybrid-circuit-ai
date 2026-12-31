"""TILTSTAIR. Product-law examples with outward bounds using only integers.

A shape h has h[j] costs j/D with D=len(h)-1. Passing cost is STRICTLY
less than one. All event counts, derivative signs and endpoint roundings
are integer decisions. Intersecting intervals alone never establish ties.
"""
from functools import lru_cache
from itertools import combinations_with_replacement
from math import comb
from typing import NamedTuple

BITS = 112
Q = 1 << BITS
SCALE = 10**10


class Band(NamedTuple):
    low: int
    high: int


def up(n, d):
    return (n+d-1)//d


def grid(n, d, reverse=False):
    """Ordered multiplicities. Reverse generates sorted samples instead."""
    assert n > 0 and d > 0
    if reverse:
        z = (tuple(p.count(v) for v in range(d+1))
             for p in combinations_with_replacement(range(d, -1, -1), n))
        yield from sorted(z)
        return

    def visit(j, left):
        if not j:
            yield (left,)
            return
        for here in range(left, -1, -1):
            for tail in visit(j-1, left-here):
                yield (here, *tail)
    yield from visit(d, n)


def ways(h):
    """Truncate a product at degree d-1. Tied terms at d are not counted."""
    d = len(h)-1
    s = [1 << h[0]] + [0]*(d-1)
    for k in range(1, d):
        for _ in range(h[k]):
            for j in range(d-1, k-1, -1):
                s[j] += s[j-k]
    return sum(s)


def choose_ways(h):
    """Independent count via multiplicities of the nonzero costs."""
    def part(k, budget):
        if k == 1:
            return sum(comb(h[1], i) for i in range(min(budget, h[1])+1))
        return sum(comb(h[k], i)*part(k-1, budget-i*k)
                   for i in range(min(budget//k, h[k])+1))
    d = len(h)-1
    return (1 << h[0])*part(d-1, d-1)


def residual(z, d, terms):
    """Sign of sum k h_k y^k/(1+y^k) - d at y=z/Q, denominators cleared."""
    if d == 2:
        # h1*y + (h1+2*h2)*y^3 + 2*h2*y^2 - 2*(1+y)*(1+y^2)
        a, b = terms
        return (((a+2*b-2)*z+(2*b-2)*Q)*z+(a-2)*Q**2)*z-2*Q**3
    top, den = -d, 1
    for k, mult in terms:
        v = z**k
        w = v+(1 << (BITS*k))
        top, den = top*w+den*(k*mult)*v, den*w
    return top


def stationary(h, reverse=False):
    d = len(h)-1
    if sum(i*x for i, x in enumerate(h)) <= 2*d:
        return Band(Q, Q)
    terms = h[1:] if d == 2 else tuple((j, h[j]) for j in range(1, d+1) if h[j])
    if reverse and d > 2:
        terms = terms[::-1]
    left, right = 0, Q
    while right > left+1:
        z = (left+right)//2
        r = residual(z, d, terms)
        if r == 0:
            return Band(z, z)
        if r < 0:
            left = z
        else:
            right = z
    assert (0 < left and residual(left, d, terms) < 0 and residual(right, d, terms) > 0)
    return Band(left, right)


def scaled_power(z, exponent, upper):
    """Return an outward integer approximation to Q*(z/Q)**exponent."""
    r = Q
    adj = Q-1 if upper else 0
    while exponent:
        if exponent & 1:
            r = (r*z+adj) >> BITS
        exponent >>= 1
        if exponent:
            z = (z*z+adj) >> BITS
    return r


def objective(h, yl, yu):
    """Enclose both numerator and reciprocal denominator on the whole box."""
    assert 0 < yl <= yu <= Q
    d = len(h)-1
    low = high = Q << h[0]
    for j, count in enumerate(h[1:], 1):
        if not count:
            continue
        l = Q+(yl**j >> (BITS*(j-1)))
        u = Q+up(yu**j, 1 << (BITS*(j-1)))
        low = low*scaled_power(l, count, False) >> BITS
        high = up(high*scaled_power(u, count, True), Q)
    factor = 1 << (BITS*d)
    return Band(low*factor//yu**d, up(high*factor, yl**d))


def answer(h, reverse=False):
    return objective(h, *stationary(h, reverse))


def decimal(a):
    return Band(a.low*SCALE//Q, up(a.high*SCALE, Q))


def pattern(n, m, b, d=2):
    assert 0 <= b <= m.bit_length()-1 and d >= 2 and d%2 == 0 and n >= b
    a = min(n-b, (m >> b)-1)
    s = [0]*(d+1)
    s[0], s[d//2], s[d] = b, a, n-b-a
    return tuple(s)


def face(n, m):
    r = m.bit_length()-1
    d = n-r
    assert d >= 3
    p = (Q << r)*d**d
    a = (d-1)**(d-1)
    return Band(p//a, up(p, a))


def compare(u, v):
    return 1 if u.low > v.high else -1 if u.high < v.low else 0


@lru_cache(maxsize=1024)
def candidates(n, m, reverse=False):
    r = m.bit_length()-1
    assert n >= r+5
    values = [None]*(r+1)
    for b in reversed(range(r+1)) if reverse else range(r+1):
        h = pattern(n, m, b)
        values[b] = answer(h, reverse)
    if n <= 7000:
        f = face(n, m)
        assert compare(f, values[r]) == 0
        values[r] = f
    peak = Band(max(v.low for v in values), max(v.high for v in values))
    ix = tuple(i for i, u in enumerate(values) if u.high >= peak.low)
    return peak, ix, tuple(values)
