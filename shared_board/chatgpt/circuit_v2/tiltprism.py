"""TILTPRISM. Letter costs on a uniform grid and exact comparison at box caps.

A site is a tuple of multiplicities of costs 0,1/D,...,1. Each tuple has
positive first entry and sum q. Histograms range over site types, not costs.
All optimizer decisions use integer signs and positive rational endpoints.
"""
from bisect import bisect_right
from collections import defaultdict
from itertools import combinations_with_replacement
from math import prod
from typing import NamedTuple

BITS = 72
P = 1 << BITS
METER = 10**10


class Interval(NamedTuple):
    low: int
    high: int


def order(it, reverse):
    return list(reversed(it)) if reverse else list(it)


def parts(n, size, reverse=False):
    """Compositions into size nonnegative parts, in lexicographic order."""
    if reverse:
        # Ascending multisets give descending lex order on multiplicities.
        for p in combinations_with_replacement(range(size), n):
            yield tuple(p.count(t) for t in range(size))
        return
    def rec(left, width):
        if width == 1:
            yield (left,)
            return
        for x in range(left+1):
            for v in rec(left-x, width-1):
                yield (x, *v)
    yield from rec(n, size)


def site_types(q, d):
    return [(v[0]+1, *v[1:]) for v in parts(q-1, d+1)]


def log_floor(m, q):
    assert m > 0
    i = 0
    while m >= q:
        i += 1
        m //= q
    return i


def strict(sites):
    d = len(sites[0])-1
    coeff = [1]+[0]*(d-1)
    for b in sites:
        coeff = [sum(b[j]*coeff[k-j] for j in range(k+1)) for k in range(d)]
    return sum(coeff)


def strict2(sites):
    """Separate calculation by size of the support of nonzero choices."""
    d = len(sites[0])-1
    empty = prod(b[0] for b in sites)
    ways = empty
    if d == 1:
        return ways
    for i, b in enumerate(sites):
        ways += (empty//b[0])*sum(b[1:d])
        if d == 3:
            ways += (empty//b[0])*b[1]*sum((empty//c[0])*c[1] for c in sites[:i])//empty
    assert 2 <= d <= 3
    return ways


def side(y, terms, d):
    """Sign of the total expected integer cost minus d at the ratio y/P."""
    u, v = -d, 1
    if d == 1:
        for a, b, _, _, h in terms:
            r = b*y
            w = a*P+r
            u, v = u*w+v*h*r, v*w
    elif d == 2:
        y2 = y*y
        for a,b,c,_,h in terms:
            r, s = b*(y << BITS), c*y2
            w = (a << (2*BITS))+r+s
            u, v = u*w+v*h*(r+2*s), v*w
    else:
        assert d == 3
        y2, y3 = y*y, y*y*y
        for a,b,c,e,h in terms:
            r, s, t = b*(y << (2*BITS)), c*(y2 << BITS), e*y3
            w = (a << (3*BITS))+r+s+t
            u, v = u*w+v*h*(r+2*s+3*t), v*w
    return u


def terms(types, hist, reverse=False):
    d = len(types[0])-1
    return tuple(order([(*v, *([0]*(3-d)), m) for m, v in zip(hist, types)
                        if m and any(v[1:])], reverse))


def stationary(types, hist, reverse=False):
    d = len(types[0])-1
    atoms = terms(types, hist, reverse)
    if side(P, atoms, d) <= 0:
        return Interval(P, P)
    l, r = 0, P
    while r > l+1:
        y = (l+r)//2
        test = side(y, atoms, d)
        if test == 0:
            return Interval(y, y)
        if test < 0:
            l = y
        else:
            r = y
    assert 0 < l and side(l, atoms, d) < 0 and side(r, atoms, d) > 0
    return Interval(l, r)


def band(types, hist, l, r):
    """Enclose objective on [l/P,r/P] by separate monotonicities."""
    d = len(types[0])-1
    assert 0 < l <= r <= P and len(types) == len(hist)
    def numerator(z):
        powers = [z**j << (BITS*(d-j)) for j in range(d+1)]
        return prod(sum(i*j for i, j in zip(powers, b))**m
                    for b, m in zip(types, hist) if m)
    den = 1 << (BITS*d*(sum(hist)-1))
    return Interval(numerator(l)*P//(r**d*den), -(-numerator(r)*P//(l**d*den)))


def score(types, hist, reverse=False):
    return band(types, hist, *stationary(types, hist, reverse))


def compare(v, u):
    if v.low > u.high:
        return "above"
    if v.high < u.low:
        return "below"
    if v.low == v.high == u.low == u.high:
        return "tie"
    return "overlap"


def normalized(band, q, r):
    den = q**r*P
    return Interval(band.low*METER//den, -(-band.high*METER//den))


def box_of(types, hist):
    b = [0]*sum(types[0])
    for v, m in zip(types, hist):
        if m and any(v[1:-1]):
            return None
        b[v[0]-1] += m
    return tuple(b)


def volume(hist):
    return prod((i+1)**m for i, m in enumerate(hist))


def compress(hist):
    assert len(hist) >= 4 and hist[1] >= 2
    b = list(hist)
    b[1] -= 2
    b[0] += 1
    b[3] += 1
    return tuple(b)


class Top(NamedTuple):
    interval: Interval
    shapes: tuple


def best(scores):
    r = max(z.high for z, h in scores)
    l = max(z.low for z, h in scores)
    shapes = tuple(sorted(h for z, h in scores if z.high >= l))
    return Top(Interval(l, r), shapes)


def combine(prev, now):
    if prev is None or now.interval.low > prev.interval.high:
        return now
    if prev.interval.low > now.interval.high:
        return prev
    # Only retain active shapes. Callers resolve band overlaps by rescore.
    return None


class Boxes:
    """Exact-size and at-most-cap envelopes for the full list at d>=3."""
    def __init__(self, q, n, reverse=False, tick=lambda: None):
        assert q >= 3 and n >= 3
        # Include B with floor(log_q B) <= n-3.
        limit = q**(n-2)
        types = site_types(q, 1)
        scores = {}
        groups = defaultdict(list)
        calls = 0
        for h in parts(n, q, reverse):
            calls += 1
            if calls % 1024 == 0:
                tick()
            m = volume(h)
            if m >= limit:
                continue
            assert h not in scores
            value = score(types, h, reverse)
            scores[h] = value
            groups[m].append((value, h))
        self.visited = calls
        self.sizes = sorted(groups)
        self.equal = {}
        self.allowed = {}
        self.ranks = {}
        self.index = scores
        self.indeterminate = []
        self.compression = defaultdict(lambda: defaultdict(int))
        prev = None
        # Both passes form a lower-to-higher running envelope on the
        # ordered cap set. Candidate generation and queries are reversed.
        for m in self.sizes:
            same = groups[m]
            target = best(same)
            self.equal[m] = target
            self.ranks[m] = len(same)
            here = combine(prev, target)
            if here is None:
                here = best([(scores[h], h) for h in prev.shapes+target.shapes])
            self.allowed[m] = prev = here
            if q >= 4:
                for value, h in same:
                    if h[1] >= 2:
                        v = compress(h)
                        assert volume(v) == m
                        outcome = compare(scores[v], value)
                        self.compression[m][outcome] += 1
                        if outcome != "above":
                            self.indeterminate.append((m, h, v, outcome))

    def at(self, m):
        i = bisect_right(self.sizes, m)-1
        assert i >= 0
        return self.allowed[self.sizes[i]]


def extended():
    result = defaultdict(set)
    for d in (4, 8, 16, 32, 64, 128, 256):
        for r in (2, 8, 32, 64, 128):
            z = 3**r
            result[d+r].update((8+j)*z//8 for j in range(16))
            result[d+r].add(3*z-1)
    return {n: sorted(v) for n, v in result.items()}
