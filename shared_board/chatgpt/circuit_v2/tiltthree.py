"""TILTTHREE. Integer certificates for face, half and third cost families.

Histograms of length seven represent costs 0,1/6,...,1. The cap is on
the number of subsets strictly below one. Outward bounds use units 2^-112.
"""
import sys
from functools import lru_cache
from math import comb, isqrt, gcd
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tiltstair as s


def order(it, reverse):
    return list(reversed(it)) if reverse else list(it)


def size3(l):
    return 1+l+comb(l, 2)


def family(k, n, m, b, drop=False):
    """Construct a histogram, including the free bits. No large polynomials."""
    h = n-b
    q = m >> b
    assert h > 0 and q >= 1 and 0 <= b
    if k == 1:
        return (b, 0, 0, 0, 0, 0, h)
    if k == 2:
        a = min(h, q-1)
        return (b, 0, 0, a, 0, 0, h-a)
    assert k == 3
    a = min(h, (isqrt(8*q-7)-1)//2)
    assert size3(a) <= q and (a == h or size3(a+1) > q)
    z = 0 if drop else min(h-a, q-size3(a))
    return (b, 0, a, 0, z, 0, h-a-z)


def vertices(h, reverse=False):
    for l in order(range(h+1), reverse):
        for c in order(range(h-l+1), reverse):
            for z in order(range(h-l-c+1), reverse):
                yield (0, 0, l, c, z, 0, h-l-c-z)


def vertex_ways(v):
    b, i, l, c, z, j, f = v
    assert i == j == 0 and min(v) >= 0
    positive = size3(l)+(l+1)*c+z
    # Delete the failures from the list of all sets of size at most 2.
    n = l+c+z+f
    negative = (size3(n)-f-f*(n-f)-comb(f, 2)
                -z*(l+c)-comb(z, 2)-comb(c, 2))
    assert positive == negative
    return positive << b


@lru_cache(maxsize=16384)
def core(costs, reverse):
    # Coarsen the grid by an exact common divisor. With just unit
    # weights keep the half grid to use the cubic derivative kernel.
    div = gcd(6, *(i for i, m in enumerate(costs, 1) if m))
    if div == 6:
        div = 3
    return s.answer((0, *costs[div-1::div]), reverse)


def score(hist, reverse=False):
    b = hist[0]
    left, right = core(hist[1:], reverse)
    return s.Band(left << b, right << b)


def report(v, r):
    scale = s.Q << r
    return s.Band(v.low*s.SCALE//scale, s.up(v.high*s.SCALE, scale))


def peak(values):
    return s.Band(max(v.low for v in values), max(v.high for v in values))


class Winner(NamedTuple):
    value: s.Band
    labels: tuple
    patterns: tuple
    total: int
    unique: int
    ambiguous: tuple


@lru_cache(maxsize=4096)
def candidates(n, m, reverse=False, drop=False, count=3):
    r = m.bit_length()-1
    assert n >= r+1 and count in (2, 3)
    which = [(1, r)]+[(k, b) for k in range(2, count+1) for b in range(r+1)]
    labels, value = {}, {}
    for k, b in order(which, reverse):
        v = family(k, n, m, b, drop)
        assert sum(v) == n and vertex_ways(v) <= m
        labels.setdefault(v, []).append((k, b))
        if v not in value:
            value[v] = score(v, reverse)
    best = peak(value.values())
    winners = sorted(v for v in value if value[v].high >= best.low)
    keys = sorted(q for v in winners for q in labels[v])
    # Also report overlaps between distinct nonwinning shapes.
    by_band = sorted((a.low, a.high, h) for h, a in value.items())
    pairs = []
    for i, (lo, hi, h) in enumerate(by_band):
        j = i+1
        while j < len(by_band) and by_band[j][0] <= hi:
            pairs.append((h, by_band[j][2]))
            j += 1
    return Winner(best, tuple(keys), tuple(winners), len(which), len(value), tuple(sorted(pairs)))


def status(v, band, best):
    sign = s.compare(band, best.value)
    if sign:
        return "above" if sign == 1 else "below"
    if len(best.patterns) == 1 and v == best.patterns[0]:
        return "identity"
    return "overlap"


def compare_best(a, b):
    sign = s.compare(a.value, b.value)
    if sign:
        return "above" if sign == 1 else "below"
    if len(a.patterns) == len(b.patterns) == 1 and a.patterns == b.patterns:
        return "identity"
    return "overlap"


def special():
    pairs = {}
    for j in range(3, 18):
        x = 2 << (2*j)
        d = isqrt(x)
        d += int(4*x > (2*d+1)**2)
        for shift in (0, 24):
            m = ((1 << (2*j))-1) << shift
            pairs[d+m.bit_length()-1, m] = (j, shift)
    return pairs


def design():
    pairs = set(special())
    for d in [5,6,7,8,10,12,16,24,32,48,64,96,128,192,256,384,512]:
        for r in [*range(1, 19),24,32,64,120]:
            for j in range(9):
                m = ((8+j) << r)//8-int(j == 8)
                assert m.bit_length()-1 == r
                pairs.add((d+r, m))
    return sorted(pairs)
