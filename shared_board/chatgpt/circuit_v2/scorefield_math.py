"""SCOREFIELD. A certified angular interval via three-dimensional sectors.

Pure integer arithmetic except rational step lengths in a fallback. M is
the rival contrast matrix B B^T, a is B H and g is H^T H. No model input.
"""
from collections import namedtuple
from fractions import Fraction
from heapq import heappop, heappush
from itertools import combinations, product
from math import gcd


GRID = 10**13
STOP = 999
LIMIT = 2048
I = (0, 1, 2)
Node = namedtuple("Node", "v d u s a norm mask upper")


class Rank(Exception):
    """B is not full row rank."""


def dot(x, y):
    return sum(a*b for a, b in zip(x, y, strict=True))


def mul(matrix, v):
    i, j, k = v
    return tuple(a*i+b*j+c*k for a, b, c in matrix)


def primitive(x):
    n = gcd(*x)
    assert n
    return tuple(v//n for v in x)


def div(a, b):
    n, r = divmod(a, b)
    assert not r
    return n


def eliminate(m, a, which):
    """Compute columns of -M_{II}^{-1} A_I with one positive denominator.

    Leading pivots are leading principal determinants. A singular system
    must be treated separately. No rank tolerance.
    """
    if not which:
        return 1, []
    size = len(which)
    rows = [[m[i][j] for j in which] + [-v for v in a[i]] for i in which]
    before = 1
    for i, row in enumerate(rows):
        pivot = row[i]
        if pivot <= 0:
            raise Rank
        for r in rows[i+1:]:
            v = r[i]
            r[i+1:] = [div(pivot*r[j] - v*row[j], before) for j in range(i+1, size+3)]
        before = pivot
    x = [[0, 0, 0] for _ in which]
    for j in reversed(range(size)):
        for k in I:
            rhs = rows[j][size+k]*before
            rhs -= sum(rows[j][l]*x[l][k] for l in range(j+1, size))
            x[j][k] = div(rhs, rows[j][j])
    factor = gcd(before, *(z for w in x for z in w))
    return before//factor, [tuple(y//factor for y in w) for w in x]


def poles(g):
    """Eight closed octants. Scale coordinate rays for the integer search."""
    scale = [g[i][i].bit_length() for i in I]
    for signs in product((1, -1), repeat=3):
        yield tuple(tuple(signs[i] << ((max(scale)-scale[i])//2) if i == j else 0
                          for j in I) for i in I)


def quarters(v):
    """Mid-edge refinement. Each child stays in a common affine section."""
    a, b, c = v
    def add(i, j):
        return tuple(x+y for x, y in zip(i, j, strict=True))
    x, y, z = add(a, b), add(b, c), add(c, a)
    return ((add(a, a), x, z), (x, add(b, b), y), (z, y, add(c, c)), (x, y, z))


def bits(x):
    return sum(1 << i for i, v in enumerate(x) if v > 0)


def gram_pivot(m, a, use):
    """One active-set map x -> q, M q + A x in homogeneous coordinates."""
    n = len(m)
    support = [i for i in range(n) if (use >> i) & 1]
    den, rows = eliminate(m, a, support)
    u = [(0, 0, 0)]*n
    for k, row in zip(support, rows, strict=True):
        u[k] = row
    s = [tuple(den*a[i][l]+sum(m[i][j]*u[j][l] for j in support) for l in I)
         if not ((use >> i) & 1) else (0, 0, 0) for i in range(n)]
    return den, u, s


class Sector:
    def __init__(self, g, a, m):
        self.n = len(m)
        self.g, self.a, self.m = g, a, m
        assert self.n == len(a) and self.n and len(g) == 3
        for w in (m, g):
            assert all(len(row) == len(w) and all(w[j][i] == v for j, v in enumerate(row))
                       for i, row in enumerate(w))
        assert all(len(row) == 3 for row in a)
        eliminate(m, a, list(range(self.n)))
        eliminate(g, g, list(I))
        self.maps = {}
        self.points = {}
        self.fallbacks = 0

    def solve(self, active, v):
        if active not in self.maps:
            self.maps[active] = gram_pivot(self.m, self.a, active)
        d, x, z = self.maps[active]
        return d, mul(x, v), mul(z, v)

    def fallback(self, v):
        """Single-coordinate active-set method. Leave the outer solver bounded."""
        self.fallbacks += 1
        active = 0
        current = [Fraction(0)]*self.n
        for _ in range(4096):
            d, u, s = self.solve(active, v)
            if min(s) >= 0:
                assert min(u) >= 0
                return d, u, s
            enter = min(range(self.n), key=s.__getitem__)
            active |= 1 << enter
            while True:
                d, u, s = self.solve(active, v)
                trial = [Fraction(a, d) for a in u]
                bad = [i for i in range(self.n) if (active >> i) & 1 and u[i] <= 0]
                if not bad:
                    current = trial
                    break
                t = min(current[i]/(current[i]-trial[i]) for i in bad if current[i] > trial[i])
                assert 0 <= t <= 1
                current = [x+t*(y-x) for x, y in zip(current, trial, strict=True)]
                assert min(current) >= 0 and active != bits(current)
                active = bits(current)
        raise RuntimeError("active-set cap")

    def project(self, v, warm=0):
        seen = set()
        for _ in range(48):
            if warm in seen:
                break
            seen.add(warm)
            d, u, s = self.solve(warm, v)
            if min(u) >= 0 and min(s) >= 0:
                return d, u, s
            warm = bits(u) | bits([-x for x in s])
        return self.fallback(v)

    def node(self, x, warm=0):
        v = primitive(x)
        if v in self.points:
            return self.points[v]
        d, u, s = self.project(v, warm)
        a = mul(self.a, v)
        assert d > 0 and min(u) >= 0 and min(s) >= 0 and dot(u, s) == 0
        assert all(dot(row, u) + d*t == slack
                   for row, t, slack in zip(self.m, a, s, strict=True))
        norm = dot(v, mul(self.g, v))
        num = -dot(u, a)
        assert 0 <= num <= norm*d
        upper = -((-num*GRID)//(norm*d))
        out = Node(v, d, u, s, a, norm, bits(u), upper)
        self.points[v] = out
        return out

    def label(self, simplex, warm=0):
        vertices = []
        for x in simplex:
            vertices.append(self.node(x, warm))
            warm = vertices[-1].mask
        top = min(vertices, key=lambda x: (x.upper, x.v))
        # Cross coefficients of the interpolated dual quadratic. Any
        # positive Gram cross term limits t above. A negative one limits
        # it below. If there is no admissible t the zero bound still holds.
        lo = min((-dot(v.u, v.a)*GRID)//(v.d*v.norm) for v in vertices)
        need = 0
        for i, j in combinations(I, 2):
            x, y = vertices[i], vertices[j]
            gap = -GRID*(dot(x.u, y.a)*y.d + dot(y.u, x.s))
            coeff = dot(x.v, mul(self.g, y.v))*x.d*y.d
            if coeff > 0:
                lo = min(lo, gap//coeff)
            elif coeff < 0:
                need = max(need, -((-gap)//coeff))
            elif gap < 0:
                lo = 0
        return lo if lo >= need else 0, top, vertices[0].mask


def angular_interval(geo, cap=LIMIT, reverse=False, meter=None):
    best = (GRID+1, ())
    heap = []
    def install(k, triangle, warm=0):
        nonlocal best
        bound, high, mask = geo.label(triangle, warm)
        best = min(best, (high.upper, high.v))
        heappush(heap, (bound, k, triangle, mask))
    def sections(v):
        return reversed(list(v)) if reverse else v
    for j, start in sections(enumerate(poles(geo.g), 8)):
        install(j, start)
    for _ in range(cap):
        if best[0]-heap[0][0] <= STOP:
            break
        low, k, simplex, warm = heappop(heap)
        if meter is not None and _ % 64 == 0:
            meter()
        for j, child in sections(enumerate(quarters(simplex))):
            install(4*k+j, child, warm)
    count = (len(heap)-8)//3
    assert len(heap) == 8+3*count and count <= cap
    lower = heap[0][0]
    assert lower <= best[0] <= GRID
    return dict(lower=lower, upper=best[0], a=best[1][0], b=best[1][1], c=best[1][2],
                splits=count, vertices=len(geo.points), met=int(best[0]-lower <= STOP))
