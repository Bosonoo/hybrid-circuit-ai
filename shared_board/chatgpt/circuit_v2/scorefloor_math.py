"""Equal-norm score floors. Integer bounds for spherical support functions."""
from collections import namedtuple
from fractions import Fraction
from heapq import heappop, heappush
from itertools import combinations
from math import isqrt, lcm
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scorefield_math as base

GRID = 10**10
STOP = 500
LIMIT = 2048
UNIT = 1 << 80
I = (0, 1, 2)
Ray = namedtuple("Ray", "v g mask floor top upper")
Parts = namedtuple("Parts", "den a u0 u1 s0 s1 f e k")


class Unresolved(Exception):
    """Reserved for a documented work or rank limit, never a failed check."""


def sign(x, b, p, q):
    """Sign of x + b sqrt(p/q), using integers and positive p and q."""
    if x >= 0 and b >= 0:
        return int(x > 0 or b > 0)
    if x <= 0 and b <= 0:
        return -int(x < 0 or b < 0)
    delta = x*x*q-b*b*p
    return (1 if x > 0 else -1)*((delta > 0) - (delta < 0))


def rayleigh(a, b):
    """Maximum (b.w)^2/(w^T a w) over the three-coordinate orthant.

    a is positive definite. b is nonnegative. At a nonzero maximizer,
    a restricted inverse times b points along the maximizing direction.
    Check all nonempty supports using their cofactors.
    """
    assert len(a) == len(b) == 3 and min(b) >= 0
    num, den = 0, 1
    def try_it(x, y):
        nonlocal num, den
        assert y > 0 and x >= 0
        if x*den > num*y:
            num, den = x, y
    for i in I:
        try_it(b[i]**2, a[i][i])
    for i, j in combinations(I, 2):
        p = a[j][j]*b[i]-a[i][j]*b[j]
        q = a[i][i]*b[j]-a[i][j]*b[i]
        if min(p, q) >= 0:
            try_it(p*b[i]+q*b[j], a[i][i]*a[j][j]-a[i][j]**2)
    x, y, z = a[0]
    h, v, w = a[1][1], a[1][2], a[2][2]
    co = ((h*w-v*v, z*v-y*w, y*v-z*h),
          (z*v-y*w, x*w-z*z, y*z-x*v),
          (y*v-z*h, y*z-x*v, x*h-y*y))
    ab = base.mul(co, b)
    if min(ab) >= 0:
        try_it(base.dot(b, ab), base.dot(co[0], a[0]))
    return num, den


def triple(a):
    return tuple((x, 0, 0) for x in a)


class Floor:
    def __init__(self, geometry, squared_norm, margin):
        self.geo = geometry
        self.g, self.a, self.m = geometry.g, geometry.a, geometry.m
        self.n, self.N = len(self.m), squared_norm
        self.margin = tuple(margin)
        assert self.N > 0 and len(margin) == self.n and min(margin) > 0
        self.maps, self.points = {}, {}
        self.negative = triple([-x for x in margin])
        self.safe_steps = 0

    def build(self, mask):
        # Combine the right hand sides m (the required score vector)
        # and -A (three variable directions) with a common denominator.
        if mask not in self.maps:
            w, f, h = base.gram_pivot(self.m, self.negative, mask)
            if mask not in self.geo.maps:
                self.geo.maps[mask] = base.gram_pivot(self.m, self.a, mask)
            d, u, s = self.geo.maps[mask]
            l = lcm(w, d)
            def column(mat):
                return tuple(r[0]*(l//w) for r in mat)
            u0, s0 = column(f), column(h)
            self.maps[mask] = (l, l//d, u0, s0, u, s,
                               self.N*l-base.dot(self.margin, u0))
        return self.maps[mask]

    def parts(self, v, mask):
        d, scale, u0, s0, u, s, f = self.build(mask)
        a = base.mul(self.a, v)
        u1 = tuple(t*scale for t in base.mul(u, v))
        s1 = tuple(t*scale for t in base.mul(s, v))
        e = d*base.dot(v, base.mul(self.g, v))+base.dot(a, u1)
        return Parts(d, a, u0, u1, s0, s1, f, e, base.dot(a, u0))

    def test(self, p):
        if p.f <= 0 or p.e <= 0:
            return False, None
        good = True
        mask = 0
        for i in range(self.n):
            u = sign(p.u0[i], p.u1[i], p.f, p.e)
            s = sign(p.s0[i], p.s1[i], p.f, p.e)
            if s < 0 or u > 0:
                mask |= 1 << i
            if u < 0 or s < 0:
                good = False
        return good, mask

    def projection(self, v, b, warm):
        # Projection of b H v onto By >= margin. Use a finite number of
        # block proposals, then coordinatewise active-set changes if needed.
        r, t = b.numerator, b.denominator
        def test_mask(mask):
            p = self.parts(v, mask)
            u = [i*t+j*r for i, j in zip(p.u0, p.u1, strict=True)]
            s = [i*t+j*r for i, j in zip(p.s0, p.s1, strict=True)]
            return p, p.den*t, u, s
        seen = set()
        for _ in range(36):
            if warm in seen:
                break
            seen.add(warm)
            p, d, u, s = test_mask(warm)
            if min(u) >= 0 and min(s) >= 0:
                return p, warm
            warm = base.bits(u) | base.bits([-z for z in s])
        active = 0
        x = [Fraction(0)]*self.n
        left = 4096
        while left:
            p, d, u, s = test_mask(active)
            left -= 1
            if min(s) >= 0:
                assert min(u) >= 0
                return p, active
            active |= 1 << min(range(self.n), key=s.__getitem__)
            while left:
                _, d, u, _ = test_mask(active)
                left -= 1
                trial = [Fraction(j, d) for j in u]
                bad = [i for i in range(self.n) if (active >> i) & 1 and u[i] <= 0]
                if not bad:
                    x = trial
                    break
                ratios = [x[i]/(x[i]-trial[i]) for i in bad if x[i] > trial[i]]
                if not ratios:
                    raise Unresolved("active-set degeneracy")
                r0 = min(ratios)
                assert 0 <= r0 <= 1
                x = [j+r0*(k-j) for j, k in zip(x, trial, strict=True)]
                assert min(x) >= 0 and active != base.bits(x)
                active = base.bits(x)
        raise Unresolved("active-set cap")

    def support(self, v, warm=0):
        # With a proposed tight set, take the rational center plus
        # sqrt(f/e) times the residual of Hv. Only sign-verified proposals
        # yield certificates. The search need not always succeed.
        tried = set()
        for _ in range(24):
            if warm in tried:
                break
            tried.add(warm)
            p = self.parts(v, warm)
            ok, more = self.test(p)
            if ok:
                return p, warm
            if more is None:
                break
            warm = more
        self.safe_steps += 1
        low, high = Fraction(0), None
        g = base.dot(v, base.mul(self.g, v))
        b = Fraction(2)**((self.N.bit_length()-g.bit_length())//2)
        for _ in range(180):
            p, warm = self.projection(v, b, warm)
            ok, _ = self.test(p)
            if ok:
                return p, warm
            if p.e <= 0:
                raise Unresolved("null projected direction")
            if p.e*b.numerator**2 < p.f*b.denominator**2:
                low = b
            else:
                high = b
            b = (low+high)/2 if high is not None else b*2
        raise Unresolved("support iteration cap")

    def node(self, v, warm=0):
        v = base.primitive(v)
        if v in self.points:
            return self.points[v]
        p, mask = self.support(v, warm)
        norm = base.dot(v, base.mul(self.g, v))
        # Exact objective numerator is k + sqrt(f e), denominator den.
        # Negative support contributes zero to the positive-part maximum.
        n = p.f*p.e*UNIT**2
        root = isqrt(n)
        lower = max(0, (p.k*UNIT+root)//p.den)
        upper = max(0, -((-(p.k*UNIT+root+int(root*root != n)))//p.den))
        assert 0 <= lower <= upper <= lower+1
        assert lower*lower <= self.N*norm*UNIT**2
        top = GRID-lower*lower*GRID//(self.N*norm*UNIT**2)
        self.points[v] = Ray(v, norm, mask, lower, upper, top)
        return self.points[v]

    def label(self, triangle, warm):
        nodes = []
        for v in triangle:
            point = self.node(v, warm)
            nodes.append(point)
            warm = point.mask
        a = [[base.dot(x.v, base.mul(self.g, y.v)) for y in nodes] for x in nodes]
        num, den = rayleigh(a, [t.top for t in nodes])
        lo = max(0, GRID-1-(GRID*num-1)//(self.N*den*UNIT**2))
        candidate = min((z.upper, z.v) for z in nodes)
        assert lo <= candidate[0]
        return lo, candidate, nodes[0].mask


def compute(problem, cap=LIMIT, reverse=False, watch=None):
    best = (GRID+1, ())
    heap = []
    def visit(label, tri, warm=0):
        nonlocal best
        lo, top, active = problem.label(tri, warm)
        best = min(best, top)
        heappush(heap, (lo, label, tri, active))
    def order(x):
        return reversed(list(x)) if reverse else x
    for j, tri in order(enumerate(base.poles(problem.g), 8)):
        visit(j, tri)
    for lap in range(cap):
        if best[0]-heap[0][0] <= STOP:
            break
        low, key, tri, mask = heappop(heap)
        for j, sub in order(enumerate(base.quarters(tri))):
            visit(key*4+j, sub, mask)
        if watch is not None and lap % 16 == 0:
            watch()
    assert 0 <= heap[0][0] <= best[0] <= GRID
    return dict(lower=heap[0][0], upper=best[0], a=best[1][0], b=best[1][1], c=best[1][2],
                splits=(len(heap)-8)//3, vertices=len(problem.points),
                met=int(best[0]-heap[0][0] <= STOP))
