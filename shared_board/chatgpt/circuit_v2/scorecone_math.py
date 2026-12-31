"""SCORECONE. Exact strict reachability and maximum shared coverage.

Each event has several comparisons r.w > 0. A result must satisfy every
comparison in the event. Work in integers and rational endpoints. No NLP
data, optimizer, fitted parameters or test-time policy is involved.
"""
from fractions import Fraction
from math import gcd


def primitive(v):
    div = gcd(*v) or 1
    return tuple(u//div for u in v)


def pair(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]


def linear(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def incremental(rows, dim):
    """Solve a_i*x >= b_i. If impossible give a sparse positive dependence.

    Return (integer numerator, positive denominator, None) or (None, None,
    nonnegative weights indexed by the original constraint numbers).
    Work on the first violated boundary within the current affine subspace.
    """
    x = (0,)*dim
    den = 1
    for j, (a, b) in enumerate(rows):
        if linear(a, x) >= den*b:
            continue
        if not any(a):
            return None, None, {j: 1}
        p = max(range(dim), key=lambda i: abs(a[i]))
        m = abs(a[p])
        sign = 1 if a[p] > 0 else -1
        other = [i for i in range(dim) if i != p]
        old = rows[:j]
        sub = [(tuple(m*r[i]-sign*r[p]*a[i] for i in other),
                m*s-sign*r[p]*b) for r, s in old]
        y, d, dual = incremental(sub, dim-1)
        if dual is not None:
            # Previous feasibility and violation of j force positivity.
            z = -sign*sum(old[i][0][p]*t for i, t in dual.items())
            assert z > 0
            return None, None, {j: z, **{i: t*m for i, t in dual.items()}}
        v = [0]*dim
        for i, t in zip(other, y, strict=True):
            v[i] = t*m
        v[p] = sign*(b*d-sum(a[i]*v[i] for i in other)//m)
        *u, den = primitive([*v, d*m])
        x = tuple(u)
        assert linear(a, x) == b*den
    return x, den, None


def separator(rows):
    """Find a strict direction or up to four rivals that exclude all directions."""
    assert rows and all(len(v) == 3 for v in rows)
    a, _, reason = incremental([(r, 1) for r in rows], 3)
    if reason is None:
        return True, primitive(a)
    items = sorted(reason.items())
    weights = primitive([x[1] for x in items])
    return False, tuple((v[0], t) for v, t in zip(items, weights, strict=True))


def verify_separator(rows, yes, cert):
    if yes:
        assert len(cert) == 3 and all(pair(r, cert) > 0 for r in rows)
        return
    assert 1 <= len(cert) <= 4 and len(dict(cert)) == len(cert)
    assert all(0 <= i < len(rows) and s > 0 for i, s in cert)
    assert all(sum(s*rows[i][j] for i, s in cert) == 0 for j in range(3))


# Homogeneous points have form (X, Y, Z) with Z strictly positive.
# Maps are stored as three columns. The positive triangle gives
# (1-2x-2y, x, y) proportional to (1-u-v, u, v).
X, Y, Z = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
TRI = ((-2, 1, 0), (-2, 0, 1), X)
BOX = ((-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1))
SIMPLEX = ((0, 0, 1), (1, 0, 1), (0, 1, 1))
CHARTS = tuple((u, v, tuple(s*x for x in w))
               for u, v, w in ((Y, Z, X), (Z, X, Y), (X, Y, Z))
               for s in (1, -1))


def apply(chart, pt):
    return primitive([pair(row, pt) for row in zip(*chart, strict=True)])


def centroid(poly):
    return primitive([sum(v) for v in zip(*poly, strict=True)])


def meet(a, b, x, y):
    assert x*y < 0
    return primitive([abs(y)*z + abs(x)*t for z, t in zip(a, b, strict=True)])


def clip(poly, h):
    """Closed polygon returned only if a strict interior remains."""
    side = [pair(h, v) for v in poly]
    if max(side) <= 0:
        return ()
    if min(side) >= 0:
        return poly
    out = []
    for j, s in enumerate(side):
        prev = side[j-1]
        if s*prev < 0:
            out.append(meet(poly[j-1], poly[j], prev, s))
        if s >= 0:
            out.append(poly[j])
    assert len(out) >= 3 and len(set(out)) == len(out)
    return tuple(out)


def polygon(rows, chart):
    poly = SIMPLEX if chart == TRI else BOX
    u, v, w = chart
    for r in rows:
        poly = clip(poly, (pair(r, u), pair(r, v), pair(r, w)))
        if not poly:
            break
    return poly


def cross(p, q):
    return primitive((p[1]*q[2]-p[2]*q[1], p[2]*q[0]-p[0]*q[2],
                      p[0]*q[1]-p[1]*q[0]))


def facets(poly):
    return tuple(cross(poly[i-1], p) for i, p in enumerate(poly))


def trace(p, q, inside, lines):
    """Open overlap along p->q, displaced infinitesimally toward inside."""
    lo, hi = 0, 1
    for r in lines:
        a = pair(r, p)
        b = pair(r, q)
        if a == b == 0:
            if pair(r, inside) <= 0:
                return None
        elif max(a, b) <= 0:
            return None
        elif a < 0:
            lo = max(lo, Fraction(-a, b-a))
        elif b < 0:
            hi = min(hi, Fraction(a, a-b))
        if lo >= hi:
            return None
    return lo, hi


def events(segments):
    """Open intervals. Process tied starts and ends together."""
    starts, ends = {}, {}
    for i, (a, b) in segments.items():
        assert a < b
        starts.setdefault(a, []).append(i)
        ends.setdefault(b, []).append(i)
    active = set()
    for v in sorted(starts.keys() | ends.keys()):
        for i in ends.get(v, ()):
            active.remove(i)
        if v in starts:
            active.update(starts[v])
            yield active
    assert not active


def cover_polygons(polys):
    """Return a largest subfamily having a common interior point."""
    eq = {i: facets(t) for i, t in polys.items()}
    top = set()
    for poly in polys.values():
        pt = centroid(poly)
        for j, q in enumerate(poly):
            p = poly[j-1]
            segments = {}
            for i, h in eq.items():
                piece = trace(p, q, pt, h)
                if piece is not None:
                    segments[i] = piece
            if len(segments) <= len(top):
                continue
            for group in events(segments):
                if len(group) > len(top):
                    top = group.copy()
            if len(top) == len(polys):
                return top
    return top


def ray(rows):
    """t = x/(1-x) in (0,infinity). Feasibility at zero persists near zero."""
    lo, hi = 0, 1
    for a, b, c in rows:
        d = -2*a+b+c
        if max(a, d) <= 0:
            return None
        if a < 0:
            lo = max(lo, Fraction(-a, d-a))
        if d < 0:
            hi = min(hi, Fraction(a, a-d))
        if lo >= hi:
            return None
    return lo, hi


def reach(rows):
    """Return the three nested feasibility bits. Uses polygon clipping only."""
    pos = bool(polygon(rows, TRI))
    free = pos or any(polygon(rows, chart) for chart in CHARTS)
    ans = (ray(rows) is not None, pos, free)
    assert tuple(sorted(ans)) == ans
    return ans


def best(all_rows, mode, reverse=False):
    """Pair-local indices and an exact shared optimum.

    The independent test of free weights works in three dimensions.
    This routine instead works by chart and two-dimensional depth.
    """
    assert mode in ("equal", "separate", "free")
    local, top = set(), set()
    witness = ()
    if mode == "equal":
        mapped = {i: span for i, rows in all_rows.items() if (span := ray(rows)) is not None}
        local.update(mapped)
        for group in events(mapped):
            if len(group) > len(top):
                top = group.copy()
        if top:
            lo, hi = ray([r for i in sorted(top) for r in all_rows[i]])
            x = Fraction(lo+hi)/2
            a, b = x.numerator, x.denominator
            witness = primitive((b-3*a, a, a))
    else:
        charts = (TRI,) if mode == "separate" else CHARTS
        for chart in reversed(charts) if reverse else charts:
            polys = {i: p for i, rows in all_rows.items() if (p := polygon(rows, chart))}
            local.update(polys)
            if len(polys) <= len(top):
                continue
            group = cover_polygons(polys)
            if len(group) > len(top):
                top = group
                common = polygon([r for i in sorted(top) for r in all_rows[i]], chart)
                assert common
                witness = apply(chart, centroid(common))
    if top:
        assert {i for i, rows in all_rows.items()
                if all(pair(r, witness) > 0 for r in rows)} == top
        assert admissible(witness, mode)
    else:
        assert not witness and not local
    return local, top, witness


def admissible(w, mode):
    a, b, c = w
    if mode == "equal":
        return b == c and b > 0 and a+b+c > 0
    if mode == "separate":
        return min(b, c, a+b+c) > 0
    assert mode == "free"
    return any(w)
