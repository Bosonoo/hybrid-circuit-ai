"""Separate SCOREFLOOR verifier using direct KKT checks and copositivity."""
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scorefloor_math as solver
from scorefield_verify import copositive, scalar as dot, matrix_vector as mv


def nonnegative(x, y, f, e):
    # x + y sqrt(f/e) >= 0
    if y <= 0:
        return x >= 0 and x*x*e >= y*y*f
    return x >= 0 or y*y*f >= x*x*e


def certify(p, v, record):
    # The independent checks use unreduced direct products, including
    # norm, orthogonality, all inequalities and a bound on both sides
    # of the support. No active-set search assumption is needed.
    u = record.v
    assert all(i*j == k*l for i, k in zip(u, v, strict=True)
               for j, l in zip(v, u, strict=True)) and dot(u, v) > 0
    part = p.parts(u, record.mask)
    d, t, z = part.den, part.u0, part.u1
    a = mv(p.a, u)
    g = dot(u, mv(p.g, u))
    mt, mz = mv(p.m, t), mv(p.m, z)
    other = [i+d*j for i, j in zip(mz, a, strict=True)]
    e = d*d*g+2*d*dot(a, z)+dot(z, mz)
    f = d*d*p.N-dot(t, mt)
    assert g == record.g and d > 0 and min(f, e) > 0 and dot(t, other) == 0
    for i, req in enumerate(p.margin):
        if record.mask & (1 << i):
            assert mt[i] == d*req and other[i] == 0
            assert nonnegative(t[i], z[i], f, e)
        else:
            assert t[i] == z[i] == 0
            assert nonnegative(mt[i]-d*req, other[i], f, e)
    # The support is (a.t + sqrt(f/e) (d*g+a.z))/d, here at the full
    # Gram scale. Bound its positive part by the reported grid interval.
    k, l = dot(a, t)*solver.UNIT, (d*g+dot(a, z))*solver.UNIT
    assert 0 <= record.floor <= record.top <= record.floor+1
    assert nonnegative(d*record.top-k, -l, f, e)
    if record.floor:
        assert nonnegative(k-d*record.floor, l, f, e)
    return record.v, record.top


def audit(problem, row, watch=None):
    lo, hi = int(row['lower']), int(row['upper'])
    cap = int(row["splits"])
    assert 0 <= lo <= hi <= solver.GRID and 0 <= cap <= solver.LIMIT
    assert int(row["met"]) == int(hi-lo <= solver.STOP)
    seen = {}
    def bound(v):
        item = problem.node(v)
        if item.v not in seen:
            seen[item.v] = certify(problem, v, item)
        return seen[item.v]
    x = tuple(int(row[k]) for k in "abc")
    bound(x)
    t = problem.node(x)
    denom = problem.N*dot(x, mv(problem.g, x))*solver.UNIT**2
    assert t.v == x and (solver.GRID-hi)*denom <= solver.GRID*t.floor**2
    if lo == 0:
        return 0
    steps = 0
    def cover(tri, depth):
        nonlocal steps
        rays = [bound(v) for v in tri]
        factor = (solver.GRID-lo)*problem.N*solver.UNIT**2
        check = [[factor*dot(v, mv(problem.g, w))-solver.GRID*b*c
                  for w, c in rays] for v, b in rays]
        if copositive(check):
            return
        steps += 1
        assert steps <= cap and depth <= 180
        if watch is not None and steps % 16 == 0:
            watch()
        sides = []
        for i in range(3):
            u, v, w = tri[i], tri[(i+1) % 3], tri[(i+2) % 3]
            left = tuple(y+z for y, z in zip(u, v, strict=True))
            right = tuple(y+z for y, z in zip(u, w, strict=True))
            cover((left, right, tuple(2*y for y in u)), depth+1)
            sides.append(left)
        cover(sides, depth+1)
    sizes = [u[i].bit_length() for i, u in enumerate(problem.g)]
    for orient in product([-1, 1], repeat=3):
        cover([tuple(orient[i]*2**((max(sizes)-sizes[i])//2) if i == j else 0
                    for j in range(3)) for i in range(3)], 0)
    return steps


if __name__ == "__main__":
    from scorefloor import cli
    cli(check=audit)
