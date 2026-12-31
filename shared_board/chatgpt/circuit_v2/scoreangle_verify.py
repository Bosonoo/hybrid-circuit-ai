"""Independent transposed-pencil audit of SCOREANGLE. Fractions throughout."""
from fractions import Fraction as F
from pathlib import Path
import argparse
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scoreangle as run
from scorehull import s, r, Clock


def solve(rows, rhs):
    """Exact elimination without minors. All three systems are nonsingular."""
    a = [list(map(F, x+y)) for x, y in zip(rows, rhs, strict=True)]
    for i in range(3):
        k = next(j for j in range(i, 3) if a[j][i])
        a[k], a[i] = a[i], a[k]
        a[i] = [x/a[i][i] for x in a[i]]
        for j in range(3):
            if i != j:
                a[j] = [x-a[j][i]*y for x, y in zip(a[j], a[i], strict=True)]
    return [row[3:] for row in a]


def inertia(t, u, g):
    """The matrix U - t G is PSD iff det(lambda I + U - t G)
    has nonnegative coefficients. Its roots are real by symmetry.
    """
    a = [[p-t*q for p, q in zip(x, y, strict=True)] for x, y in zip(u, g, strict=True)]
    assert a == [list(z) for z in zip(*a, strict=True)]
    (x, r0, s0), (_, y, t0), (_, _, z) = a
    c2 = x+y+z
    c1 = x*y+y*z+x*z-r0*r0-s0*s0-t0*t0
    c0 = x*y*z+2*r0*s0*t0-x*t0*t0-y*s0*s0-z*r0*r0
    if min(c2, c1, c0) < 0:
        return -1
    return 1 if c0 else 0


def dual(a, b):
    left = list(zip(*a, strict=True))
    right = list(zip(*solve(b, a), strict=True))
    return [[sum(v*w for v, w in zip(col, sol, strict=True))
             for sol in right] for col in left]


def gram(x, kind, sites):
    return [[int(x[kind+str(min(i, j))+str(max(i, j))]) for j in sites] for i in sites]


def verify(x, result, dist):
    unit = 2**96
    g = gram(x, "g", range(3))
    low, high, pencils = [], [], []
    for i in reversed(range(4)):
        sites = [j for j in range(4) if j != i]
        b = gram(x, "b", sites)
        a = [[int(x[f"x{x['r'+str(j)]}_{k}"]) for k in range(3)] for j in sites]
        u = dual(a, b)
        lo, hi = (int(result[k+str(i)]) for k in ("lo", "hi"))
        assert 0 < lo <= hi <= unit and hi-lo <= 1
        left = inertia(F(lo, unit), u, g)
        right = inertia(F(hi, unit), u, g)
        if hi == lo:
            assert left == right == 0
        else:
            assert left == 1 and right == -1
        low.append(lo)
        high.append(hi)
        pencils.append(u)
    assert int(result["lo"]) == min(low) and int(result["hi"]) == min(high)
    mask = 0
    for i, value in enumerate(reversed(low)):
        if value <= min(high):
            mask |= 1 << i
    assert mask == int(result["mask"])
    for k in (100, 1000, 10000):
        assert min(inertia(F(1, k), u, g) for u in pencils) == int(result[f"vs{k}"])
    assert min(inertia(dist, u, g) for u in pencils) <= 0


def audit(clock):
    baseline = r.rows("queries", "scorehull")
    cases = {run.location(d): F(d["D"]) for d in baseline if d["certified"] == "1"}
    all_rows = r.rows("faces", "scoreangle")
    found = {run.location(d): d for d in all_rows}
    assert len(found) == len(all_rows) and found.keys() == cases.keys()
    todo = cases.copy()
    for row in reversed(r.rows("matrix", "scorehull")):
        k = run.location(row)
        if k in todo:
            run.check_time(clock)
            verify(row, found[k], todo.pop(k))
    assert not todo
    run.output("summary", run.summarize(baseline, found), False)
    run.check_time(clock)
    print("Audited", len(cases), "queries on", 4*len(cases), "faces", round(clock(), 1))


if __name__ == "__main__":
    start = time.monotonic()
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--elapsed", type=int, default=0)
    args = cli.parse_args()
    assert __debug__ and sys.flags.isolated
    s.priority()
    audit(Clock(start, args.elapsed))
