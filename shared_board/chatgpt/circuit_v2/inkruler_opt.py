"""Small exact LP constructor for INKRULER. No optional numerical dependencies.

All values are Python integers. Solve min x[0] where x >= 0 and A x >= b.
This application always has a solution and a lower bound of zero.
Return scaled primal and dual witnesses. A separate script verifies
the result from the witnesses alone, including degeneracies.
"""
from math import gcd, lcm


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def solve(rows, rhs):
    n = len(rows[0])
    m = len(rows)
    assert len(rhs) == m and all(len(r) == n for r in rows)
    assert all(type(x) is int for r in [*rows, rhs] for x in r)
    # Variables are 0..n-1, then m slacks. x_B = (u + V x_N)/d,
    # with d positive and a separate denominator per dictionary row.
    # Last row holds the minimum objective as a function of x_N.
    basis = list(range(n, n+m))
    free = list(range(n))
    U = [[-b, *v] for v, b in zip(rows, rhs, strict=True)]
    U.append([0, 1]+[0]*(n-1))
    den = [1]*(m+1)
    for _ in range(10000):
        i = min((h for h in range(m) if U[h][0] < 0), key=basis.__getitem__, default=None)
        cost = U[m]
        if i is None:
            q = lcm(*(den[h] for h, t in enumerate(basis) if t < n))
            x = [0]*n
            for h, t in enumerate(basis):
                if t < n:
                    x[t] = U[h][0]*(q//den[h])
            y = [0]*m
            for h, t in enumerate(free):
                if t >= n:
                    y[t-n] = cost[h+1]
            d = den[-1]
            assert min(x) >= 0 and min(y) >= 0
            assert all(dot(row, x) >= b*q for row, b in zip(rows, rhs, strict=True))
            assert all(dot(y, col) <= (d if j == 0 else 0)
                       for j, col in enumerate(zip(*rows, strict=True)))
            assert x[0]*d == q*dot(rhs, y) == q*cost[0]
            div = gcd(q, *x)
            other = gcd(d, *y)
            return (q//div, [v//div for v in x], d//other, [v//other for v in y])
        # Bland ties for the dual simplex pivot. Zero reduced costs allowed.
        z = U[i]
        best = None
        for j in range(1, n+1):
            if z[j] <= 0:
                continue
            if best is None or (cost[j]*z[best], free[j-1]) < (cost[best]*z[j], free[best-1]):
                best = j
        if best is None:
            raise RuntimeError("infeasible")
        j = best
        pivot = z[j]
        replacement = [-v for v in z]
        replacement[j] = den[i]
        for h, row in enumerate(U):
            if h == i or not row[j]:
                continue
            t = row[j]
            row[j] = 0
            raw = [v*pivot+t*w for v, w in zip(row, replacement, strict=True)]
            size = den[h]*pivot
            div = gcd(size, *raw)
            U[h] = [v//div for v in raw]
            den[h] = size//div
        U[i] = replacement
        den[i] = pivot
        basis[i], free[j-1] = free[j-1], basis[i]
        assert min(U[-1][1:]) >= 0
    raise RuntimeError("pivot cap")


def problem(winners, data, mode):
    """Class 0 is the partner target and class 1 the recipient target."""
    assert mode in ("free", "sign", "full")
    assert len(winners) == len(data) == 8
    k = max(2, 1+max(winners)) if mode == "full" else 2
    rows, rhs = [], []
    for v in range(8):
        h = [1, v & 1, (v >> 1) & 1, (v >> 2) & 1]
        for sign in (1, -1):
            t = [sign*x for x in h]
            rows.append([1]+t+[-x for x in t]+[0]*(4*(k-2)))
            rhs.append(sign*data[v])
    if mode != "free":
        for v, a in enumerate(winners):
            if a >= k:
                continue
            for b in range(k):
                if b == a:
                    continue
                row = [0]*(1+4*k)
                for t, bit in enumerate([1, v & 1, (v >> 1) & 1, (v >> 2) & 1]):
                    row[1+4*a+t] = bit
                    row[1+4*b+t] = -bit
                rows.append(row)
                rhs.append(0)
    return rows, rhs


def certificate(winners, data, mode):
    q, x, d, y = solve(*problem(winners, data, mode))
    return ".".join(map(str, [q, *x])), ".".join(map(str, [d, *(f"{i}x{v}" for i, v in enumerate(y) if v)]))
