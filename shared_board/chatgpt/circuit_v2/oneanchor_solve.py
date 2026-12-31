"""Integer pivoting helper for ONEANCHOR.

Return a direct primal or dual witness. Implementation choices are
immaterial for validity once a certificate is checked. All arithmetic
uses Python integers, with no tolerance or scaling of comparison gates.
"""
from math import gcd, lcm


def dot(x, y):
    return sum(a*b for a, b in zip(x, y, strict=True))


def solve(matrix, rhs=None, limit=100000):
    """Nonnegative x, A x >= b. The default target b consists of ones.

    Return (d,x) with d>0 and A x >= d b or (-1,w) with w>=0, wA <= 0,
    wb>0. A dual simplex dictionary uses zero objective, smallest indices
    for pivot ties and one positive denominator per row.
    """
    n = len(matrix)
    m = len(matrix[0])
    left = list(range(m))
    basic = list(range(m, m+n))
    if rhs is None:
        rhs = [1]*n
    assert n == len(rhs) and all(len(row) == m for row in matrix)
    assert all(type(x) is int for row in [*matrix, rhs] for x in row)
    # D_i y_i = row_i[0] + sum_j row_i[j+1] t_j.
    U = [[-b, *v] for v, b in zip(matrix, rhs, strict=True)]
    D = [1]*n
    for _ in range(limit):
        p = min((i for i, u in enumerate(U) if u[0] < 0), key=basic.__getitem__, default=None)
        if p is None:
            den = lcm(*(D[i] for i, t in enumerate(basic) if t < m))
            values = [0]*m
            for i, t in enumerate(basic):
                if t < m:
                    values[t] = U[i][0]*(den//D[i])
            assert min(values) >= 0
            assert all(dot(row, values) >= den*b for row, b in zip(matrix, rhs, strict=True))
            div = gcd(den, *values)
            return den//div, tuple(x//div for x in values)
        j = min((k for k in range(m) if U[p][k+1] > 0), key=left.__getitem__, default=None)
        if j is None:
            # Move every nonpositive term to the left. Only coefficients
            # on the original slacks are needed for a separating vector.
            comb = [0]*n
            if basic[p] >= m:
                comb[basic[p]-m] = D[p]
            for t, h in zip(left, U[p][1:], strict=True):
                if t >= m:
                    comb[t-m] = -h
            assert min(comb) >= 0 and dot(comb, rhs) == -U[p][0] > 0
            assert all(dot(comb, column) <= 0 for column in zip(*matrix, strict=True))
            div = gcd(*comb)
            return -1, tuple(v//div for v in comb)
        k = j+1
        pivot = U[p][k]
        row = [-v for v in U[p]]
        row[k] = D[p]
        for i in range(n):
            if i == p or U[i][k] == 0:
                continue
            r = U[i]
            coeff = r[k]
            r[k] = 0
            above = [x*pivot+coeff*y for x, y in zip(r, row, strict=True)]
            size = D[i]*pivot
            div = gcd(size, *above)
            D[i] = size//div
            U[i] = [x//div for x in above]
        U[p], D[p] = row, pivot
        left[j], basic[p] = basic[p], left[j]
    raise RuntimeError("No certified answer within the pivot limit")


def scheme(word, width=3):
    """One native choice and winners on all nonempty subsets of the switches.

    first columns are slopes, final columns are gaps to the native winner
    for labels 1..k-1. Labels are coded in first occurrence order.
    """
    n = len(word)
    k = max(word)+1
    assert word[0] == 0 and set(word) == set(range(k)) and n == 2**width
    A, P, events = [], [], []
    for v, winner in enumerate(word):
        for other in range(k):
            if winner == other:
                continue
            r = [0]*(k*width)
            for bit in range(width):
                r[winner*width+bit] = (v >> bit) & 1
                r[other*width+bit] = -((v >> bit) & 1)
            t = [0]*k
            t[winner] = -1
            t[other] = 1
            A.append(r)
            P.append(t[1:])
            events.append((v, other))
    return A, P, events


def direct(word, gaps, weak=False):
    """Prescribe the intercepts up to a common translation and positive scale."""
    assert len(gaps) == 1+max(word) and gaps[0] == 0
    if len(gaps) == 1:
        return (1, (0, 0, 0))
    A, P, _ = scheme(word)
    values = [dot(p, gaps[1:]) for p in P]
    if weak:
        return solve(A, [-x for x in values])
    extended = [[*row, x] for row, x in zip(A, values, strict=True)]
    d, sol = solve(extended)
    if d < 0:
        return d, sol
    assert sol[-1] > 0
    return sol[-1], sol[:-1]
