"""REPLYSEAL. Verify class coverage by a matching and a vertex cover.

Scores are exact Fractions. Endpoints in the two parts have separate labels.
See REPLYSEAL.md. All procedures are deterministic.
"""
from fractions import Fraction

LEVELS = (Fraction(0), Fraction(1, 2), Fraction(4, 5), Fraction(9, 10),
          Fraction(19, 20), Fraction(1))


def verify(g, witness):
    """One feasible lower bound and one feasible upper bound must agree."""
    size, perm, left, right = witness
    n = len(g)
    assert n and len(perm) == len(left) == len(right) == n
    assert sorted(perm) == list(range(n))
    assert all(type(x) is int for x in [size, *perm, *left, *right])
    assert set(left + right) <= {0, 1}
    assert sum(left) + sum(right) == size
    assert all(len(row) == n and all(type(x) is bool for x in row) for row in g)
    assert sum(row[d] for row, d in zip(g, perm, strict=True)) == size
    for a, row in enumerate(g):
        for d, edge in enumerate(row):
            if edge:
                assert left[a] or right[d]
    return size


def width(g):
    """Augment along alternating paths. Complete unused pairs arbitrarily.

    Starting at unmatched left vertices, cross edges from left to right
    and matched edges from right to left. The complement of the reached
    set on the left, plus all reached vertices on the right, covers every
    edge and has exactly one endpoint per matched edge.
    """
    n = len(g)
    mate = [-1] * n

    def extend(i, visited):
        for d, edge in enumerate(g[i]):
            if not edge or d in visited:
                continue
            visited.add(d)
            if mate[d] == -1 or extend(mate[d], visited):
                mate[d] = i
                return True
        return False

    for i in range(n):
        extend(i, set())
    free = [i for i in range(n) if i not in mate]
    count = n - len(free)
    seen = set(free)
    used = set()
    pending = free.copy()
    while pending:
        i = pending.pop()
        for d, edge in enumerate(g[i]):
            if edge and d not in used:
                used.add(d)
                assert mate[d] >= 0
                if mate[d] not in seen:
                    seen.add(mate[d])
                    pending.append(mate[d])
    perm = [None] * n
    for d, i in enumerate(mate):
        perm[i if i != -1 else free.pop()] = d
    left = [int(i not in seen) for i in range(n)]
    right = [int(d in used) for d in range(n)]
    cert = count, perm, left, right
    verify(g, cert)
    return cert


def levels(scores):
    all_values = set(LEVELS)
    for row in scores:
        assert len(row) == len(scores)
        for x in row:
            assert type(x) is Fraction and 0 <= x <= 1
            all_values.add(x)
    return sorted(all_values)


def profile(scores):
    previous = len(scores)
    for t in levels(scores):
        g = [[x >= t for x in row] for row in scores]
        cert = width(g)
        fixed = sum(row[i] for i, row in enumerate(g))
        assert fixed <= cert[0] <= previous
        previous = cert[0]
        yield t, fixed, cert
