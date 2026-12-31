"""Sharp recoding ceilings for finite, repeated interventions.

A row is a recipient history. Every column is an input trace. Observations
are the stopped output, converted back to the origin it would be correct
for, or a negative integer for a failure. Trajectories need not be random.
No torch, scipy or private inputs. See INKRELAY.md for the design.
"""
from collections import Counter


def verify(matrix, certificate):
    """Check by weak duality, with integer arithmetic. Convention is maximum."""
    n = len(matrix)
    assert n and all(len(row) == n for row in matrix)
    assert all(type(t) is int and t >= 0 for row in matrix for t in row)
    value, perm, left, right = certificate
    assert len(left) == len(right) == n
    assert all(type(t) is int for t in [value, *perm, *left, *right])
    assert sorted(perm) == list(range(n))
    for i, row in enumerate(matrix):
        for d, cost in enumerate(row):
            assert left[i] + right[d] >= cost
            if d == perm[i]:
                assert left[i] + right[d] == cost
    assert sum(matrix[i][d] for i, d in enumerate(perm)) == value
    assert sum(left) + sum(right) == value
    return value


def assignment(matrix):
    """One shared permutation with integral optimality witnesses.

    Hungarian method using shortest augmenting paths. Each row gain is
    transformed to a nonnegative cost by subtracting from a fixed ceiling.
    See Kuhn (1955), Munkres (1957) and INKRELAY_CHECKS.md.
    """
    n = len(matrix)
    assert n and all(len(row) == n for row in matrix)
    top = max(map(max, matrix))
    rowprice = [0] * (n + 1)
    colprice = [0] * (n + 1)
    matching = [0] * (n + 1)  # row paired with column, 1-based
    for root in range(1, n + 1):
        matching[0] = root
        col = 0
        reached = set()
        dist = [None] * (n + 1)
        origin = [None] * (n + 1)
        while matching[col]:
            reached.add(col)
            i = matching[col]
            nextcol = None
            for j in range(1, n + 1):
                if j in reached:
                    continue
                slack = top - matrix[i - 1][j - 1] - rowprice[i] - colprice[j]
                if dist[j] is None or slack < dist[j]:
                    dist[j], origin[j] = slack, col
                if nextcol is None or dist[j] < dist[nextcol]:
                    nextcol = j
            delta = dist[nextcol]
            assert delta >= 0
            for j in range(n + 1):
                if j in reached:
                    rowprice[matching[j]] += delta
                    colprice[j] -= delta
                else:
                    dist[j] -= delta
            col = nextcol
        while col:
            prior = origin[col]
            matching[col] = matching[prior]
            col = prior
    perm = [0] * n
    for j in range(1, n + 1):
        perm[matching[j] - 1] = j - 1
    left = [top - v for v in rowprice[1:]]
    right = [-v for v in colprice[1:]]
    value = n * top + colprice[0]
    cert = (value, perm, left, right)
    verify(matrix, cert)
    return cert


def incidence(rows, n):
    """Row i is the desired origin, column d the presented substitute."""
    counts = [[0] * n for _ in range(n)]
    for row in rows:
        assert len(row) == n
        for d, i in enumerate(row):
            assert type(i) is int and i < n
            if i >= 0:
                counts[i][d] += 1
    return counts


def local(row):
    """Realize all attainable correct responses in a single row."""
    n = len(row)
    assert n and all(type(t) is int and t < n for t in row)
    perm = [None] * n
    idle = []
    for d, i in enumerate(row):
        if i >= 0 and perm[i] is None:
            perm[i] = d
        else:
            idle.append(d)
    for i in range(n):
        if perm[i] is None:
            perm[i] = idle.pop()
    assert not idle and sorted(perm) == list(range(n))
    size = len({i for i in row if i >= 0})
    assert sum(row[d] == i for i, d in enumerate(perm)) == size
    return size, perm


def assess(rows, services):
    """Give direct, shared, service and per-history scores and certificates."""
    n = len(rows[0])
    assert len(rows) == len(services) and n and set(services) <= set(range(n))
    group = {'all': rows}
    for s in sorted(set(services)):
        group[s] = [v for v, t in zip(rows, services, strict=True) if s == t]
    certificates = {}
    for key, data in group.items():
        counts = incidence(data, n)
        fixed = sum(counts[i][i] for i in range(n))
        valid = sum(map(sum, counts))
        perm = assignment(counts)
        optimum = perm[0]
        localbest = sum(local(x)[0] for x in data)
        assert valid <= n * optimum  # average over uniform permutations
        assert fixed <= optimum <= localbest <= valid <= n * len(data)
        certificates[key] = (len(data), fixed, valid, localbest, counts, perm)
    _, direct, valid, bound, _, cert = certificates['all']
    service = sum(certificates[s][-1][0] for s in group if s != 'all')
    assert cert[0] <= service <= bound
    for i, value in enumerate((len(rows), direct, valid, bound)):
        assert sum(c[i] for key, c in certificates.items() if key != 'all') == value
    sizes = Counter(local(row)[0] for row in rows)
    assert sum(sizes.values()) == len(rows)
    assert sum(i * f for i, f in sizes.items()) == bound
    return (direct, cert[0], service, bound), sizes, certificates
