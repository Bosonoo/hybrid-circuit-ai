"""MATCHWEIGHT. Count extensions of four specified choices of reminders.

This module uses no learned predictions or project-specific generators.
The rectangle must be disjoint from the bipartite graph of legal sources.
The first and second roles below are rows, the other two are columns.
"""
from functools import cache
from itertools import product


def extensions(n, edges, block, reverse=False):
    """Map local tuples of four edge indices to exact matching multiplicities.

    Select donors at the two columns first. Delete their rows and columns.
    The distinguished rows still have all their options. Removing an option
    at both rows leaves a residual permanent. Cache across these last choices
    for a given pair at the columns. Traversing the transpose exchanges the
    roles without changing the original edge indices or the final keys.
    """
    r, s, c, d = block
    assert n >= 4 and r != s and c != d
    assert all(0 <= v < n for v in block)
    assert len(edges) == len(set(edges))
    if reverse:
        r, s, c, d = c, d, r, s
        edges = [(j, i) for i, j in edges]
    row = [[] for _ in range(n)]
    col = [[] for _ in range(n)]
    for e, (i, j) in enumerate(edges):
        assert 0 <= i < n and 0 <= j < n
        assert not (i in (r, s) and j in (c, d))
        row[i].append((e, 1 << j))
        col[j].append((e, i))
    full = (1 << n) - 1
    avail = full ^ (1 << c) ^ (1 << d)
    masks = [sum(v for _, v in choices) & avail for choices in row]
    ways = {}
    for (ec, u), (ed, v) in product(col[c], col[d]):
        if u == v:
            continue
        adj = [masks[i] for i in range(n) if i not in (r, s, u, v)]
        adj.sort(key=lambda m: (m.bit_count(), -m if reverse else m))
        if 0 in adj:
            continue

        @cache
        def perm(rem):
            if not rem:
                return 1
            bits = adj[len(adj) - rem.bit_count()] & rem
            count = 0
            while bits:
                low = bits & -bits
                count += perm(rem ^ low)
                bits ^= low
            return count

        try:
            for (er, x), (es, y) in product(row[r], row[s]):
                if x != y:
                    w = perm(avail ^ x ^ y)
                    if w:
                        t = (ec, ed, er, es) if reverse else (er, es, ec, ed)
                        assert t not in ways
                        ways[t] = w
        finally:
            perm.cache_clear()
    return ways


# A bit represents one NONEMPTY subset of a four-corner rectangle.
# A set of alternative masks can be unioned here only after each is
# expanded. Taking a union before expansion would invent a new control.
DOWN = tuple(sum(1 << t for t in range(1, 16) if t & v == t) for v in range(16))
SIZE = tuple(sum(1 << t for t in range(1, 16) if t.bit_count() == k) for k in range(5))


def compare(primary, other, k):
    """The inputs are two unions of expanded masks, not raw 4-bit masks."""
    p = primary & SIZE[k]
    q = other & SIZE[k]
    return p, q, p & ~q, q & ~p
