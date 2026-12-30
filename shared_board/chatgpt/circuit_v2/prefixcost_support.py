"""Source graph checks for PREFIXCOST. Python with no external dependencies.

The monitor is a simple bipartite graph on n + n vertices. Edges are
ordered exactly as in the neural evaluation grid. Test support first by
alternating cycles, then by forcing the endpoints from scratch.
"""


def matcher(n, edges, force=()):
    """Return an owner for each column, or None."""
    locked = dict(force)
    if len(locked) < len(force) or len(set(locked.values())) < len(force):
        return None
    taken = set(locked.values())
    owner = [-1] * n
    for i, j in locked.items():
        owner[j] = i
    allowed = [[] for _ in range(n)]
    for i, j in edges:
        if j not in taken:
            allowed[i].append(j)

    def visit(i, seen):
        for j in allowed[i]:
            if j in seen:
                continue
            seen.add(j)
            a = owner[j]
            if a < 0 or visit(a, seen):
                owner[j] = i
                return True
        return False

    for i in sorted(range(n), key=lambda a: len(allowed[a])):
        if i not in locked and not visit(i, set()):
            return None
    assert sorted(owner) == list(range(n))
    return tuple(owner)


def support(n, edges):
    """Pairs of edges contained in at least one common perfect matching.

    Freeze the first edge, find ONE residual matching. For each available
    edge (r,c), draw an arc from r to the current owner of c. An alternating
    cycle permits (r,c) precisely when c's owner can reach r. The cycle
    test includes loops. Use bitsets for transitive closure.
    """
    assert len(set(edges)) == len(edges)
    assert all(0 <= i < n and 0 <= j < n for i,j in edges)
    pairs = set()
    for k, (i, j) in enumerate(edges):
        owner = matcher(n, edges, [(i,j)])
        if owner is None:
            continue
        pairs.add((k,k))
        reach = [1 << s for s in range(n)]
        for a,b in edges:
            if a != i and b != j:
                reach[a] |= 1 << owner[b]
        for t in range(n):
            for s in range(n):
                if reach[s] & (1 << t):
                    reach[s] |= reach[t]
        for l,(a,b) in enumerate(edges):
            if a != i and b != j and reach[owner[b]] & (1 << a):
                pairs.add((k,l))
    assert all((l,k) in pairs for k,l in pairs)
    return pairs


def audit(n, edges, pairs):
    """Each unordered pair is tested independently, without a cycle test."""
    for k,u in enumerate(edges):
        for l,v in enumerate(edges[:k+1]):
            ok = matcher(n, edges[::-1], [u] if k == l else [u, v]) is not None
            assert ((k,l) in pairs) == ((l,k) in pairs) == ok


def filters(n, edges, check=False):
    pairs = support(n, edges)
    if check:
        audit(n, edges, pairs)
    singles = {k for k,l in pairs if k == l}
    seen = set(edges)
    all_targets = {(k,l) for k,(i,_) in enumerate(edges)
                   for l,(_,j) in enumerate(edges) if (i,j) not in seen}
    supported = {q for q in all_targets if q[0] in singles and q[1] in singles}
    both = all_targets & pairs
    assert both <= supported
    assert len({(edges[k][0],edges[l][1]) for k,l in both}) == n*n-len(edges)
    return singles, supported-both, dict(edges=len(edges), allowed=len(singles),
          possible=len(all_targets), allowed_choices=len(supported), coextend=len(both))


def score(p, r, edges, replies, x, y, pair_filter=None):
    """Independent scoring. x and y are arrays of edge IDs, not vertices."""
    assert [edges[v][0] for v in x] == list(range(len(x)))
    assert [edges[v][1] for v in y] == list(range(len(y)))
    used = len(set(x) | set(y))
    assert used == len(x)+len(y)-sum(u==v for u in x for v in y)
    if pair_filter is not None:
        assert all((x[i],y[j]) not in pair_filter for i,j,_ in p+r)

    def count(target):
        return sum(int(replies[x[i]][y[j]]) == z for i,j,z in target)
    return used, count(p), count(r)
