"""Minimize a sum of binary pair costs over independent choices on two sides.

No learned components. Every finite bound follows from dominance, exact
bucket elimination, integer reparameterization or exhaustive conditioning.
No optimality claim if the returned witness and lower bound do not meet.
See FREEDONOR.md. Values are IDs in the original matrix, not local offsets.
"""
from hashlib import sha256
import math
import numpy as np

SCALE = 1 << 25
LIMIT = 1 << 20
SWEEPS = 96


def value(a, x, y):
    return int(a[np.ix_(x, y)].sum())


def groups(d):
    sizes = [len(t) for t in d]
    return (np.concatenate(d), np.cumsum([0] + sizes[:-1]),
            np.repeat(np.arange(len(sizes)), sizes))


def choose(cost, info):
    """Leftmost minimizer for each contiguous group."""
    _, offsets, g = info
    lo = np.minimum.reduceat(cost, offsets)
    return np.minimum.reduceat(np.where(cost == lo[g], np.arange(len(g)), len(g)), offsets)


def prune(a, rows, cols):
    # Exact even for ties. Replacing a deleted label by any dominating one
    # never raises the objective for *any* assignment of the other side.
    # The smallest ID wins for identically scoring choices. Strict dominance
    # on some context or the tie priority precludes cycles.
    y, start, _ = groups(cols)
    for i, d in enumerate(rows):
        if len(d) < 2:
            continue
        f = a[np.ix_(d, y)]
        gap = np.minimum.reduceat(f[:, None, :] - f, start, axis=2).sum(2)
        remove = ((gap >= 0) & ((gap.T < 0) | (d[None, :] < d[:, None]))).any(1)
        assert not remove.all()
        rows[i] = d[~remove]


def tighten(a, rows, cols):
    def size():
        return sum(map(len, rows + cols))

    while True:
        before = size()
        prune(a, rows, cols)
        prune(a.T, cols, rows)
        if size() == before:
            return


def factors(a, rows, cols):
    """Separate unary effects before computing the elimination graph."""
    domain = rows + cols
    one = [np.zeros(len(d), dtype=np.int32) for d in domain]
    # Use the first surviving choice in each group as additive reference.
    x = np.array([d[0] for d in rows])
    y = np.array([d[0] for d in cols])
    for i, d in enumerate(rows):
        one[i] += a[np.ix_(d, y)].sum(1).astype(np.int32)
    for j, d in enumerate(cols):
        one[len(rows)+j] += (a[np.ix_(x, d)] - a[x, y[j]][:, None]).sum(0).astype(np.int32)
    tables = [((j,), w) for j, w in enumerate(one)]
    graph = [set() for d in domain]
    for i, l in enumerate(rows):
        if len(l) == 1:
            continue
        for j, r in enumerate(cols):
            if len(r) == 1:
                continue
            f = a[np.ix_(l, r)]
            h = (f - f[0]) - (f[:, :1] - f[0, 0])
            if h.any():
                k = j + len(rows)
                graph[i].add(k)
                graph[k].add(i)
                tables.append(((i, k), h))
    return tables, graph


def order(graph, sizes):
    """Greedy order. Return None before allocating a large bucket."""
    adj = list(map(set, graph))
    pool = set(range(len(sizes)))
    out = []
    while pool:
        def price(v):
            p = adj[v]
            return (math.prod(sizes[j] for j in p)*sizes[v], v)
        size, v = min(map(price, pool))
        if size > LIMIT:
            return None
        for u in adj[v]:
            adj[u] = (adj[u] | adj[v]) - {v, u}
        pool.remove(v)
        out.append(v)
    return out


def bucket(a, rows, cols, tables, sequence):
    """Exact minimization followed by conditional reconstruction."""
    domain = rows + cols
    trail = []
    for v in sequence:
        active = [(s, w) for s, w in tables if v in s]
        tables = [(s, w) for s, w in tables if v not in s]
        scope = sorted(set().union(*(s for s, _ in active)))
        shape = tuple(len(domain[j]) for j in scope)
        assert math.prod(shape) <= LIMIT
        out = np.zeros(shape, np.int32)
        for s, f in active:
            assert tuple(sorted(s)) == s
            out += f.reshape(tuple(len(domain[j]) if j in s else 1 for j in scope))
        axis = scope.index(v)
        scope.pop(axis)
        trail.append((v, scope, out.argmin(axis).astype(np.int16)))
        tables.append((tuple(scope), out.min(axis)))
    assert all(not s for s, w in tables)
    low = sum(int(w) for s, w in tables)
    chosen = {}
    for v, scope, arg in reversed(trail):
        chosen[v] = int(arg[tuple(chosen[j] for j in scope)])
    path = [int(d[chosen[j]]) for j, d in enumerate(domain)]
    x, y = path[:len(rows)], path[len(rows):]
    assert value(a, x, y) == low
    return low, x, y


def improve(a, left, right, x):
    """Local witness search. The opposite side is optimized on each move."""
    _, offsets, group = left
    # Indices in this routine refer to the reduced matrix.
    x = np.asarray(x, dtype=int).copy()
    while True:
        cost = a[x].sum(0)
        current = np.minimum.reduceat(cost, right[1]).sum()
        all_costs = cost + (a - a[x[group]])
        options = np.minimum.reduceat(all_costs, right[1], axis=1).sum(1)
        new = int(options.argmin())
        if options[new] >= current:
            return x, choose(cost, right)
        x[group[new]] = new


def balanced(a, rows, cols, graph, sweeps):
    """A lower bound by redistribution of integer costs, plus witnesses.

    The update is a variant of min-sum diffusion. Its convergence is not
    required. The certificate at the selected iteration is checked from
    the original array and separately accumulated messages.
    """
    l, r = groups(rows), groups(cols)
    p, q = l[0], r[0]
    small = a[np.ix_(p, q)].astype(np.int64)
    cost = small * SCALE
    u, v = np.zeros(len(p), np.int64), np.zeros(len(q), np.int64)
    sx = np.zeros((len(p), len(cols)), np.int64)
    sy = np.zeros((len(q), len(rows)), np.int64)
    # No transfer on factors that are constant over both local domains.
    # Moving costs only through active edges accelerates the bound.
    mask = np.zeros((len(rows), len(cols)), dtype=bool)
    for i, neighbors in enumerate(graph[:len(rows)]):
        for k in neighbors:
            mask[i, k-len(rows)] = True
    # The choice of mask is work allocation, not a bound assumption.
    # Put separable edges directly into the two unary costs.
    extra = ~mask
    sx[:] = (cost[:, r[1]] * extra[l[2]])
    cost -= sx[:, r[2]]
    sy[:] = (cost[l[1]].T * extra.T[r[2]])
    cost -= sy[:, l[2]].T
    u[:] = sx.sum(1)
    v[:] = sy.sum(1)
    assert np.all(np.abs(cost) <= SCALE*2)

    def step(z, unary, msg, g, h, avail):
        assert np.abs(z).max() < 2**45 and np.abs(unary).max() < 2**45
        assert np.abs(msg).max() < 2**42
        least = np.minimum.reduceat(z, h[1], axis=1)
        # Normalize conditional minima by a constant per variable.
        total = unary + least.sum(1)
        above = total - np.minimum.reduceat(total, g[1])[g[2]]
        share = above // (avail.sum(1)[g[2]] + 1)
        t = (least - share[:, None]) * avail[g[2]]
        unary += t.sum(1)
        msg += t
        z -= t[:, h[2]]
        return total

    def bound(c, left, right):
        z = np.minimum.reduceat(c, l[1], axis=0)
        w = int(np.minimum.reduceat(z, r[1], axis=1).sum())
        w += int(np.minimum.reduceat(left, l[1]).sum())
        w += int(np.minimum.reduceat(right, r[1]).sum())
        return -(-w // SCALE)

    def witness(x, y):
        x1, y1 = improve(small, l, r, x)
        y2, x2 = improve(small.T, r, l, y)
        def result(i, j):
            return value(small, i, j), p[i].tolist(), q[j].tolist()
        return min(result(x1, y1), result(x2, y2))

    best = witness(choose(small.sum(1), l), choose(small.sum(0), r))
    low = -(1 << 60)
    proof = None
    for k in range(1, sweeps+1):
        x = step(cost, u, sx, l, r, mask)
        y = step(cost.T, v, sy, r, l, mask.T)
        if k not in (1, 5, 16, 48, sweeps):
            continue
        assert max(np.abs(sx).max(), np.abs(sy).max()) < 2**42
        now = bound(cost, u, v)
        if now > low:
            low = now
            proof = sx.copy(), sy.copy(), k
        best = min(best, witness(choose(x, l), choose(y, r)))
        if low == best[0]:
            break
    # The returned integers suffice for the proof. Reconstruct the
    # reparameterization before doing any further search. For the supported
    # problem size the following guards give ample headroom in int64.
    dx, dy, at = proof
    assert max(np.abs(dx).max(), np.abs(dy).max()) < 2**42
    residue = small * SCALE - dx[:, r[2]] - dy[:, l[2]].T
    assert bound(residue, dx.sum(1), dy.sum(1)) == low <= best[0]
    return low, best, (dx, dy, at), (residue, dx.sum(1), dy.sum(1))

def init(cost, rows, cols):
    a = np.array(cost, dtype=np.int32)
    assert np.array_equal(a, cost) and a.ndim == 2 and set(np.unique(a)) <= {0, 1}
    assert 0 < len(rows) <= 32 and 0 < len(cols) <= 32
    def domains(d, n):
        assert all(len(t)>0 for t in d) and n <= 256
        assert sorted(j for t in d for j in t) == list(range(n))
        return [np.array(t, dtype=int) for t in d]
    return a, domains(rows, len(a)), domains(cols, a.shape[1])


def conditional(costs, d, e):
    """Lower bounds for every fixed value. All arithmetic stays integral."""
    c, u, v = costs
    _, os, gi = groups(d)
    _, ot, gj = groups(e)
    z1 = np.minimum.reduceat(u, os)
    z2 = np.minimum.reduceat(v, ot)
    z3 = np.minimum.reduceat(np.minimum.reduceat(c, os, axis=0), ot, axis=1)
    total = int(z1.sum() + z2.sum() + z3.sum())
    a = u - z1[gi]
    b = v - z2[gj]
    h = c - z3[np.ix_(gi, gj)]
    assert min(int(a.min()), int(b.min()), int(h.min())) >= 0
    row = total + a + np.minimum.reduceat(h + b[None, :], ot, axis=1).sum(1)
    col = total + b + np.minimum.reduceat(h + a[:, None], os, axis=0).sum(0)
    return list(np.split(row, os[1:])) + list(np.split(col, ot[1:]))


def solve(cost, rows, cols, max_nodes=1, sweeps=SWEEPS):
    """Bounds, witness in original IDs, work counters and replay digest.

    Each call returns a lower bound capped by the best feasible score at
    entry. Children are only required to rule out a strict improvement.
    The deterministic node cap affects tightness only.
    """
    a, left, right = init(cost, rows, cols)
    assert max_nodes >= 1 and sweeps > 0
    proof = sha256()
    nodes = [0, 0]
    best = None

    def record(z):
        nonlocal best
        if best is None or z < best:
            best = z

    def visit(d, e):
        d, e = list(d), list(e)
        tighten(a, d, e)
        proof.update(repr([x.tolist() for x in d+e]).encode())
        pool = d+e
        tables, graph = factors(a, d, e)
        seq = order(graph, list(map(len, pool)))
        if seq is not None:
            nodes[0] += 1
            result = bucket(a, d, e, tables, seq)
            proof.update(repr(("bucket", seq, result)).encode())
            record(result)
            return min(result[0], best[0])
        nodes[1] += 1
        low, candidate, certificate, costs = balanced(a, d, e, graph, sweeps)
        dx, dy, at = certificate
        proof.update(str(at).encode())
        proof.update(dx.astype("<i8").tobytes())
        proof.update(dy.astype("<i8").tobytes())
        record(candidate)
        levels = conditional(costs, d, e)
        forced = [-(-q // SCALE) for q in levels]
        low = max(low, max(int(q.min()) for q in forced))
        stop = best[0]
        if low >= stop or sum(nodes) >= max_nodes:
            return min(low, stop)
        cut = [t[q < stop] for t, q in zip(pool, forced, strict=True)]
        assert all(len(y) for y in cut)
        if any(len(x)>1 and len(y)==1 for x,y in zip(pool, cut, strict=True)):
            # A mandatory choice for any improvement. Other labels are
            # already excluded by the conditional lower bound at entry.
            return min(stop, max(low, visit(cut[:len(d)], cut[len(d):])))
        candidates = [i for i, g in enumerate(graph) if g and len(cut[i])>1]
        assert candidates
        j = max(candidates, key=lambda v: (len(graph[v]), -len(cut[v]), -v))
        work = [(int(q),int(v)) for q,v in zip(levels[j],pool[j],strict=True)]
        children = []
        for q, val in sorted(work):
            bound = -(-q//SCALE)
            if bound < best[0] and sum(nodes) < max_nodes:
                branch = list(cut)
                branch[j] = np.array([val])
                bound = max(bound, visit(branch[:len(d)], branch[len(d):]))
            children.append(bound)
            if best[0] <= low:
                break
        # Any omitted assignment because of a reduction costs at least
        # stop. On an early exit the parent bound remains valid.
        if len(children) == len(work):
            low = max(low, min(children))
        return min(low, best[0])

    bound = visit(left, right)
    found, x, y = best
    for j, t in zip(x+y, left+right, strict=True):
        assert j in t
    assert 0 <= bound <= found == value(a, x, y)
    return bound, found, x, y, *nodes, proof.hexdigest()
