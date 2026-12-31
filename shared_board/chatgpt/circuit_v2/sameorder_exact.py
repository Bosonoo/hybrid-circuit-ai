"""Exact weighted order comparisons for SAMEORDER. Standard library only.

The search minimizes backward arcs by choosing first vertices. A separate
verifier proves that the displayed order cannot be improved. Its recursion
uses last vertices and an explicit capacity bound from directed cycles.
"""
from functools import lru_cache


def matrix(n, weights):
    if type(n) is not int or not 1 <= n <= 26:
        raise ValueError("need one to 26 vertices")
    a = [[0]*n for _ in range(n)]
    for (u,v), w in weights.items():
        if not (type(u) is type(v) is type(w) is int and 0 <= u < n and 0 <= v < n
                and u != v and w > 0 and not a[v][u]):
            raise ValueError("require a simple oriented graph and positive integer weights")
        a[u][v] = w
    return a


def cost(permutation, weights):
    where = {v:i for i,v in enumerate(permutation)}
    if sorted(permutation) != list(range(len(permutation))):
        raise ValueError("not a permutation")
    return sum(w for (u,v),w in weights.items() if where[u] > where[v])


def four_bound(a,nodes,goal):
    """Use only four-edge cycles in the first-vertex solver.

    Start each cycle at its least numbered vertex. Select heavier edges
    first and consume capacities. The verifier does not use this routine.
    """
    w = [row[:] for row in a]
    adj = {x:sorted((y for y in nodes if w[x][y]),key=lambda v:-w[x][v]) for x in nodes}
    total = 0
    for i in nodes:
        for j in adj[i]:
            if j <= i:
                continue
            for k in adj[j]:
                if w[i][j] == 0:
                    break
                if k <= i or not w[j][k]:
                    continue
                for z in adj[k]:
                    if z <= i or not w[z][i] or not w[k][z]:
                        continue
                    cap = min(w[i][j],w[j][k],w[k][z],w[z][i])
                    w[i][j] -= cap
                    w[j][k] -= cap
                    w[k][z] -= cap
                    w[z][i] -= cap
                    total += cap
                    if total >= goal:
                        return total
                    if w[i][j] == 0 or w[j][k] == 0:
                        break
    return total


def solve(n, weights, tick=lambda: None):
    """Exact subset recurrence, with source and sink reductions.

    Each prefix fixes the cost of comparisons against every remaining vertex.
    Retain only the cheapest known prefix for any one remaining set. The
    initial incumbent comes from two greedy orderings and local insertions.
    """
    a = matrix(n,weights)
    col = list(zip(*a,strict=True))
    allv = tuple(range(n))
    incoming = [sum(1<<i for i,w in enumerate(row) if w) for row in col]
    outgoing = [sum(1<<i for i,w in enumerate(row) if w) for row in a]
    def priority(nodes,x):
        pi = sum(col[x][y] for y in nodes)
        po = sum(a[x][y] for y in nodes)
        return pi, -po, x
    def linear(seq):
        # Remove and reinsert one vertex at its lowest-cost position.
        seq = list(seq)
        while True:
            changed = False
            for x in allv:
                start = seq.index(x)
                seq.pop(start)
                current = sum(col[x][z] for z in seq)
                totals = [current]
                for z in seq:
                    current += a[x][z]-col[x][z]
                    totals.append(current)
                if min(totals) < totals[start]:
                    start = totals.index(min(totals))
                    changed = True
                seq.insert(start,x)
            if not changed:
                return tuple(seq)
    def greedy():
        todo = set(allv)
        result = []
        while todo:
            x = min(todo,key=lambda x:priority(todo,x))
            result.append(x)
            todo.remove(x)
        return result
    best, order = min((cost(p,weights),p) for p in
                      map(linear,(allv,greedy(),reversed(allv))))
    visits = {}
    count = 0

    def visit(left, prefix, suffix, paid):
        nonlocal best, order, count
        count += 1
        if not (count & 4095):
            tick()
        if paid >= best or visits.get(left,best) <= paid:
            return
        if len(visits) < 450000 or left in visits:
            visits[left] = paid
        if not left:
            best = paid
            order = prefix+suffix
            return
        nodes = [i for i in allv if left & (1<<i)]
        for x in nodes:
            if not left & incoming[x]:
                return visit(left^(1<<x),prefix+(x,),suffix,paid)
            if not left & outgoing[x]:
                return visit(left^(1<<x),prefix,(x,)+suffix,paid)
        # Optional pruning for large cyclic cores. This same bound can be
        # turned off without changing the search or the optimality test.
        if len(nodes) >= 11 and four_bound(a,nodes,best-paid) >= best-paid:
            return
        for price, _, x in sorted(priority(nodes,z) for z in nodes):
            if paid+price >= best:
                break
            visit(left^(1<<x),prefix+(x,),suffix,paid+price)

    visit((1<<n)-1,(),(),0)
    assert cost(order,weights) == best
    return best, order


def cycle_bound(nodes, capacity, goal):
    """Subtract the largest common integer weight of each discovered cycle.

    Each unit taken requires a separate unit of backward weight. The bound
    need not be tight. It can only shorten the lower-bound certificate.
    """
    arcs = {u:{} for u in nodes}
    for (x,y),w in capacity.items():
        if x in nodes and y in nodes:
            arcs[x][y] = w
    total = 0
    while total < goal:
        # Deleting sinks can never remove a directed cycle.
        while True:
            gone = {u for u in arcs if not arcs[u]}
            if not gone:
                break
            for u in gone:
                del arcs[u]
            for v in arcs.values():
                for u in gone:
                    v.pop(u,None)
        if not arcs:
            break
        x = min(arcs)
        seen = {}
        walk = []
        while x not in seen:
            seen[x] = len(walk)
            y = max(arcs[x],key=lambda z:(arcs[x][z],-z))
            walk.append((x,y))
            x = y
        cycle = walk[seen[x]:]
        w = min(arcs[x][y] for x,y in cycle)
        assert w > 0
        for x,y in cycle:
            arcs[x][y] -= w
            if not arcs[x][y]:
                del arcs[x][y]
        total += w
    return total


def prove(n, weights, answer, order, tick=lambda: None):
    """Check a realizing order, then prove a matching lower bound.

    Independently assign the last remaining vertex. Removing that vertex
    costs its outgoing weight in the remainder. A lower bound must hold
    for every possible last vertex. An available sink can go last for free.
    """
    matrix(n,weights)
    if len(order)!=n or type(answer) is not int or answer!=cost(order,weights):
        raise ValueError("invalid witness")
    vertices = frozenset(range(n))
    arcs = {x:{} for x in vertices}
    for (x,y),w in weights.items():
        arcs[x][y] = w
    calls = 0

    @lru_cache(maxsize=100000)
    def check(rest, target):
        nonlocal calls
        calls += 1
        if calls % 1024 == 0:
            tick()
        if target <= 0:
            return True
        if not rest:
            return False
        possible = []
        for x in sorted(rest,reverse=True):
            w = sum(k for y,k in arcs[x].items() if y in rest)
            if not w:
                return check(rest-{x},target)
            if w < target:
                possible.append((w,x))
        if not possible or cycle_bound(rest,weights,target) >= target:
            return True
        return all(check(rest-{x},target-w) for w,x in sorted(possible))

    ok = check(vertices,answer)
    check.cache_clear()
    if not ok:
        raise ArithmeticError("cheaper order exists")
    return calls
