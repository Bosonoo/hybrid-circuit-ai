"""Short certificates after removing complete occurrences.

The definitions and the non-computational proof are in TWOMATCH_LIMIT.md.
Independent toy truth tables only. All quantities below are exact integers.
"""
import argparse
import itertools as it
from collections import Counter


def require(condition, *context):
    if not condition:
        raise AssertionError(context)


def arcs(values):
    """Labels in A, B, C, D order. Each tuple is (tail role, tail, head)."""
    return tuple((i, a, values[(i + 1) % 4]) for i, a in enumerate(values))


def legal(n):
    pairs = list(it.permutations(range(n), 2))
    return [arcs((a, b, c, d)) for (a, c), (b, d) in it.product(pairs, repeat=2)]


def ring(p, q):
    """A_i, B_i, C_p(i), D_q(i), A_(i+1), repeated for i = 0 ... m-1."""
    m = len(p)
    return tuple(edge for i in range(m)
                 for edge in ((0, i, i), (1, i, p[i]),
                              (2, p[i], q[i]), (3, q[i], (i + 1) % m)))


def mask(edges, n):
    return sum(1 << ((i * n + a) * n + b) for i, a, b in edges)


def retained(raw, choices):
    union = 0
    for x in choices:
        if x & raw != x:
            union |= x
    return union & raw


def acyclic(edges):
    """Drop all arcs whose tail is not a head, until no progress is possible."""
    while edges:
        heads = {((k + 1) % 4, b) for k, _, b in edges}
        left = {(k, a, b) for k, a, b in edges if (k, a) in heads}
        if len(left) == len(edges):
            return False
        edges = left
    return True


def two_labels():
    n = 2
    choices = [mask(c, n) for c in legal(n)]
    universe = tuple(it.product(range(4), range(n), range(n)))
    require(len(choices) == 4 and sum(choices) == 65535)
    cyclic = [not acyclic({edge for i, edge in enumerate(universe) if v >> i & 1})
              for v in range(1 << len(universe))]
    packs = [(r, sum(values)) for r in range(1, 5)
             for values in it.combinations(choices, r)]
    by_size = Counter()
    by_size4 = Counter()
    quads = [mask(arcs(w), n) for w in it.product(range(n), repeat=4)]
    for raw in range(1 << 16):
        live = retained(raw, choices)
        if not cyclic[live]:
            by_size[0] += 1
            continue
        k = next(r for r, included in packs if cyclic[live & included])
        by_size[k] += 1
        by_size4[k, 4 if any(v & live == v for v in quads) else 8] += 1
    require(sum(by_size.values()) == 65536 and max(by_size) == 4)
    print("n=2 minimum assignments (0 acyclic)", sorted(by_size.items()))
    print("n=2 by (minimum assignments, shortest length)", sorted(by_size4.items()))

def close(raw, chords, choices):
    """A true chord of a shortest directed cycle must disappear.

    Every legal tuple containing it must therefore be complete. Closing
    under this implication only *adds* required hits.
    """
    while True:
        old = raw
        for x in choices:
            if x & raw & chords:
                raw |= x
        if old == raw:
            return raw


def internal_chords(edges, n):
    donors = [{a for k, a, _ in edges if k == j} for j in range(4)]
    possible = {(j, a, b) for j in range(4)
                for a in donors[j] for b in donors[(j + 1) % 4]}
    return mask(possible.difference(edges), n)


def three_labels(reverse):
    """Independently exclude a shortest eight-cycle with no retained triple.

    All choices of two distinct labels in each of C,D after numbering A,B
    by order along the eight-cycle. The closing rule and completion scan
    use neither the unmatched-vertex argument nor its classification.
    """
    n = 3
    complete = (1 << 36) - 1
    quads = [mask(arcs(w), n) for w in it.product(range(n), repeat=4)]
    choices = [mask(c, n) for c in legal(n)]
    labels = list(it.permutations(range(n), 2))
    if reverse:
        choices.reverse()
        labels.reverse()
        quads.reverse()
    closed = Counter()
    graphs = 0
    survivors = 0
    for p, q in it.product(labels, repeat=2):
        edges = ring(p, q)
        cycle = mask(edges, n)
        chords = internal_chords(edges, n)
        forced = cycle
        for x in choices:
            if (x & cycle).bit_count() >= 3:
                forced |= x
        forced = close(forced, chords, choices)
        possible = retained(forced, choices)
        # If a forced edge has no incomplete occurrence, adding further
        # edges cannot restore it. No arbitrary negative facts are assumed.
        size = (possible & cycle).bit_count()
        closed[size] += 1
        if size != 8:
            continue
        free = complete ^ forced
        more = free
        while True:
            raw = forced | (more ^ free if reverse else more)
            live = retained(raw, choices)
            graphs += 1
            if live & cycle == cycle:
                survivors += 1
                # Shorter cycles need not themselves correspond to tuples.
                require(any(loop & live == loop for loop in quads), p, q, raw)
            if not more:
                break
            more = (more - 1) & free
    print("n=3, m=2, forced ring arcs surviving", sorted(closed.items()))
    print("closures extended / full ring / without a shorter cycle", graphs, survivors, 0)
    require(sum(closed.values()) == 36 and graphs > 0 and survivors > 0)

def three_positions(reverse):
    """Three positions with maximal (permutation) collision restrictions."""
    n = 3
    labels = list(it.permutations(range(n)))
    choices = [set(x) for x in legal(n)]
    if reverse:
        labels.reverse()
        choices.reverse()
    grouped = Counter()
    checks = 0
    for p, q in it.product(labels, repeat=2):
        edges = ring(p, q)
        chord = internal_chords(edges, n)
        for a, b in it.permutations(range(n), 2):
            initial = mask((*edges, (0, a, b)), n)
            forced = close(initial, chord, [mask(x, n) for x in choices])
            require(forced.bit_count() == 36)
            checks += 1
        options = {sum((1 << j) for j, edge in enumerate(edges) if edge in t)
                   for t in choices}
        require(max(x.bit_count() for x in options) < 4)
        covered = {0}
        for k in range(1, 7):
            covered |= {u | v for u in covered for v in options}
            if 4095 in covered:
                grouped[k] += 1
                break
        else:
            raise AssertionError((p, q))
        # Check the explicit mixed-orientation pairings in the proof.
        if p == (0, 2, 1) and q in ((0, 1, 2), (1, 2, 0)):
            pairs = ((0, 6), (1, 7), (2, 3), (4, 5), (8, 9), (10, 11))
            require(set(it.chain.from_iterable(pairs)) == set(range(12)))
            for i, j in pairs:
                require(any({edges[i], edges[j]} <= x for x in choices))
    print("m=3, forced 36 arcs", checks, "minimum covers", sorted(grouped.items()))
    require(checks == 216 and grouped == {4: 10, 5: 6, 6: 20})


def construction(n):
    """Check the two families of tuples and all legal tuples for the lower bound."""
    edges = set(ring(range(n), range(n)))
    require(len(edges) == 4*n and not acyclic(edges))
    succ = {(k, a): ((k+1) % 4, b) for k, a, b in edges}
    v = (0, 0)
    tour = set()
    while v not in tour:
        tour.add(v)
        v = succ[v]
    require(v == (0, 0) and len(tour) == 4*n)
    got = set()
    for i in range(n):
        j = (i+1) % n
        for u in ((j, j, i, i), (j, i, i, j)):
            require(u[0] != u[2] and u[1] != u[3])
            got.update(edges.intersection(arcs(u)))
    require(got == edges)
    incident = {e for e in edges if e[0] in (0, 1)}
    require(len(incident) == 2*n)
    total = 0
    for (a, c), (b, d) in it.product(it.permutations(range(n), 2), repeat=2):
        case = arcs((a, b, c, d))
        require(len(edges.intersection(case)) < 4)
        require(len(incident.intersection(case)) <= 1)
        total += 1
    require(total == (n*(n-1))**2)
    return total


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reverse", action="store_true")
    args = ap.parse_args()
    two_labels()
    three_labels(args.reverse)
    three_positions(args.reverse)
    sizes = list(range(2, 24))
    print("n=2..23, legal projected tuples checked",
          sum(construction(n) for n in sorted(sizes, reverse=args.reverse)))


if __name__ == "__main__":
    main()
