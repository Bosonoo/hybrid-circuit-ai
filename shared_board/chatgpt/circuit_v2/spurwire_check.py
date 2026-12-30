"""SPURWIRE. Symbolic checks for all histories and exact-rational simulations."""
import argparse
from collections import defaultdict
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
import sys
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parent))
import markwire_cases as mc
from pairwire import table
import spurwire as p


def canonical(count):
    """Grow orbits by trading occupied sites or at most two new sites."""
    rows = {(1,)}
    for j in range(1, count+1):
        after = set()
        for prior in rows:
            v = prior + (0, 0)
            for i, l in combinations(range(len(v)), 2):
                nxt = list(v)
                nxt[i] += 1 << j
                nxt[l] += 1 << j
                after.add(tuple(sorted(x for x in nxt if x)))
        rows = after
    return sorted(rows)


def literal(w, j):
    if not w & 1:
        return (w & ((2 << j)-1)) // 2
    first = next((k for k in range(1, j+1) if (w >> k) & 1), None)
    if first is None:
        return 2**j
    return sum(1 << (k-1) for k in range(first+1, j+1) if (w >> k) & 1)


def inventories(w):
    y = mc.forward(w, 3)
    flags = [[u >> j & 1 for u in w] for j in range(4)]
    heard = [sum(a*b for a, b in zip(flags[k], flags[j]))
             for j in (1, 2, 3) for k in range(j)]
    v = [tuple(literal(u, j) for u in w) for j in (1, 2, 3)]
    for j in range(3):
        assert v[j] == tuple(p.label(u, j+1) for u in w)
    h = [a[b.index(1)] for a, b in zip(v, y[1:])]
    assert all(a.count(b) == 1 for a, b in zip(v, h))
    inv = [tuple(sorted(x for x in a if x)) for a in v]
    ab, c = tuple(heard[:3]), tuple(heard[3:])
    assert (1 if ab[0] else 2) == h[0]
    assert (inv[1], h[1]) == p.first_two(ab)
    marked = tuple(sorted(a for a, b in zip(v[1], flags[3]) if b))
    small = p.after_two(ab, marked)
    surv, options = small
    assert surv == int(h[2] == 8)
    if h[1] != 4:
        assert options == ((inv[2], h[2]),)
    pk, nk = p.term_groups(ab, surv, options)
    assert all((a in pk) == bool(b) and (a in nk) == (not b) for a, b in zip(v[2], y[3]))
    assert 0 in nk
    return ab, c, inv[1], inv[2], h[2], marked


def assert_affine(books):
    """Every entry has the claimed affine pieces. Clamp direction is fixed."""
    for r, s, u in zip(*books, strict=True):
        for a, b, c in zip(r, s, u, strict=True):
            for i, j, k in zip(a, b, c, strict=True):
                assert 2*j == i+k
            for d, e in (a, b, c):
                assert 0 <= d <= 2 and 0 <= e <= 1 and 0 <= e+d-1 <= 1


def distance(books, a, b):
    # A fixed signed coordinate must work at both ends, including t=0.
    def offsets(book):
        return [sum(book[z][k][0] for z in a) - sum(book[z][k][0] for z in b)
                for k in range(len(book[0]))]
    gaps = [(s*y, s*z) for y, z in zip(offsets(books[0]), offsets(books[-1]))
            for s in (1, -1)]
    assert any(i >= 1 and j >= F(7, 6) for i, j in gaps)
    return int(max(j for i, j in gaps if i >= 1) == F(7, 6))


def disjoint(books, groups):
    count = tight = 0
    for (i, left), (j, right) in combinations(groups.items(), 2):
        for a, b in product(left, right):
            tight += distance(books, a, b)
            count += 1
    return count, tight


def certificate(reverse):
    rows = []
    dibits, last = defaultdict(set), defaultdict(set)
    seen = defaultdict(set)
    cases = canonical(3)
    assert len(cases) == 66
    for w in (cases[::-1] if reverse else cases):
        ab, c, prior, vs, h, marked = inventories(w)
        key = (ab, c)
        seen[key].add((vs, h))
        dibits[ab].add(marked)
        last[ab].add(p.after_two(ab, marked))
    assert dict(seen) == {k:set(v) for k,v in p.catalogue().items()}
    assert len(seen) == 65
    tvals = (F(0), F(1, 12), F(1, 6))

    for ab in sorted(dibits):
        reg = p.regime(ab)
        u = [p.relay(ab, t) for t in tvals]
        v = [p.terminal(ab, t) for t in tvals]
        assert_affine(u)
        assert_affine(v)
        assert all(p.terminal(a, F(0)) == v[0] for a in dibits)
        groups = defaultdict(set)
        prior, _ = p.first_two(ab)
        assert set(p.pairs(prior)) == dibits[ab]
        for pair in sorted(dibits[ab]):
            groups[p.after_two(ab, pair)].add(pair)
        lifted, minimum = disjoint(u, groups)
        fin = wall = 0
        for si, op in last[ab]:
            pos, neg = p.term_groups(ab, si, op)
            for a, b in product(pos, neg):
                wall += distance(v, (a,), (b,))
                fin += 1
        rows.append(dict(a=ab[0], b=ab[1], joint=ab[2], mode=reg, pairs=len(dibits[ab]),
                         groups=len(groups), relay=lifted, edge=minimum, final=fin, tight=wall))
    tagrows = []
    for (ab, c), poss in sorted(seen.items()):
        surv = int(next(iter(poss))[1] == 8)
        tables = [p.tag(surv, t) for t in tvals]
        assert_affine(tables)
        assert tables[0] == p.tag(not surv, F(0))
        opts = tuple(sorted(poss))
        gs = defaultdict(set)
        for vs, h in opts:
            assert int(h == 8) == surv
            # This time even two copies of the zero record are possible.
            pairs = set(combinations((0, 0) + vs, 2))
            assert set(p.pairs(vs)) == pairs
            for pair in pairs:
                gs[int(h in pair)].add(pair)
            if not surv:
                assert len(opts) == 1
                # Slightly stronger than needed, all unordered pairs separated.
                enc = {tuple(a+b for a,b in zip(p.TAG[i],p.TAG[j])) for i, j in pairs}
                assert len(enc) == len(pairs)
            pos, neg = p.term_groups(ab, surv, opts)
            assert h in pos and set({0, *vs} - {h}) <= set(neg)
            for k, t in enumerate(tvals):
                term = p.terminal(ab, t)
                for n in (11, 19):
                    x = F(1, n)
                    assert p.term_average(ab, surv, opts, term, x, t) == p.idle_average(term, vs, x)
                    if surv:
                        assert p.idle_average(tables[k], vs, x) == (1-x,)*3
        assert len(gs) == 2
        size, sharp = disjoint(tables, gs)
        tagrows.append(dict(a=ab[0], b=ab[1], joint=ab[2], c=c[0], ac=c[1], bc=c[2],
                            possibilities=len(opts), survives=surv, positive=len(gs[1]),
                            other=len(gs[0]), contrasts=size, tight=sharp))
    return rows, tagrows


def requests():
    # Complete private histories modulo permutations up to five exchanges.
    for m in (2, 3):
        yield m, "all", canonical(m+2)
    # All three-date prefixes, followed by every data-independent member
    # of a small family of suffixes using old and new sites.
    for m in (4, 7):
        bag = set()
        for prefix in canonical(3):
            # Add two untouched sites before constructing suffixes.
            for offset in range(3):
                w = list(prefix) + [0, 0]
                n = len(w)
                for j in range(4, m+3):
                    a = (j-4+offset) % n
                    b = (a+offset+1) % n
                    assert a != b
                    w[a] |= 1 << j
                    w[b] |= 1 << j
                bag.add(tuple(w))
        yield m, "fixed", sorted(bag)
    for m in (12, 24, 60):
        yield m, "long", list(mc.paired(m+2))


def trial(row, m, private, i, extra):
    schedule = (0, 1, -1, F(1, 3), F(-4, 5))
    noise = tuple(tuple(schedule[(i + 3*j + k) % 5] for k in range(m)) if i % 4 == 3 else
                  tuple(1 if (i % 4 == 1 or (i % 4 == 2 and (k+j) % 2)) else -1
                        for k in range(m)) for j in range(m+2))
    x = F(1, len(row) + extra)
    K = (1, 2, 5, 1, 3)[i % 5]
    t = min(K*x, F(1, 2))/3
    slack = (0, -t/2, x, F(1, 3), F(1), 0, -t/2)[i % 7]
    out = p.simulate(row, m, private, noise, extra, K, slack)
    total = tight = 0
    for actual, bits in zip(out, mc.forward(row, m+2)[1:], strict=True):
        for score, bit in zip(actual, bits + (0,)*int(extra > 0), strict=True):
            val = (2*bit - 1)*score
            assert val >= x*(slack+t)/2
            total += 1
            tight += int(val == x*(slack+t)/2)
    digest = sha256(str((row, noise, m, private, extra, K, slack, out)).encode("ascii")).digest()
    return total, tight, int(slack < 0), digest


def paths(reverse):
    result = []
    tasks = list(requests())
    for m, mode, worlds in (tasks[::-1] if reverse else tasks):
        for private in ((1, 0) if reverse else (0, 1)):
            runs = [(i, w) for i, w in enumerate(worlds)]
            checks = hits = beyond = 0
            hashes = []
            for i, row in (runs[::-1] if reverse else runs):
                extra = (0, 0, 3, 10**27, 23)[i % 5]
                total, tight, over, digest = trial(row, m, private, i, extra)
                checks += total
                hits += tight
                beyond += over
                hashes.append(digest)
            result.append(dict(m=m, dates=m+2, private=private, mode=mode, runs=len(worlds),
                               beyond=beyond, scores=checks, tight=hits,
                               digest=sha256(b"".join(sorted(hashes))).hexdigest()))
    return sorted(result, key=lambda r: (r["m"], r["private"]))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    cli.add_argument("--reverse", action="store_true")
    a = cli.parse_args()
    assert not (a.write and a.reverse)
    start = monotonic()
    panels = (*certificate(a.reverse), paths(a.reverse))
    for name, rows in zip(("spur_end", "spur_tag", "spur_scores"), panels, strict=True):
        table(name, rows, a.write)
        print({k:sum(r[k] for r in rows) for k in rows[0] if k in
               ("relay", "edge", "final", "tight", "contrasts", "runs", "beyond", "scores")})
    print("Seconds", round(monotonic()-start, 3))
