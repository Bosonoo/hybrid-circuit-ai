"""Exact distributions over shared assignments. Only NumPy for bit packing.

A bipartite graph on n+n vertices gives one hidden-state donor per edge.
A perfect matching gives every row and column one common reusable donor.
For each nonedge (i,j), test the combination from i's and j's assigned edges.
An assignment must serve all questions at once. See TRANSVERSAL.md.
"""
from functools import cache
import numpy as np


def blocks(n, edges, reverse=False, cap=1 << 20):
    """Yield (count, edge-membership bitmaps) without keeping all assignments.

    One pass assigns columns to rows. The other assigns rows to columns
    and reverses ordering within each list and degree class.
    """
    assert 1 <= n < 256 and len(set(edges)) == len(edges) and cap > 0
    assert all(0 <= a < n and 0 <= b < n for a, b in edges)
    pairs = [(b, a) if reverse else (a, b) for a, b in edges]
    neighbors = [sum(1 << y for x, y in pairs if x == i) for i in range(n)]
    order = sorted(range(n), key=lambda j: (neighbors[j].bit_count(), -j if reverse else j))
    slots = [neighbors[i] for i in order]
    bits = [(1 << j, j) for j in range(n)]
    if reverse:
        bits.reverse()

    @cache
    def count(mask):
        if not mask:
            return 1
        w = slots[n - mask.bit_count()] & mask
        total = 0
        while w:
            low = w & -w
            total += count(mask ^ low)
            w ^= low
        return total

    def sequences(mask):
        if mask.bit_count() <= 6:
            return short(mask)
        return expand(mask)

    def expand(mask):
        if not mask:
            return ()
        assert 0 < count(mask) <= cap
        w = slots[n - mask.bit_count()] & mask
        children = [(j, mask ^ e) for e, j in bits if e & w and count(mask ^ e)]
        first = b"".join(bytes([j]) * count(m) for j, m in children)
        assert len(first) == count(mask)
        tails = [sequences(m) for j, m in children]
        return (first, *(b"".join(parts) for parts in zip(*tails, strict=True)))

    short = cache(expand)

    def parts(mask, prefix):
        if count(mask) == 0:
            return
        if count(mask) <= cap:
            seq = tuple(bytes([j]) * count(mask) for j in prefix) + sequences(mask)
            assert len(seq) == n and all(len(s) == count(mask) for s in seq)
            yield count(mask), seq
        else:
            w = slots[n - mask.bit_count()] & mask
            for e, j in bits:
                if e & w and count(mask ^ e):
                    yield from parts(mask ^ e, prefix + (j,))

    def compact(m, stack):
        cols = [np.frombuffer(b"".join(rows), np.uint8) for rows in zip(*stack, strict=True)]
        by_row = dict(zip(order, cols, strict=True))
        z = [int.from_bytes(np.packbits(by_row[i] == j, bitorder="little"), "little")
             for i, j in pairs]
        # Each assigned row and column appears exactly once in every selection.
        for side in (0, 1):
            for idx in range(n):
                seen = 0
                for e, edge in enumerate(edges):
                    if edge[side] == idx:
                        assert not seen & z[e]
                        seen |= z[e]
                assert seen == (1 << m)-1
        return m, z

    full = (1 << n)-1
    try:
        pending, used, total = [], 0, 0
        for k, s in parts(full, ()):
            if used+k > cap:
                yield compact(used, pending)
                total += used
                used, pending = 0, []
            pending.append(s)
            used += k
        if used:
            yield compact(used, pending)
            total += used
        assert count(full) == total
    finally:
        count.cache_clear()
        short.cache_clear()


def add(planes, bits):
    """Add a 0/1 observation to many independent integer counters."""
    j = 0
    while bits:
        old = planes[j]
        planes[j] = old ^ bits
        bits &= old
        j += 1


def unpack(planes, m):
    out = np.zeros(m, np.int32)
    for i, value in enumerate(planes):
        if value:
            stripe = np.frombuffer(value.to_bytes((m+7)//8, "little"), np.uint8)
            out |= np.unpackbits(stripe, count=m, bitorder="little").astype(np.int32) << i
    return out


def quantile(weights, p, q):
    """Least integer with cumulative count at least p/q of total."""
    assert 0 < p <= q
    total, c = sum(weights), 0
    for j, w in enumerate(weights):
        c += w
        if c*q >= p*total:
            return j
    raise ArithmeticError("empty distribution")


def describe(hist):
    a, b = hist.shape[0]-1, hist.shape[1]-1
    total = int(hist.sum())
    assert total > 0
    spec = dict(matchings=total)
    for label, wt in (("p", hist.sum(axis=1)), ("r", hist.sum(axis=0))):
        w = wt.tolist()
        places = [k for k, x in enumerate(w) if x]
        spec.update({label+"_sum": sum(k*q for k, q in enumerate(w)), label+"_min": min(places),
                     label+"_med": quantile(w, 1, 2), label+"_max": max(places),
                     label+"_q1": quantile(w, 1, 4), label+"_q3": quantile(w, 3, 4)})
    spec["discordant"] = int(hist[(a*3+3)//4:, :b*3//20+1].sum())
    spec["both90"] = int(hist[(a*9+9)//10:, (b*9+9)//10:].sum())
    return spec

def count_joint(n, edges, targets, prescribed, natural, responses, reverse=False,
                cap=1 << 20, tick=lambda: None):
    """Return joint histograms and the two-donor frequencies.

    targets consists of two lists of pairs. Each row of prescribed is the
    corresponding sequence of taught or reserved labels on their concatenation.
    The count is exact. Ties are the extra class and are not a valid label.
    """
    a, b = map(len, targets)
    coords = list(targets[0])+list(targets[1])
    k, d = len(responses), len(edges)
    assert a and b and k and len(set(coords)) == len(coords) and not set(edges) & set(coords)
    assert all(0 <= i < n and 0 <= j < n for i, j in coords)
    assert prescribed.shape == (k, a+b) and natural.shape == (k, d)
    assert responses.shape == (k, d, d)
    assert np.all((prescribed >= 0) & (prescribed < n))
    for v in (natural, responses):
        assert np.all((v >= 0) & (v <= n)) and v.dtype.kind in "iu"
    assert np.array_equal(natural, responses.diagonal(axis1=1, axis2=2))
    rows = [[e for e, ij in enumerate(edges) if ij[0] == i] for i in range(n)]
    cols = [[e for e, ij in enumerate(edges) if ij[1] == j] for j in range(n)]
    hist = np.zeros((k, a+1, b+1), dtype=np.int64)
    counts = np.zeros((d, d), dtype=np.int64)
    total = 0
    for m, members in blocks(n, edges, reverse, cap):
        total += m
        assert total*(a+b) < 2**62
        tick()
        ps = [[0]*a.bit_length() for _ in range(k)]
        rs = [[0]*b.bit_length() for _ in range(k)]
        full = (1 << m)-1
        for pos in (range(a+b-1, -1, -1) if reverse else range(a+b)):
            if pos % 30 == 0:
                tick()
            i, j = coords[pos]
            take = [(e, f, members[e] & members[f]) for e in rows[i] for f in cols[j]
                    if members[e] and members[f]]
            take = [item for item in take if item[2]]
            assert sum(x.bit_count() for _, _, x in take) == m
            for e, f, x in take:
                counts[e, f] += x.bit_count()
            left, right, bits = zip(*take, strict=True)
            wins = (responses[:, left, right] == prescribed[:, pos, None]).tolist()
            for r, mask in enumerate(wins):
                # Disjoint pairs allow union on the smaller side.
                number = sum(mask)
                if not number:
                    continue
                complement = 2*number > len(mask)
                stripe = full if complement else 0
                for on, block in zip(mask, bits, strict=True):
                    if on != complement:
                        stripe ^= block
                add(ps[r] if pos < a else rs[r], stripe)
            del take, bits
        for r in range(k):
            x, y = unpack(ps[r], m), unpack(rs[r], m)
            assert max(int(x.max())-a, int(y.max())-b) <= 0
            bins = np.bincount(x*(b+1)+y, minlength=(a+1)*(b+1))
            hist[r] += bins.reshape(a+1, b+1)
        del ps, rs, members
    assert total and np.all(hist.sum((1, 2)) == total)
    assert int(counts.sum()) == (a+b)*total
    return hist, counts


def marginals(n, edges, targets, prescribed, natural, responses, rule, hist, counts):
    """Recompute moments and cut counts once per cell, independently of bit planes."""
    a, b = map(len, targets)
    coords = list(targets[0])+list(targets[1])
    index = {p: z for z, p in enumerate(coords)}
    left, right = counts.nonzero()
    mass = counts[left, right]
    which = np.array([index[edges[e][0], edges[f][1]] for e, f in zip(left, right, strict=True)])
    sums = np.zeros(a+b, np.int64)
    np.add.at(sums, which, mass)
    total = int(hist[0].sum())
    assert len(rule) == a+b and np.all(sums == total)
    outputs = []
    for k in range(len(hist)):
        item = describe(hist[k])
        correct = responses[k, left, right] == prescribed[k, which]
        won = np.zeros(a+b, np.int64)
        np.add.at(won, which, mass*correct)
        assert item["p_sum"] == int(won[:a].sum()) and item["r_sum"] == int(won[a:].sum())
        for name, v in (("p", won[:a]), ("r", won[a:])):
            item[name+"_always"] = int((v == total).sum())
            item[name+"_never"] = int((v == 0).sum())
        anti = ((which < a) & (natural[k, left] != prescribed[k, which])
                & (natural[k, right] != prescribed[k, which]))
        exception = anti & (prescribed[k, which] != rule[which])
        for desc, test in (("clean", anti), ("except", exception)):
            item[desc+"_kept"] = len(np.unique(which[test]))
            item[desc+"_obs"] = int(mass[test].sum())
            item[desc+"_hits"] = int(mass[correct & test].sum())
        # A second pass on the donor outcomes uses explicit scalar comparisons.
        check = [0]*4
        for e, f, t, amount in zip(left, right, which, mass, strict=True):
            label = prescribed[k, t]
            if t >= a or label in (natural[k, e], natural[k, f]):
                continue
            hit = int(responses[k, e, f] == label)*int(amount)
            check[0] += int(amount)
            check[1] += hit
            if label != rule[t]:
                check[2] += int(amount)
                check[3] += hit
        assert check == [item[s] for s in ("clean_obs", "clean_hits", "except_obs", "except_hits")]
        outputs.append(item)
    return outputs
