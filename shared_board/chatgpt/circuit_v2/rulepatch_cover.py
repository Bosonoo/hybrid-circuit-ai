"""RULEPATCH. Joint paired hit counts on every perfect matching.

The inputs are booleans for ordered pairs of sources, not preselected answers.
The last axis change can be independently reversed. Only NumPy is required.
"""
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import transversal_cover as cv


def mask_reduce(w, outcomes, bits, full):
    # Each bit belongs to exactly one selected ordered pair for this target.
    complement = 2 * sum(outcomes) > len(outcomes)
    merged = full if complement else 0
    for ok, b in zip(outcomes, bits, strict=True):
        if ok != complement:
            merged ^= b
    cv.add(w, merged)


def enumerate_scores(n, edges, groups, success, thresholds, shared,
                     reverse=False, cap=2**19, tick=lambda: None):
    """Return histograms, assignment counts for conjunctions and incidences.

    success[r,e,f] says whether trial r is right at (row(e),column(f)).
    Each member of shared is a sequence of trial indices to be passed
    simultaneously with one and the same matching.
    """
    a, b = map(len, groups)
    ka, kb = thresholds
    assert 0 < ka <= a and 0 < kb <= b
    k, d = len(success), len(edges)
    assert success.shape == (k, d, d) and success.dtype == np.bool_
    assert all(q and len(set(q)) == len(q) and min(q) >= 0 and max(q) < k for q in shared)
    coords = list(groups[0])+list(groups[1])
    assert len(set(coords)) == a+b and not set(coords) & set(edges)
    assert all(0 <= i < n and 0 <= j < n for i, j in coords)
    rows = [[e for e, xy in enumerate(edges) if xy[0] == i] for i in range(n)]
    cols = [[e for e, xy in enumerate(edges) if xy[1] == j] for j in range(n)]
    hist = np.zeros((k, a+1, b+1), np.int64)
    count = np.zeros((d, d), np.int64)
    same = np.zeros(len(shared), np.int64)
    total = 0
    for m, used in cv.blocks(n, edges, reverse=reverse, cap=cap):
        total += m
        assert total*n*n < 2**62
        tick()
        full = (1 << m)-1
        # Also include untouched controls outside the two scored panels.
        for e in range(d):
            count[e, e] += used[e].bit_count()
            if used[e]:
                for f in range(e):
                    w = (used[e] & used[f]).bit_count()
                    count[e, f] += w
                    count[f, e] += w
        left = [[0]*a.bit_length() for _ in range(k)]
        right = [[0]*b.bit_length() for _ in range(k)]
        for pos in (reversed(range(a+b)) if reverse else range(a+b)):
            i, j = coords[pos]
            if pos % 30 == 0:
                tick()
            masks = [(e, f, used[e] & used[f]) for e in rows[i] for f in cols[j]
                     if used[e] and used[f]]
            l, r, bits = zip(*(z for z in masks if z[2]), strict=True)
            # Disjointness follows independently on each axis from blocks().
            assert sum(x.bit_count() for x in bits) == m
            for w, valid in zip(left if pos < a else right, success[:, l, r].tolist(), strict=True):
                mask_reduce(w, valid, bits, full)
            del masks, bits
        gates = []
        for r in range(k):
            x, y = cv.unpack(left[r], m), cv.unpack(right[r], m)
            assert x.max() <= a and y.max() <= b
            bins = np.bincount(x*(b+1)+y, minlength=(a+1)*(b+1))
            hist[r] += bins.reshape(a+1, b+1)
            gates.append(int.from_bytes(np.packbits((x >= ka) & (y >= kb), bitorder="little"),
                                        "little"))
        for s, indices in enumerate(shared):
            mask = full
            for z in indices:
                mask &= gates[z]
            same[s] += mask.bit_count()
        del left, right, used
    assert total and np.all(hist.sum((1, 2)) == total)
    assert int(count.sum()) == total*n*n
    assert int(count.trace()) == n*total
    assert np.array_equal(count.sum(0), n*count.diagonal())
    check = np.zeros((n, n), np.int64)
    for e, (i, _) in enumerate(edges):
        for f, (_, j) in enumerate(edges):
            check[i, j] += count[e, f]
    assert np.all(check == total)
    for s, indices in enumerate(shared):
        for z in indices:
            assert same[s] <= hist[z, ka:, kb:].sum()
    # Verify every first moment by weighting ordered pairs instead.
    for p, group in enumerate(groups):
        ok = np.zeros((n, n), bool)
        for i, j in group:
            ok[i, j] = True
        incidence = ok[np.array([e[0] for e in edges])[:, None], [e[1] for e in edges]]
        sums = (success * (incidence * count)).sum((1, 2))
        assert np.array_equal(hist.sum(2-p) @ np.arange(len(group)+1), sums)
    return hist, same, count
