"""Two-colour certificates for a single exception to cyclic addition.

No fitting or logits. A cycle is oriented from the exception to the ordinary
edge on the same row. Indices refer to positions in the original table deck.
"""
from collections import Counter
from math import isqrt
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rulepatchr_cases as task


def geometric(prime, cells, rows, columns, special, pivot, a):
    """Solve the alternating-sum constraint, then construct each orbit."""
    p = prime
    assert p >= 3 and all(p % x for x in range(2, isqrt(p)+1))
    assert len(cells) == p*p and len(set(special)) == len(special) and pivot in special
    assert set(rows) == set(columns) == set(range(p))
    where = {(i, j): k for k, (i,j,_) in enumerate(cells)}
    assert len(where) == len(cells)
    by_offset = {columns[j]: j for j in range(p)}
    for x in range(p):
        for y in range(p):
            assert cells[where[rows[x], by_offset[y]]][2] == rows[(x+y) % p]
    r,c,u = cells[pivot]
    first = rows.index(r)
    out = rows.index(a)
    original = rows.index(u)
    assert original != out
    candidates = {}
    for half in range(2, p):
        # b names a latent residue until the very last lookup.
        b = (out + (original-out) * pow(half, -1, p)) % p
        assert b not in (out,original)
        path = [pivot]
        for step in range(half):
            x = (first + step*(out-b)) % p
            j = by_offset[(b-x) % p]
            path.append(where[rows[x], j])
            if step+1 < half:
                path.append(where[rows[(x+out-b) % p], j])
        assert j == c and not (len(path) % 2)
        assert len(set(path)) == 2*half
        assert all(cells[k][2] == (rows[b] if i%2 else a)
                   for i,k in enumerate(path) if i)
        assert rows[b] not in candidates
        candidates[rows[b]] = tuple(path)
    assert set(candidates) == set(rows) - {u,a}
    return candidates


def search(cells, allowed, pivot, a, reverse=False):
    """Follow the two colours directly, knowing no group coordinates.

    'allowed' contains only clean cells. The changed cell is added separately.
    Hop along the row first, then down a column. Stop at the pivot column.
    """
    assert pivot not in allowed and a != cells[pivot][2]
    row, col = {}, {}
    for k in sorted(allowed, reverse=reverse):
        i,j,z = cells[k]
        assert (i,z) not in row and (j,z) not in col
        row[i,z] = col[j,z] = k
    r,c,_ = cells[pivot]
    candidates = {}
    for b in sorted({cells[k][2] for k in allowed} - {a}, reverse=reverse):
        i = r
        path = [pivot]
        seen_rows, seen_cols = {r}, set()
        while (i,b) in row:
            k = row[i,b]
            j = cells[k][1]
            if j in seen_cols:
                break
            seen_cols.add(j)
            path.append(k)
            if j == c:
                assert len(path) >= 4
                candidates[b] = tuple(path)
                break
            if (j,a) not in col:
                break
            k = col[j,a]
            i = cells[k][0]
            if i in seen_rows:
                break
            seen_rows.add(i)
            path.append(k)
    return candidates


def certify(cells, allowed, a, b, path):
    """Check simple cycle, alternating symbols and cancellation explicitly."""
    assert len(path) >= 4 and len(path)%2 == 0 and len(set(path)) == len(path)
    assert path[0] not in allowed and set(path[1:]) <= set(allowed)
    assert a != b and cells[path[0]][2] != a
    assert all(cells[k][2] == (b if i%2 else a) for i,k in enumerate(path) if i)
    for d in (0,1):
        counts = [Counter(cells[k][d] for k in path[t::2]) for t in (0,1)]
        assert counts[0] == counts[1] and set(counts[0].values()) == {1}
        assert all(cells[path[q]][d] == cells[path[(q+1)%len(path)]][d]
                   for q in range(d,len(path),2))


def candidate_sets(table, reverse=False):
    cells = task.full(table)
    pri, left, right, _ = task.assignment(table)
    p = task.COUNT
    gen = random.Random(table)
    rows, columns = gen.sample(range(p), p), gen.sample(range(p), p)
    clean = set(range(300))-set(pri)
    assert len(clean) == 277
    items = {}
    for role, y in (("left",left),("right",right)):
        for i, a in sorted(zip(pri,y,strict=True), reverse=reverse):
            whole = geometric(p, cells, rows, columns, pri, i, a)
            assert whole == search(cells, set(range(p*p))-{i}, i, a, reverse)
            for b,path in whole.items():
                certify(cells, set(range(p*p))-{i},a,b,path)
            chosen = {b:path for b,path in whole.items() if set(path[1:]) <= clean}
            assert chosen == search(cells, clean, i, a, reverse)
            for b, path in chosen.items():
                certify(cells, clean, a, b, path)
                items[role,i,b] = (a, path)
    return items


def eligibility(reverse=False):
    trials = {}
    for t in sorted(task.TABLES,reverse=reverse):
        trials[t] = candidate_sets(t,reverse)
    return trials


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    first = eligibility()
    assert first == eligibility(True)
    for t, trial in first.items():
        for side in ("left","right"):
            paths = [v for (s,_,_),(_,v) in trial.items() if s == side]
            print(t, side, "eligible pivots", len({p[0] for p in paths}),
                  "cycles by length", dict(sorted(Counter(map(len,paths)).items())))
