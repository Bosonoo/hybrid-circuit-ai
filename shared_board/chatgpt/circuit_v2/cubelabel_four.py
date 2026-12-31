"""Generate a finite certificate for the dimension-four part of CUBELABEL.

The hard cases have eight vertices, affine dimension four and three
classes of size at least two. No machine learning libraries are used.
"""
from collections import Counter
from itertools import combinations, combinations_with_replacement, product
from functools import lru_cache
from pathlib import Path
import argparse
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cubelabel as a

# Scores in +/-1 coordinates. Make coordinate zero the intercept.
WEIGHTS = ((0, 0, 0, 0, 0), (0, 5, -1, -4, -1), (-2, 3, 1, 0, -5))
CLASSES = ((4, 8, 15), (0, 3, 13), (2, 5, 6))
MEETS = (((4, 15), (6, 13)), ((0, 13), (5, 8)), ((2, 5), (3, 4)))


def nine():
    rows = []
    for v in range(16):
        z = [a.inner(w, a.vector(4, v)) for w in WEIGHTS]
        assert z.count(max(z)) == 1
        answer = z.index(max(z))
        observed = [i for i, g in enumerate(CLASSES) if v in g]
        assert not observed or observed == [answer]
        rows.append(dict(index=v, in_nine=int(bool(observed)), target=answer,
                         A=z[0], B=z[1], C=z[2]))
    for j, (side, other) in enumerate(MEETS):
        assert set(side) <= set(CLASSES[j]) and not set(other) & set(CLASSES[j])
        assert set(other) <= set(sum(CLASSES, ()))
        assert list(map(sum, zip(*(a.vector(4, i) for i in side)))) == list(map(
            sum, zip(*(a.vector(4, i) for i in other))))
    return rows


def reps():
    seen = set()
    for points in combinations(range(16), 8):
        if points not in seen:
            block = {tuple(sorted(g[i] for i in points)) for g in a.symmetries(4)}
            assert min(block) == points and not (seen & block)
            seen.update(block)
            yield points, len(block)
    assert len(seen) == 12870


def labels():
    # Sizes must be 2,2,4 or 2,3,3. Order equal sizes by their first member.
    for A in combinations(range(8), 2):
        rem = sorted(set(range(8))-set(A))
        for size in (2, 3):
            for B in combinations(rem, size):
                if (size == 2 and B < A) or (size == 3 and B[0] != rem[0]):
                    continue
                yield "".join("0" if j in A else "1" if j in B else "2" for j in range(8))


def bad(s, word):
    full = sum(1 << v for v in s)
    groups = tuple(sum(1 << v for v, c in zip(s, word) if c == x) for x in "012")
    signs = restricted(full)
    if any(mask in signs for mask in groups):
        return 0
    for i, j in combinations(range(3), 2):
        support = groups[i] | groups[j]
        if groups[i] not in restricted(support):
            return 1
    return 2


@lru_cache(None)
def restricted(mask):
    return frozenset(m & mask for m in a.cuts(4))


@lru_cache(maxsize=16000)
def sums(ws, k):
    d = {}
    for group in combinations_with_replacement(ws, k):
        key = tuple(sum((v >> i) & 1 for v in group) for i in range(4))
        d.setdefault(key, []).append(group)
    return d


def matches(s, left, right, k):
    first = sums(left, k)
    second = sums(right, k)
    for key in sorted(first.keys() & second.keys()):
        for x, y in product(first[key], second[key]):
            yield tuple(x.count(j)-y.count(j) for j in s)


def obstruction(s, word, problem):
    """Rows score zero against every affine rule. Columns sum to zero."""
    groups = [tuple(v for v, z in zip(s, word, strict=True) if z == w) for w in "012"]
    if problem == 1:
        for k in range(2, 9):
            for i, j in combinations(range(3), 2):
                v = next(matches(s, groups[i], groups[j], k), None)
                if v is not None:
                    m = [(0,)*8]*3
                    m[i] = v
                    m[j] = tuple(-q for q in v)
                    return m
    else:
        choices = [set(), set(), set()]
        for k in range(2, 5):
            for j, g in enumerate(groups):
                choices[j].update(matches(s, g, tuple(v for v in s if v not in g), k))
            for x, y in product(sorted(choices[0]), sorted(choices[1])):
                z = tuple(-p-q for p, q in zip(x, y))
                if z in choices[2]:
                    return x, y, z
    raise AssertionError((s, word))


def encode(s):
    return "".join("0123456789abcdef"[j] for j in s)


def generate(reverse, guard):
    orbit, proofs = [], []
    cases = sorted(labels(), reverse=reverse)
    assert len(set(cases)) == len(cases) == 490
    for s, count in sorted(reps(), reverse=reverse):
        guard()
        cases_by_type = Counter()
        for word in cases:
            flag = bad(s, word)
            cases_by_type[flag] += 1
            if not flag:
                continue
            x, y, z = obstruction(s, word, flag)
            size = max(sum(q for q in side if q > 0) for side in (x, y, z))
            proofs.append(dict(points=encode(s), labels=word, classes=flag+1, mass=size,
                               a=".".join(map(str, x)), b=".".join(map(str, y))))
        orbit.append(dict(points=encode(s), size=count, first=cases_by_type[0],
                          pair=cases_by_type[1], three=cases_by_type[2]))
    assert len(orbit) == 74
    return sorted(orbit, key=lambda t:t["points"]), sorted(proofs, key=lambda t:(t["points"], t["labels"]))


def main():
    start = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument("--elapsed", type=int, default=0)
    z = p.parse_args()
    guard = lambda: a.clock(start, z.elapsed)
    guard()
    bits, obs = generate(z.reverse, guard)
    a.table("cuts4", a.cut_table(4), z.write)
    a.table("orbits", bits, z.write)
    a.table("trades", obs, z.write)
    a.table("nine", nine(), z.write)
    guard()
    print(len(bits), "orbits", len(obs), "certificates", Counter((r["classes"], r["mass"]) for r in obs))


if __name__ == "__main__":
    main()
