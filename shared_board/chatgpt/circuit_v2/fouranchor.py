"""FOURANCHOR. Explicit three-label counterexamples and sharp families.

Use Python integers only. No LP, learning, optimization, or external data.
Coordinates are mask bits 1, 2, 4 and 8. Score 0 is the original winner.
"""
from fractions import Fraction
from math import lcm
from itertools import product
import argparse
import sys
import time

ZERO = (0, 0, 0, 0, 0)
WORD = {"U": "0210121212122222", "D": "0002221222122212",
        "H": "0112011201120112"}
STRICT = {
    "U": ((4, 11, -5, -6, -7), ZERO, (-12, 28, -8, 11, 11)),
    "D": ((12, 4, -11, -14, -15), ZERO, (-4, 19, -8, 5, 5)),
}
EDGE = ((1, 0, -1, -1, -1), ZERO, (-1, 2, -1, 1, 1))
OUTER = {
    "U": (ZERO, ZERO, (-1, 1, 0, 1, 0)),
    "D": ((1, 0, -1, 0, -1), ZERO, (0, 1, -1, 1, 0)),
}
SUM = ((1, 2, 0), (2, 1, 0), (3, 0, 2), (4, 1, 2), (8, 1, 2), (14, 2, 1))


def features(v):
    return 1, v % 2, v//2 % 2, v//4 % 2, v//8


def evaluate(scores, word, strict=True):
    assert len(word) == 16
    for v, a in enumerate(word):
        z = [sum(i*j for i, j in zip(q, features(v), strict=True)) for q in scores]
        assert all(z[int(a)]-item >= int(strict) for c, item in enumerate(z) if c != int(a))


def cone(tag, u, v):
    """Integer scores. Gaps at zero are 16u and 16v from the root."""
    assert u > 0 and v > u
    if tag == "H":
        return ZERO, (-16*u, 16*u+2, 16*u+2, 0, 0), (-16*v, 16*v+1, 16*v+1, 0, 0)
    a, b = ((4, 16) if tag == "U" else (12, 16))
    x, y = 16*u-a, 16*v-b
    r, s = ((x, y-2*x) if tag == "U" else (y-x, 2*x-y))
    assert min(r, s) >= 0
    out = [tuple(z+r*t+s*w for z, t, w in zip(delta, edge, outer, strict=True))
           for delta, edge, outer in zip(STRICT[tag], EDGE, OUTER[tag], strict=True)]
    return tuple(tuple(v-h for v, h in zip(q, out[0], strict=True)) for q in out)


def verify_local():
    for key, sign in (("U", 1), ("D", -1)):
        a, b, c = STRICT[key]
        assert a[0] > b[0] > c[0]
        evaluate(STRICT[key], WORD[key])
        evaluate(EDGE, WORD[key], False)
        evaluate(OUTER[key], WORD[key], False)
        M = [[0]*5 for _ in range(3)]
        for v, left, right in SUM:
            top, other = (left, right) if sign > 0 else (right, left)
            assert int(WORD[key][v]) == top
            for j, x in enumerate(features(v)):
                M[top][j] += x
                M[other][j] -= x
        assert M == [[sign*x, 0, 0, 0, 0] for x in (-1, 2, -1)]
    for u, v in product(range(1, 19), repeat=2):
        if u >= v:
            continue
        for key in ("H", "U", "D"):
            if key == "U" and v <= 2*u or key == "D" and v >= 2*u:
                continue
            scores = cone(key, u, v)
            assert [s[0] for s in scores] == [0, -16*u, -16*v]
            evaluate(scores, WORD[key])


def ring(n):
    """One directed edge per nonroot symbol. n = number of labels minus one."""
    assert n >= 2
    m = n//2
    return ("U",)*m+("H",)*(n%2)+("D",)*m


def verify_edge(tag, i, g):
    n = len(g)
    a, b = i, (i+1) % n
    if tag == "D":
        a, b = b, a
    scores = [ZERO]+[(-16*x, 0, 0, 0, 0) for x in g]
    scores[0], scores[1+a], scores[1+b] = cone(tag, g[a], g[b])
    assert [s[0] for s in scores] == [0]+[-16*x for x in g]
    word = [(0, 1+a, 1+b)[int(c)] for c in WORD[tag]]
    evaluate(scores, word)


def verify_ring(n):
    tags = ring(n)
    # A common strict order, realized separately on each treatment.
    rank = [min(j, n-j) for j in range(n)]
    ordering = sorted(range(n), key=lambda j: (rank[j], j))
    position = [ordering.index(j) for j in range(n)]
    for i, tag in enumerate(tags):
        gaps = [3**h if tag == "U" else n+h for h in position]
        verify_edge(tag, i, gaps)
    # Strict inequalities along the ring cannot all be satisfied.
    assert tags.count("U") == tags.count("D") > 0
    # Remove any one edge. Give a common vector for all remaining edges.
    ratios = {"U": Fraction(3), "D": Fraction(3, 4), "H": Fraction(2)}
    for omit in range(n):
        h = [Fraction(1) for _ in tags]
        for offset in range(1, n):
            i = (omit+offset) % n
            h[(i+1) % n] = h[i]*ratios[tags[i]]
        d = lcm(*(v.denominator for v in h))
        gaps = [int(x*d) for x in h]
        assert min(gaps) > 0
        for i, tag in enumerate(tags):
            if i != omit:
                verify_edge(tag, i, gaps)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--elapsed", type=int, default=0)
    a = p.parse_args()
    begin = time.monotonic()
    assert __debug__ and sys.flags.isolated and a.elapsed >= 0
    verify_local()
    for k in range(3, 31):
        verify_ring(k-1)
    print("FOURANCHOR 2 words, opposite inequalities verified. Family sizes 2..29 verified.")
    assert time.monotonic()-begin + a.elapsed < 1800


if __name__ == "__main__":
    main()
