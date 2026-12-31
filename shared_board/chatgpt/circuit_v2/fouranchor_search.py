"""Ancillary record of an unsuccessful random search. No theorem relies on it.

Replay original stopping indices instead of 44 seconds per alphabet. Distinct
counts below use this exact sample, score distribution, tie exclusions, and
order of pivots. The decision sought was one particular sign on the first
failure among weak lifts of all initial segments of the ranked intercepts.
An absence of hits does not bound the possible cones.
"""
import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oneanchor_solve as lp

SIZES = {3: (115840, 22625), 4: (61312, 11864), 5: (75904, 5303), 6: (98048, 1952)}


def score(coeff, mask):
    return coeff[0] + sum(x for j, x in enumerate(coeff[1:]) if mask >> j & 1)


def winners(coeff):
    rows = list(zip(*[[score(a, j) for j in range(16)] for a in coeff], strict=True))
    if all(v.count(max(v)) == 1 for v in rows):
        return tuple(v.index(max(v)) for v in rows)
    return ()


def failure(w, intercept):
    A, P, _ = lp.scheme(w, 4)
    h = [intercept[0]-x for x in intercept[1:]]
    rhs = [-lp.dot(d, h) for d in P]
    d, p = lp.solve(A, rhs)
    if d < 0:
        return tuple(lp.dot(p, col) for col in zip(*P, strict=True))


def draw(k, rng):
    gaps = sorted(rng.sample(range(1, 31), k-1))
    if rng.random() < .65:
        gaps = [1] + sorted(rng.sample(range(3, 31), k-2))
    return tuple(tuple([-8*t-j] + [8*rng.randint(-27, 27) for _ in range(4)])
                 for j, t in enumerate([0]+gaps))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--elapsed", type=int, default=0)
    a = p.parse_args()
    assert __debug__ and sys.flags.isolated and a.elapsed >= 0
    start = time.monotonic()
    for k, (count, total) in SIZES.items():
        rng, seen = random.Random(827701+k), set()
        for j in range(count):
            if j % 128 == 0:
                assert time.monotonic()-start + a.elapsed < 1790
            w = winners(draw(k, rng))
            if w in seen or len(set(w)) < k:
                continue
            seen.add(w)
            for i in range(k-1):
                weights = failure(w, tuple(int(q <= i) for q in range(k)))
                if weights is None:
                    continue
                h = [-sum(weights), *weights]
                assert next(x for x in h if x) < 0
                break
        print(k, count, len(seen), round(time.monotonic()-start, 2), flush=True)
        assert len(seen) == total


if __name__ == "__main__":
    main()
