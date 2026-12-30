"""PAIRWIRE. Reuse a digit test on the unresolved classes.

This verifies an extra opportunity to adapt. Exact integer tests of all
closed cutoffs for the first and second observations. All choices in a
cutoff cell prescribe the same subsequent sends. A repeated-class event
is included only when at least one of the sites is already excluded.
"""
import argparse
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations_with_replacement, product
from pathlib import Path
import sys
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pairwire import table
from pairwire_feedback import digits
from pairwire_order import count
from pairwire_precision import nletters

ABSENT = -2     # No second empty mark. The partner is the holder.
OUT = -1        # Already ineligible. A physical participant if marked.


def cells(n, r, part):
    """Available one-use cutoffs, with e counted in each direction."""
    a, b = n+2*(r-1), n+3*(r-1)
    g = r/a
    j = 3*r/b-g
    limit = j + part*(2*g-j)
    assert 0 < j < limit < 2*g
    beta = (limit-j)/g
    q = nletters(beta)
    levels = tuple(Q(101, 100)*beta*(2**i-1) for i in range(q))
    assert q >= 2 and 0 == levels[0] < levels[-1] <= 1
    lows, high = {}, {}
    for i, p in product(range(q), range(-1, q)):
        # Compute tight threshold intervals from the raw corrupted mean.
        clean = (r-r*levels[i])/a if p < 0 else r*(3-levels[i]-levels[p])/b
        top, bottom = clean+limit/2, clean-limit/2
        start, end = (g+limit/2-top)/g, (g+limit/2-bottom)/g
        first = sum(x <= start for x in levels)-1
        last = sum(x <= end for x in levels)-1
        choices = tuple(x for x in range(-1, q)
                        if (x < 0 or end >= levels[x]) and
                        (x == q-1 or start < levels[x+1]))
        assert choices and choices == tuple(range(first, last+1))
        if p < 0:
            assert min(choices) >= i
            lows[i] = choices
        else:
            assert max(choices) <= max(i, p)
            high[i, p] = choices
    return q, lows, high, limit


def first_pairs(n, q, first, lows, high):
    """Fold full first block receipts by participant classes."""
    assert q**(first-1) < n <= q**first

    def label(word, ms):
        if any(a > m for a, m in zip(word, ms)):
            return OUT
        return next((j for j, (a, m) in enumerate(zip(word, ms)) if a < m), first)

    words = [tuple(i//q**j % q for j in range(first)) for i in range(n)]
    assert len(set(words)) == n
    histories = Counter()
    for i, w in enumerate(words):
        for m in product(*(lows[x] for x in w)):
            label_i = label(w, m)
            assert label_i != OUT
            histories[label_i, ABSENT] += 1
        for p in range(i):
            for m in product(*(high[x, y] for x, y in zip(w, words[p]))):
                x, y = label(w, m), label(words[p], m)
                assert x != y or x == OUT
                histories[min(x, y), max(x, y)] += 1
    return histories


def next_cases(x, y, lows, high):
    """A single digit on classes. OUT sites always use digit zero.

    OUT is a local flag, not a public announcement. An OUT site remains
    OUT even if the digit that it sends would pass this second filter.
    """
    def new(v, m):
        if v == OUT or v > m:
            return OUT
        return int(v == m)

    if y == ABSENT:
        assert x >= 0
        for m in lows[x]:
            assert new(x, m) != OUT
            yield new(x, m), ABSENT
    else:
        assert x != y or x == OUT
        for m in high[max(0, x), max(0, y)]:
            yield new(x, m), new(y, m)


def finish(n, r, limit, x, y):
    """Use two complementary singleton supports. Check both receivers."""
    supports = {0: (1, 0), 1: (0, 1), OUT: (1, 1), ABSENT: (0, 0)}
    previous = int(y != ABSENT)
    for site in (x, y):
        if site == OUT:
            assert previous == 1
        elif site != ABSENT:
            j = supports[site].index(0)
            high = previous + supports[x][j] + supports[y][j]
            mean = r*high/(n+(r-1)*high)
            # In the last batch an originally marked holder is light.
            g = r/(n+2*(r-1))
            if previous:
                assert high == 2 and mean-limit/2 > g
            else:
                assert high == 0 and mean+limit/2 < g
    return int(y != ABSENT and OUT not in (x, y))


def check(n, r, part, full):
    q, lows, high, limit = cells(n, r, part)
    k = digits(n, q)
    assert q >= k+1
    # A superset of feasible class pairs. Include all OUT cases.
    tags = [(i, ABSENT) for i in range(k+1)]
    tags += [(i, p) for i, p in combinations_with_replacement(range(-1, k+1), 2)
             if i != p or i == OUT]
    if full:
        hist = first_pairs(n, q, k, lows, high)
        assert set(hist).issubset(tags)
    else:
        hist = Counter()
    branches = visits = both = 0
    for x, y in tags:
        for i, p in next_cases(x, y, lows, high):
            both += finish(n, r, limit, i, p)*hist[x, y]
            branches += 1
            visits += hist[x, y]
    assert not full or visits >= sum(hist.values()) > 0
    return dict(n=n, r=str(r), part=str(part), q=q, k=k, two=k+count(k+1),
                three=k+3, all_first=int(full), classes=len(tags), branches=branches,
                first=sum(hist.values()), paths=visits, both=both)


def main(write, reverse):
    settings = []
    for n, r, part in product((4, 8, 12, 16, 24, 32),
                              (Q(9, 8), Q(3, 2), Q(2)),
                              (Q(1, 64), Q(1, 2), Q(99, 100))):
        q = nletters(3*(r-1)*part/(n+3*(r-1)))
        if q >= digits(n, q)+1:
            settings.append((n, r, part, True))
    for p in (8, 10, 12, 16, 24, 32, 48, 64, 96, 128):
        n = 2**p
        r = Q(2)
        part = 1-Q((n+2)*(n+3), 6*n*n)
        settings.append((n, r, part, p == 8))
    result = [check(*s) for s in (reversed(settings) if reverse else settings)]
    if reverse:
        result.reverse()
    table('cascade', result, write)
    print(result[-10])
    print({k: sum(row[k] for row in result)
           for k in ('all_first', 'classes', 'branches', 'first', 'paths', 'both')})


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true')
    parser.add_argument('--reverse', action='store_true')
    args = parser.parse_args()
    start = monotonic()
    main(args.write, args.reverse)
    print(round(monotonic()-start, 4))
