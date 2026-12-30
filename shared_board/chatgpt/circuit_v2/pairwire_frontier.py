"""PAIRWIRE. Exact arithmetic for the fixed-budget comparison.

An outward iteration certifies b without the explosive growth of exact
rational denominators. The lower track is an actual strict chain. The
upper track, including the last comparison with zero, is an impossibility
bound. The 3-use program enumerates first-use closed error cells. No fit.
"""
import argparse
from collections import Counter
from fractions import Fraction as Q
from math import comb
from pathlib import Path
import sys
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pairwire import table
from pairwire_length import setup, plan, predecessor, gap, width
from pairwire_cascade import cells
from pairwire_precision import nletters
from pairwire_feedback import digits
from pairwire_order import count


def certified(n, r, level, bits):
    """Outward rounded images. None requests finer arithmetic."""
    assert 2 <= bits <= 16384
    m = 1 << bits
    lower = upper = r
    chain = [lower]
    while True:
        lo = predecessor(n, r, level, lower)
        hi = predecessor(n, r, level, upper)
        assert lo <= hi
        if hi <= 0:
            return chain[::-1]
        if lo <= 0:
            return None
        u = Q((m*lo.numerator-1)//lo.denominator, m)
        v = Q(-((-m*hi.numerator)//hi.denominator), m)
        assert 0 <= u < lo <= hi <= v and v-hi < Q(1, m)
        assert gap(n, r, lower, u) > level
        if v >= upper or not u:
            return None
        lower, upper = u, v
        chain.append(lower)
        if len(chain) > 10000:
            raise ArithmeticError("Numerical test envelope exceeded")


def certify(n, r, power):
    j, g = setup(n, r)
    level = j+r*(r-1)/(n*n*2**power)
    assert j < level < g
    bits = power + 32
    for _ in range(4):
        levels = certified(n, r, level, bits)
        if levels is not None:
            break
        bits *= 2
    assert levels and len(levels) >= 2
    # A separate dyadic width. Direct fractions are feasible at low b.
    again = certified(n, r, level, bits+89)
    b = len(levels)
    assert len(again) == b
    if b <= 10 and b < n:
        exact, _, _ = plan(n, r, level)
        assert len(exact) == b
    q = nletters((level-j)/(g/2))
    return b, q, levels, level, bits


def middle(b, d):
    """Inclusion-exclusion without evaluating all coefficients."""
    h = d*(b-1)//2
    v = sum((-1)**i*comb(d, i)*comb(h-i*b+d-1, d-1)
            for i in range(h//b+1))
    if b <= 30:
        assert v == width(b, d)
    return v


def bounds(n, r, power):
    b, q, _, level, bits = certify(n, r, power)
    d = 2
    while middle(b, d) < n:
        d += 1
    assert middle(b, d-1) < n
    k = digits(n, q)
    options = [d, k+count(k+1)]
    if k+1 <= q:
        options.append(k+3)
    t = next((t for t in range(k+1) if b >= t+(n+q**t-1)//q**t), -1)
    if t >= 0:
        options.append(t+2)
    low = 2 if b >= n else 3
    assert min(options) >= low
    return dict(n=n, r=str(r), p=power, bits=bits, b=b, q=q, fixed=d,
                first=t, lower=low, upper=min(options), sharp=int(low == min(options)))


def three(n, r, power):
    """Use one address digit with repeats, then two incomparable digits."""
    j, g = setup(n, r)
    b, q, levels, target, _ = certify(n, r, power)
    h = (n+q-1)//q
    assert h+1 <= b < n
    size, lows, high, limit = cells(n, r, (target-j)/(g-j))
    assert q == size and target == limit
    # Class zero is the strict digit. 1..h count equal-digit occurrences.
    def role(i, m):
        letter = i % q
        if letter > m:
            return -1
        if letter < m:
            return 0
        return 1+i//q

    sent = [(levels[i], levels[-1-i]) for i in range(h+1)]
    sent.append((levels[0], levels[0]))
    covered = Counter()
    a = total = asked = 0
    for i in range(n):
        for m in lows[i % q]:
            x = role(i, m)
            assert 0 <= x <= h
            # With just one marked empty, both columns have clean
            # value m(s). The maximum noisy value meets the threshold.
            for s in sent[x]:
                clean = (r-s)/(n-2+r+max(1, r-s))
                assert clean == (r-s)/(n+2*(r-1)-min(s, r-1))
            a += 1
        for p in range(i):
            for m in high[i % q, p % q]:
                total += 1
                x, y = role(i, m), role(p, m)
                assert x != y or x < 0
                for me, other in ((x, y), (y, x)):
                    if me >= 0:
                        covered[me, other] += 1
                        asked += 1
    assert asked == sum(covered.values())
    # Test all possible comparisons as well as the reachable pairs.
    for x in range(h+1):
        for y in range(-1, h+1):
            if x != y:
                checks = [gap(n, r, s, t) > target
                          for s, t in zip(sent[x], sent[y])]
                assert any(checks)
    for x, y in covered:
        assert x != y and 0 <= x <= h and -1 <= y <= h
        assert max(gap(n, r, s, t) for s, t in zip(sent[x], sent[y])) > target
    return dict(n=n, r=str(r), p=power, q=q, b=b, copies=h,
                fixed=bounds(n, r, power)["fixed"], active=a, passive=total,
                queries=asked, pairs=len(covered), possible=(h+1)**2)


def run(write, reverse):
    choices = [(128, Q(9, 8)), (200, Q(2)), (256, Q(2)), (512, Q(4))]
    suite = [(n, r, p) for n, r in choices
             for p in (0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 48, 56, 64,
                       80, 96, 100, 104, 128, 256, 512, 1024, 1280, 1400, 1440,
                       1450, 1480, 1500, 1600, 1800, 2048, 3072)]
    check = [(128, Q(9, 8), 40), (200, Q(2), 40), (256, Q(2), 40),
             (256, Q(2), 64), (256, Q(2), 128), (512, Q(4), 80)]
    for name, fn, items in (("map", bounds, suite), ("three", three, check)):
        result = [fn(*arg) for arg in (reversed(items) if reverse else items)]
        if reverse:
            result.reverse()
        table("frontier_"+name, result, write)
        if name == "map":
            print(Counter((r["lower"], r["sharp"]) for r in result))
        else:
            print({k: sum(row[k] for row in result)
                   for k in ("active", "passive", "queries", "pairs")})


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    start = monotonic()
    run(args.write, args.reverse)
    print(round(monotonic()-start, 4))
