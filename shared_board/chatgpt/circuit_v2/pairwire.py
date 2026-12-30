"""PAIRWIRE. Independent finite checks for exact exchange through a shared mean.

Only Python's standard library is used. Tests include equality (failure) and
strict interior (success). There is no floating-point optimization.
"""
import argparse
import csv
import hashlib
import io
import itertools as it
import math
from fractions import Fraction as F
from pathlib import Path
import time

BASE = Path(__file__).resolve().parent / "metrics"
SIZES = (4, 5, 6, 8, 12, 24, 48, 96)
RATIOS = (1, 2, 4, 8, 16, 32, 64)
MARKS = ((0, 2), (1, 3))
SCALE = 10**12


def table(name, data, write=False):
    path = BASE / f"pairwire_{name}_001.csv"
    assert path.resolve() == path and path.parent == BASE
    assert data and all(list(r) == list(data[0]) for r in data)
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=list(data[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(data)
    b = buf.getvalue().encode("ascii")
    assert len(b) < 980000 and all("\n" not in str(v) for r in data for v in r.values())
    if write and not path.exists():
        with path.open("xb") as out:
            out.write(b)
    assert path.read_bytes() == b, name
    print(path.name, len(data), hashlib.sha256(b).hexdigest(), flush=True)


def denom(n, r):
    return 2*r+n-2


def signal(numbers, marks, r):
    return sum((r if i in marks else 1)*u for i, u in enumerate(numbers))


def simple(n, r):
    # Numerators are in the D-scaled current. The mark pair 0,1 suffices
    # by equivariance. Weight the n positions, not just the two roles.
    pair = (0, 1)
    d = denom(n, r)
    err = F(r+1, 2)
    inside = F(999, 1000)*err
    means = set()
    tested = 0
    for holder, real in it.product(range(n), (False, True)):
        bit = [int(i == holder) for i in range(n)]
        msg = [x ^ int(i in pair) for i, x in enumerate(bit)]
        sent = signal(msg, pair, r)
        means.add(sent)
        dest = (1-holder if real and holder in pair else holder)
        for sign in (-1, 1):
            sensed = sent + sign*inside
            flip = real and 2*sensed < 3*r+1
            new = [x ^ int(flip and i in pair) for i, x in enumerate(bit)]
            assert sum(new) == 1 and new.index(1) == dest
            tested += 1
    a, b = sorted(means)
    assert a == r and b == 2*r+1 and a+err == b-err
    # Enumerate every binary endpoint for two differing sites, twice.
    # For each given transcript, all other terms cancel.
    totals = []
    for pair in MARKS:
        worst = 0
        for aa, bb, cc, dd in it.product((0, 1), repeat=4):
            one = signal((aa, bb), pair, r)
            two = signal((cc, dd), pair, r)
            assert abs(F(one+two, 2)-one) <= err
            worst = max(worst, abs(one-two))
        totals.append(worst)
    assert totals == [r+1, r+1]
    targets = [0, 1]
    for a1, a2 in MARKS:
        targets = [a2 if k == a1 else a1 if k == a2 else k for k in targets]
    assert targets == [2, 3]
    return dict(n=n, r=r, denominator=d, gap=r+1, arms=tested,
                endpoint=1, upper_corners=32, radius=SCALE*(r+1)//(2*d))


def integer_root(q, length):
    return next(k for k in range(1, q+1) if k**length >= q)


def word(x, k, length):
    return [(x // k**j) % k for j in range(length)]


def code(n, r, known, q, length):
    k = integer_root(q, length)
    d = denom(n, r)
    cap = r+known
    e = F(cap, 2*d*(k-1))
    assert math.ceil(F(cap, d)/(2*e)) == k-1
    assert (k-1)**length < q <= k**length
    noise = F(999, 1000)*e
    assert math.ceil(F(cap, d)/(2*noise)) == k
    zeros = [i % q for i in range(n)]
    book = [word(x, k, length) for x in range(q)]
    count = 0
    sent = {}
    for a, b in it.product(range(q), repeat=2):
        rest = zeros.copy()
        if known:
            rest.remove(a)
            if b not in rest:
                continue
            rest.remove(b)
        else:
            rest = zeros[:n-2]
        line = []
        for j in range(length):
            x = [book[s][j] for s in [a, b, *rest]]
            enc = x[:2]+[known*(k-1-u) for u in x[2:]]
            num = signal(enc, (0, 1), r)
            line.append(num)
            const = known*((n-2)*(k-1)-sum(book[s][j] for s in zeros))
            assert num == const+cap*(x[0]+x[1])
            for i, pm in it.product(range(2), (-1, 1)):
                z = num + pm*noise*d*(k-1) - const - cap*x[i]
                distances = [abs(z-cap*h) for h in range(k)]
                assert distances.count(min(distances)) == 1
                assert distances.index(min(distances)) == x[1-i]
                count += 1
        sent[a, b] = line
    own = 2 if q >= 3 else 0
    gaps = [abs(v-w) for v, w in zip(sent[own, 0], sent[own, 1], strict=True)]
    assert F(max(gaps), d*(k-1)) == 2*e and sum(t > 0 for t in gaps) == 1
    return dict(n=n, r=r, known=known, symbols=q, channels=length, base=k,
                receivers=count, pairs=len(sent), limit_num=e.numerator, limit_den=e.denominator,
                at_limit=(k-1)**length, ambiguous=1)


def packing(r, known, k):
    # Unit grid spacing. Enumerate admissible effective signals including
    # every sender bystander combination. Graph edges mean confusion.
    g = k-1
    vals = sorted({r*a-known*b for a, b in it.product(range(g+1), repeat=2)})
    total = (r+known)*g
    assert vals[-1]-vals[0] == total
    # Check every nonempty subset of attainable values, independent of
    # the ceil formula or any prescribed choice of their order.
    inside = exact = 0
    for size in range(1, len(vals)+1):
        for picked in it.combinations(vals, size):
            minimum = min((b-a for a, b in it.pairwise(picked)), default=10**6)
            if minimum > r+known:
                exact = size
            if 1000*minimum > 999*(r+known):
                inside = size
    assert inside == k and exact <= k-1
    return dict(r=r, known=known, k=k, distinct=len(vals),
                subsets=2**len(vals)-1, inside=inside, exact=exact,
                continuous_at_limit=k-1)


def gap(n, weights, all_messages=False):
    h, u, b, c = weights
    a = (h, 0, b, (n-2)*c)
    z = (0, u, 2*b, (n-3)*c)
    da, dz = sum(a), sum(z)
    differences = [x*dz-y*da for x, y in zip(a, z)]
    amount, common = sum(max(0, x) for x in differences), da*dz
    if all_messages:
        # Expand the two channel laws directly for all 16 bit messages.
        hits = []
        for f, g, s, t in it.product((0, 1), repeat=4):
            left = f*h + b*s + t*(n-2)*c
            right = g*u + 2*b*s + t*(n-3)*c
            hits.append(left*dz - right*da)
        assert max(hits) == -min(hits) == amount
    return amount, common


def closed(n, r):
    # Return u, v, w for the exact optimum (u - 2 sqrt(v))/w.
    k, t = r+n-2, n-3
    if r == 1 or k >= 2*t:
        return "low", r+1, 0, r+n-1
    if 2*t*(k+r)**2 >= k*(k-1+2*r)**2:
        return "high", r*(3*r+2*n-3), 0, (2*r+n-2)*(3*r+n-3)
    return "middle", 2*k+t, 2*k*t, k+1


def gap_floor(u, v, w, unit=SCALE):
    # Greatest integer at most unit*(u-2 sqrt(v))/w, exact at square v.
    return (u*unit-math.isqrt(4*v*unit**2)-
            int(math.isqrt(4*v*unit**2)**2 != 4*v*unit**2))//w


def f(n, r, b):
    return F(r+2*b, r+2*b+n-3) - F(b, r+b+n-2)

def adaptive(n, r, reverse):
    best, den = -1, 1
    every = n <= 10 and r <= 6
    axis = range(1, r+1)
    for w in it.product(axis[::-1] if reverse else axis, repeat=4):
        x, y = gap(n, w, every)
        if x*den > y*best:
            best, den = x, y
    best = F(best, den)
    assert best == max(f(n, r, j) for j in axis)
    location, u, v, w = closed(n, r)
    assert u-w*best >= 0 and (u-w*best)**2 >= 4*v
    # Independent bisection on the sign of f' with no square roots.
    lo, hi = F(1), F(r)
    for _ in range(95):
        mid = (lo+hi)/2
        if 2*(n-3)*(r+mid+n-2)**2 > (r+n-2)*(r+2*mid+n-3)**2:
            lo = mid
        else:
            hi = mid
    test = (lo+hi)/2
    exact = f(n, r, test)
    bound = gap_floor(u, v, w)
    assert bound-1 <= int(SCALE*exact) <= bound
    assert (u-w*exact)**2 >= 4*v and u >= w*exact
    assert hi-lo < F(1, 10**24)
    # The two normalized means here use the complementary message to the
    # indicator that marks a conflict between occupancy and participation.
    positive = F(r+n-2, r+test+n-2)
    negative = F(n-3, r+2*test+n-3)
    assert positive-negative == exact
    for observed, truth in ((positive, True), (negative, False)):
        for sign in (-1, 1):
            assert (2*observed + F(sign*999, 1000)*exact > positive+negative) == truth
    assert positive-exact/2 == negative+exact/2
    fixed = F(r+1, denom(n, r))
    assert (best > fixed) == (r > 1)
    return dict(n=n, R=r, found=location, u=u, v=v, w=w, fixed=int(SCALE*fixed),
                integer=int(SCALE*best), optimal=bound,
                endpoint=int((f(n,r,r)>f(n,r,1))-(f(n,r,r)<f(n,r,1))),
                weight_trials=r**4, patterns=16*r**4*int(every))


def grade(reverse=False):
    def ordered(items):
        items = list(items)
        return items[::-1] if reverse else items

    binary = [simple(n, r) for n, r in ordered(it.product(SIZES, RATIOS))]
    packs = [packing(*q) for q in ordered(it.product((1,2,3), (0,1), (2,3,4)))]
    symbols = [code(n, r, known, q, length) for n, r, known, q, length in ordered(
        it.product((4,5,6,8), (1,2,4,8), (0,1), range(2,10), range(1,4)))
               if not known or q <= n]
    gains = [adaptive(n, r, reverse) for n, r in ordered(it.product(range(4,33),range(1,13)))]
    assert {v["found"] for v in gains} == {"low", "middle", "high"}
    assert {v["endpoint"] for v in gains if v["R"]==3} >= {1,-1}
    tables = dict(bit=binary, symbols=symbols, packing=packs, attention=gains)
    return {k:ordered(v) for k,v in tables.items()}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    t0 = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--write", action="store_true")
    a = parser.parse_args()
    assert not (a.reverse and a.write)
    result = grade(a.reverse)
    for tag, records in result.items():
        table(tag, records, a.write)
    print("Total seconds", round(time.monotonic()-t0, 4))
