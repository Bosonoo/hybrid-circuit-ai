"""TILTSTAIR. Tests on finite grids and comparisons of the analytic candidates."""
from pathlib import Path
from collections import defaultdict, Counter
from hashlib import sha256
from math import comb
import argparse
import io
import csv
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tiltstair as s


def order(col, reverse):
    return list(reversed(col)) if reverse else list(col)


def digest(items):
    return sha256(repr(sorted(items)).encode("ascii")).hexdigest()


def store(label, rows, keys, write):
    z = io.StringIO()
    rows.sort(key=lambda q: tuple(q[k] for k in keys))
    assert rows and len({tuple(q[k] for k in keys) for q in rows}) == len(rows)
    w = csv.DictWriter(z, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    raw = z.getvalue().encode("ascii")
    assert len(raw) < 950000
    p = HERE/"metrics"/("tiltcut_stair_"+label+"_001.csv")
    if write and not p.exists():
        with p.open("xb") as out:
            out.write(raw)
    assert p.read_bytes() == raw
    print(p.name, len(rows), sha256(raw).hexdigest(), flush=True)


def sweep(n, d, reverse, tick):
    records = defaultdict(list)
    cats = ("below", "shape", "above", "overlap")
    explicit = []
    total = 0
    for h in s.grid(n, d, reverse):
        total += 1
        if total % 500 == 0:
            tick()
        m = s.choose_ways(h) if reverse else s.ways(h)
        assert m == (s.ways(h) if reverse else s.choose_ways(h))
        r = m.bit_length()-1
        if m > 4*n or n < r+5:
            continue
        peak, ix, _ = s.candidates(n, m, reverse)
        value = s.answer(h, reverse)
        cmp = s.compare(value, peak)
        kind = cats[0] if cmp == -1 else cats[2] if cmp == 1 else cats[3]
        if len(ix) == 1 and h == s.pattern(n, m, ix[0], d):
            assert cmp == 0
            kind = cats[1]
        if kind in cats[2:]:
            explicit.append(dict(d=d, n=n, m=m, shape=".".join(map(str, h)),
                                 status=kind, low=s.decimal(value).low, high=s.decimal(value).high))
        records[m].append((h, kind, *s.decimal(value)))
    assert total == comb(n+d, d)
    out = []
    for m, items in records.items():
        assert len({t[0] for t in items}) == len(items)
        count = Counter(t[1] for t in items)
        p, ix, _ = s.candidates(n, m, reverse)
        out.append(dict(d=d, n=n, m=m, shapes=len(items), **{k: count[k] for k in cats},
                        mask=sum(1 << b for b in ix), best_low=max(t[2] for t in items),
                        best_high=max(t[3] for t in items), target_low=s.decimal(p).low,
                        target_high=s.decimal(p).high, sha256=digest(items)))
    return total, out, explicit


def testsizes():
    pairs = set()
    for m in range(1, 513):
        r = m.bit_length()-1
        for n in (s.up(m, 8), s.up(m, 2), s.up(3*m, 4), s.up(5*m, 4), s.up(11*m, 8),
                  m-1, m, 2*m, 8*m+r+1, 12*m):
            if n >= r+5:
                pairs.add((n, m))
    return sorted(pairs)


def comparison(n, m, reverse):
    r = m.bit_length()-1
    best, ix, vals = s.candidates(n, m, reverse)
    for u in vals:
        assert s.decimal(u).high-s.decimal(u).low <= 2
    winner = ix[0] if len(ix) == 1 else -1
    predicted = 0
    for i in range(r+1):
        mult = 1 << i
        a, b = mult*n, m
        # Leading score, with only powers of two and the face compared below.
        if min(a, b)*max(n << predicted, m) > max(a, b)*min(n << predicted, m):
            predicted = i
    # e lies strictly between these two rational constants by its factorial
    # series (also checked below). Predict a branch only on strict separation.
    w = n << predicted
    left = m*min(w, m)
    right = (4 << r)*max(w, m)
    el, eh = 2718281828459045235, 2718281828459045236
    guess = predicted if el*left > 10**18*right else r if eh*left < 10**18*right else -1
    lo, hi = s.decimal(best)
    return dict(m=m, n=n, r=r, terms=len(vals), finite=int(n-r-1 >= 8*m),
                mask=sum(1 << b for b in ix), winner=winner, leading=guess,
                joint=int(guess == winner and guess >= 0), top_low=lo, top_high=hi,
                single_low=s.decimal(vals[0]).low, single_high=s.decimal(vals[0]).high,
                face_low=s.decimal(vals[r]).low, face_high=s.decimal(vals[r]).high)


def e_check():
    import math
    from fractions import Fraction as F
    x = sum(F(1, math.factorial(j)) for j in range(24))
    assert F(2718281828459045235, 10**18) < x
    assert x+F(2, math.factorial(24)) < F(2718281828459045236, 10**18)


def crossing(m, reverse):
    """B(0)/F decreases for n>=m-1 here. See TILTSTAIR_PROOF.md."""
    r = m.bit_length()-1
    assert m >= 24 and m-2-r >= 6
    def test(n):
        a = s.answer(s.pattern(n, m, 0), reverse)
        f = s.answer(s.pattern(n, m, r), reverse)
        if n <= 7000:
            exact = s.face(n, m)
            assert s.compare(f, exact) == 0
            f = exact
        ans = s.compare(f, a)
        assert ans
        return ans, s.decimal(f), s.decimal(a)

    low, high = m-2, 8*m+r+1
    assert test(high)[0] == 1
    while high > low+1:
        mid = (low+high+int(reverse))//2
        if test(mid)[0] == 1:
            high = mid
        else:
            low = mid
    rows = []
    for n in order([low, high, high+1], reverse):
        ans, f, a = test(n)
        assert n < m-1 or (ans == 1) == (n >= high)
        rows.append(dict(m=m, r=r, n=n, switch=high, index=n-high, range_ok=int(n >= m-1),
                         face_above=int(ans > 0), face_low=f.low, face_high=f.high,
                         single_low=a.low, single_high=a.high))
    return rows


def main(reverse=False, write=False):
    assert __debug__ and not (reverse and write)
    t = time.monotonic()
    def tick():
        if time.monotonic()-t > 900:
            raise TimeoutError("Finite check limit")

    e_check()
    result = {}
    for which in order(["costs", "caps", "switch"], reverse):
        rows = []
        if which == "costs":
            total = 0
            more = []
            for d, n in order([(4, n) for n in range(5, 18)]+[(8, 8)], reverse):
                number, summaries, extras = sweep(n, d, reverse, tick)
                total += number
                rows.extend(summaries)
                more.extend(extras)
                print("Grid", d, n, number, len(extras), round(time.monotonic()-t, 2), flush=True)
            result["costs"] = rows, ("d", "n", "m")
            if more:
                result["details"] = more, ("d","n","m","shape")
            print("Generated", total,
                  {z: sum(v[z] for v in rows) for z in ("shapes","below","shape","above","overlap")})
        elif which == "caps":
            for n, m in order(testsizes(), reverse):
                tick()
                rows.append(comparison(n, m, reverse))
            print("Candidates", len(rows), "terms", sum(v["terms"] for v in rows),
                  "unresolved", sum(v["winner"] < 0 for v in rows),
                  "finite", sum(v["finite"] for v in rows),
                  "finite exceptions", sum(v["finite"] and v["winner"] != v["r"] for v in rows),
                  "leading disagreement", sum(1-v["joint"] for v in rows),
                  "beyond both", sum(v["winner"] not in (0,v["r"]) for v in rows))
            result["caps"] = rows, ("m","n")
        else:
            for j in order(range(3, 19), reverse):
                for m in order((3 << j, (4 << j)-1), reverse):
                    tick()
                    rows.extend(crossing(m, reverse))
            result["switch"] = rows, ("m","n")
        print(which, round(time.monotonic()-t, 2), flush=True)
    tick()
    for name, (rows, keys) in sorted(result.items()):
        store(name, rows, keys, write)
    tick()
    print("Seconds", time.monotonic()-t)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="only for initial record")
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    main(args.reverse, args.write)
