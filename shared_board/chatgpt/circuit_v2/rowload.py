"""ROWLOAD lower bounds for a shared, linear, simplex readout.

Input is (positive lower before, negative upper after) for each lost word.
Use unscaled score units throughout. A zero carry is always above threshold if
threshold < 1. Supply only distinct outputs differing at a required position.
"""
from fractions import Fraction as F
from itertools import combinations
from math import ceil
from pathlib import Path
from collections import Counter
import argparse
import csv
from io import StringIO
import sys
from hashlib import sha256

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import readcone as rc

CUTS = (0, 25, 50, 75)
GAIN = 12
PAD = F(1, 1_000_000)           # conservative per endpoint, in logit units
SLACK = F(1, 100)               # pointwise update tolerance, in logit units
STRICT = F(1, 100_000)


def number(x):
    return F(str(x))


def mass(lower, upper, cut, error=SLACK, g=GAIN):
    """Minimum old witness mass on H = {i: replacement_i > cut}."""
    if not (g > 0 and 0 < lower <= g and -g <= upper < 0 and
            0 <= cut < 1 and error >= 0):
        raise ValueError("bad margin, disturbance, gain or threshold")
    # On every row outside H a single dual mixture of rivals has an old
    # weighted advantage for the target of at most b.
    b = (g*cut + upper + error) / (1-cut)
    if b >= lower:
        return F(0)
    return (lower-b)/(g-b)


def packing(pairs, cut, error=SLACK, g=GAIN):
    """Ceiling of a valid lower bound over all subsets of lost targets.

    Row score differences are in [-g,g]. Each pair of distinct targets has
    opposite inequalities for some symbol pair, including an early stop.
    """
    rows = [(number(a), number(b)) for a, b in pairs]
    cut, error, g = map(number, (cut, error, g))
    need = [mass(l, u, cut, error, g) for l, u in rows]
    low = F(0)
    for k in range(1, len(rows)+1):
        for group in combinations(range(len(rows)), k):
            total = sum(need[i] for i in group)
            for a, b in combinations(group, 2):
                total -= 1 - (rows[a][0]+rows[b][0])/(2*g)
            low = max(low, total)
    return ceil(low)


def strict_pairs(old, new):
    if len(old) != len(new):
        raise ValueError("unaligned histories")
    return [(min(F(GAIN), number(a)-PAD), max(-F(GAIN), number(b)+PAD))
            for a, b in zip(old, new) if number(a) > STRICT and number(b) < -STRICT]


def one(old, new):
    pairs = strict_pairs(old, new)
    rows = [packing(pairs, F(x, 100)) for x in CUTS]
    assert len(pairs) >= rows[0] and rows == sorted(rows, reverse=True)
    return rows


def historical(t):
    # The original generator supplies a length-matched permutation of 3
    # different words per branch triplet. Regenerate via readcone.py --deck.
    for z in rc.get("foothold_receipts"):
        assert float(z["initial_drift"]) == 0.
    raw = []
    sums = []
    for f, seed in sorted({k[:2] for k in t}):
        old, new = t[f, seed, "account"], t[f, seed, "gap"]
        tmp = []
        for j, side in sorted({a[:2] for a in rc.CELLS}):
            lo = [old[j, side, k]["lower"] for k in range(3)]
            hi = [new[j, side, k]["upper"] for k in range(3)]
            counts = one(lo, hi)
            tmp.append(counts)
            raw.append(dict(family=f, seed=seed, pair=j, side=side, lost=len(strict_pairs(lo, hi)),
                            **dict(zip(("gt"+str(c) for c in CUTS), counts))))
        for cut, v in zip(CUTS, zip(*tmp)):
            h = Counter(v)
            assert sum(h.values()) == 96
            sums.append(dict(family=f, seed=seed, percent=cut, zero=h[0], one=h[1], two=h[2],
                             three=h[3], at_least_two=h[2]+h[3], total_lower=sum(v)))
    return dict(history=raw, bounds=sums)


def csv_file(rows, dest, write=False):
    s = StringIO(newline="")
    w = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    b = s.getvalue().encode()
    if write and not dest.exists():
        with dest.open("xb") as fd:
            fd.write(b)
    assert dest.read_bytes().replace(b"\r\n", b"\n") == b, dest.name
    print(dest.name, len(rows), sha256(b).hexdigest())


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    opt = p.parse_args()
    rc.verify_metadata()
    rows = rc.records()
    rc.regrade(rows)
    t = historical(rows)
    assert t == historical(rc.records(True))
    for key, values in t.items():
        csv_file(values, rc.DATA / f"rowload_{key}_001.csv", opt.write)


if __name__ == "__main__":
    main()
