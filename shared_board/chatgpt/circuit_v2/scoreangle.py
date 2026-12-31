"""SCOREANGLE. Four fixed rivals, d=3. No numerical eigensolver."""
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path
from statistics import median
import argparse
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scorehull as h
from scorehull import c, s, r

I = (0, 1, 2)
UNIT = 1 << 96
TEST = (10000, 1000, 100)
NAME = "scoreangle"


def check_time(meter):
    if meter() >= 3600:
        raise RuntimeError("SCOREANGLE cost limit")
    assert sum(p.stat().st_size for p in r.ROOT.glob("scoreangle_*")) < 100*2**20


def output(tag, rows, write):
    old = h.FAMILY
    try:
        h.FAMILY = NAME
        h.output(tag, rows, 400, write)
    finally:
        h.FAMILY = old


def transpose(rows):
    return [list(row) for row in zip(*rows, strict=True)]


def sub(a, ix, iy):
    return [[a[i][j] for j in iy] for i in ix]


def multiply(a, b):
    t = transpose(b)
    return [[h.m.linear(row, col) for col in t] for row in a]


def complementary(i, top):
    return tuple(j for j in range(top) if i != j)


def two(row, col):
    return row[0]*col[1]-row[1]*col[0]


def adj(g):
    det = h.determinant(g)
    assert det > 0
    a = [[(-1)**(i+j)*two(*sub(g, complementary(j, 3), complementary(i, 3)))
          for j in I] for i in I]
    assert multiply(a, g) == [[det*(i == j) for i in I] for j in I]
    return a, det


def face_pencil(a, g, b):
    # Positive scalar times A inv(G) A^T - t B B^T, G = H^T H.
    assert all(h.psd(t) for t in (g, b))
    assert h.determinant(b) > 0 and h.determinant(a) != 0
    inv, den = adj(g)
    x = multiply(multiply(a, inv), transpose(a))
    y = [[entry*den for entry in row] for row in b]
    assert h.psd(x) and h.psd(y)
    assert h.psd([[y[i][j]-x[i][j] for j in I] for i in I])
    return x, y


def sign_at(pencil, n, d):
    """Compare the smallest generalized eigenvalue with n/d."""
    x, y = pencil
    assert d > 0
    m = [[d*x[i][j]-n*y[i][j] for j in I] for i in I]
    if any(m[i][i] < 0 for i in I):
        return -1
    for i, j in combinations(I, 2):
        if m[i][i]*m[j][j] < m[i][j]**2:
            return -1
    v = h.determinant(m)
    return (v > 0)-(v < 0)


def bracket(pencil):
    assert sign_at(pencil, 0, 1) > 0 and sign_at(pencil, 1, 1) <= 0
    low, high = 0, UNIT
    while low+1 < high:
        mid = (low+high)//2
        if sign_at(pencil, mid, UNIT) > 0:
            low = mid
        else:
            high = mid
    if not sign_at(pencil, high, UNIT):
        low = high
    return low, high


def face_system(row):
    g = sub(h.gram(row, "g"), I, I)
    b = h.gram(row, "b")
    rivals = [int(row[f"r{i}"]) for i in h.I4]
    assert len(set(rivals)) == 4 and min(rivals) >= 0
    x = [[int(row[f"x{j}_{k}"]) for k in h.I4] for j in rivals]
    assert h.bound(h.gram(row, "g"), b, x) is not None
    faces = []
    for i in h.I4:
        ix = complementary(i, 4)
        faces.append(face_pencil(sub(x, ix, I), g, sub(b, ix, ix)))
    return faces


def decide(d, x):
    row = {name: d[name] for name in ("table", "seed", "arm", "panel", "j")}
    faces = face_system(x)
    bounds = [bracket(t) for t in faces]
    lo, hi = map(min, zip(*bounds, strict=True))
    dist = Fraction(d["D"])
    assert 0 < lo <= hi <= UNIT
    assert min(sign_at(t, dist.numerator, dist.denominator) for t in faces) <= 0
    for i, (u, v) in enumerate(bounds):
        row[f"lo{i}"] = u
        row[f"hi{i}"] = v
    candidates = [i for i, (u, v) in enumerate(bounds) if u <= hi]
    row.update(lo=lo, hi=hi, mask=sum(1 << i for i in candidates))
    for n in TEST:
        row[f"vs{n}"] = min(sign_at(t, 1, n) for t in faces)
    return row


def location(d):
    return (*s.site(d), int(d["j"]))


def subset(group):
    return len(group), sum(int(d["old"]) == 0 for d in group)


def reduce_rows(site, all_queries, angles):
    def take(d):
        return all(u is None or u == v for u, v in zip(site, s.site(d), strict=True))
    trials = [d for d in all_queries if take(d)]
    selected = [d for d in trials if int(d["certified"])]
    z = [angles[location(d)] for d in selected]
    n, failed = subset(trials)
    row = dict(zip(("table", "seed", "arm", "panel"),
                   ("all" if k is None else k for k in site), strict=True))
    row.update(n=n, missed=failed, kept=len(z), excluded=failed-len(z),
               ambiguous=sum(int(a["mask"]).bit_count() > 1 for a in z))
    for den in TEST:
        field = f"vs{den}"
        for name, sign in (("less", -1), ("equal", 0), ("more", 1)):
            row[name+str(den)] = sum(int(a[field]) == sign for a in z)
    for quantity in ("tau", "fraction"):
        for endpoint in ("lo", "hi"):
            vals = [Fraction(int(a[endpoint]), UNIT) for a in z]
            if quantity == "fraction":
                vals = [x/Fraction(d["D"]) for x, d in zip(vals, selected, strict=True)]
            for key, op in (("min", min), ("med", median), ("max", max)):
                row["_".join((quantity, key, endpoint))] = str(op(vals)) if vals else "NA"
    return row


def summarize(all_queries, answers):
    sites = [(*pair, a, p) for pair in c.jobs() + [(None, None)]
             for a, p in product(c.MODELS, c.PANELS)]
    return [reduce_rows(site, all_queries, answers) for site in sites]


def run(write, reverse, watch):
    matrix = {location(d): d for d in r.rows("matrix", "scorehull")}
    checks = r.rows("queries", "scorehull")
    assert len(matrix) == len(checks) == len(set(map(location, checks))) == 3822
    results = {}
    for d in c.order(checks, reverse):
        key = location(d)
        line = matrix.pop(key)
        if int(d["certified"]):
            assert int(d["old"]) == int(d["free"]) == 0
            check_time(watch)
            results[key] = decide(d, line)
    assert not matrix
    summary = summarize(checks, results)
    output("faces", [results[k] for k in sorted(results)], write)
    output("summary", summary, write)
    for x in summary:
        if x["table"] == "all":
            print(x["arm"], x["panel"], x["kept"], x["excluded"], x["ambiguous"],
                  *[x[f"more{n}"] for n in TEST])
            if x["kept"]:
                for name in ("tau", "fraction"):
                    print(name, *[f'{float(Fraction(x[name+"_"+k+"_lo"])):.12g}'
                                  for k in ("min", "med", "max")])
    check_time(watch)
    print(NAME, "checked", len(results), "queries", round(watch(), 3))


if __name__ == "__main__":
    start = time.monotonic()
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true")
    group.add_argument("--reverse", action="store_true")
    cli.add_argument("--elapsed", type=int, default=0)
    args = cli.parse_args()
    assert __debug__ and sys.flags.isolated
    s.priority()
    run(args.write, args.reverse, h.Clock(start, args.elapsed))
