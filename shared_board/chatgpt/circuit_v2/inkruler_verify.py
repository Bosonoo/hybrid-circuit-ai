"""Independent check of the distances. No optimizer, tensor or LP imports.

A full answer is one recorded integer margin and three matched
primal/dual bounds. The multiclass upper solution only needs functions
for observed winners and the two labels used for the contrast.
"""
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from math import gcd
from pathlib import Path
from statistics import median
import argparse
import csv
import io
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cubelabel_verify as cube
from cubelabel_apply import deck

ROOT = Path(__file__).resolve().parent/"metrics"
MODES = ("free", "sign", "full")


def features(v):
    return (1, v % 2, v//2 % 2, v//4)


def det(rows):
    if not rows:
        return 1
    return sum(x*(-1)**i*det([line[:i]+line[i+1:] for line in rows[1:]])
               for i, x in enumerate(rows[0]) if x)


@lru_cache(None)
def dependencies():
    # A five-set with rank four has one dependence, the list of signed
    # minors. Every minimal dependence occurs in one such set by basis
    # extension. Orient first nonzero positive.
    out = set()
    for positions in combinations(range(8), 5):
        x = [0]*8
        for i, v in enumerate(positions):
            x[v] = (-1)**i*det([features(u) for u in positions if u != v])
        if any(x):
            div = gcd(*x)*(1 if next(t for t in x if t) > 0 else -1)
            x = tuple(v//div for v in x)
            assert all(sum(x[v]*features(v)[j] for v in range(8)) == 0 for j in range(4))
            out.add(x)
    assert Counter(sum(map(abs, x)) for x in out) == {4:12, 6:8}
    return sorted(out)


def free_value(m):
    return max(Fraction(abs(sum(a*b for a, b in zip(m, x, strict=True))), sum(map(abs, x)))
               for x in dependencies())


@lru_cache(None)
def reduced_measures(winners):
    # A compatible sign can clip the worst displacement at the origin.
    # For each oriented circuit retain every possible subset of such
    # contributions. Zero denominators are tautologies.
    found = set()
    for z in dependencies():
        for sense in (1, -1):
            y = [t*sense for t in z]
            clip = [j for j, (a, p) in enumerate(zip(winners, y, strict=True))
                    if (a == 0 and p > 0) or (a == 1 and p < 0)]
            for remove in range(1 << len(clip)):
                v = list(y)
                for h, site in enumerate(clip):
                    if remove & (1 << h):
                        v[site] = 0
                if any(v):
                    found.add((tuple((j, t) for j, t in enumerate(v) if t), sum(map(abs, v))))
    return sorted(found)


def sign_value(winners, data):
    u, d = 0, 1
    for tags, size in reduced_measures(tuple(winners)):
        subtotal = sum(data[j]*v for j, v in tags)
        if subtotal*d > u*size:
            u, d = subtotal, size
    return Fraction(u, d)


def check(winners, m, mode, upper, lower):
    assert len(winners) == len(m) == 8 and mode in MODES
    den, eps, *coeffs = map(int, upper.split("."))
    n = max(2, 1+max(winners)) if mode == "full" else 2
    assert den > 0 and eps >= 0 and len(coeffs) == 4*n
    dual, *terms = lower.split(".")
    d = int(dual)
    assert d > 0
    lambdas = {}
    for pair in terms:
        index, weight = map(int, pair.split("x"))
        assert weight > 0 and index >= 0 and index not in lambdas
        lambdas[index] = weight
    # Independently check each actual comparison. The multipliers
    # cancel every class's bias and slopes and leave only the error
    # coefficient, which is at most d. No sign restriction on slopes.
    net = [[0]*4 for _ in range(n)]
    obj = mass = 0
    cursor = 16
    for v, a in enumerate(winners):
        feat = features(v)
        score = [sum(t*s for t, s in zip(feat, coeffs[i:i+4], strict=True))
                 for i in range(0, 4*n, 4)]
        assert abs(score[0]-score[1]-m[v]*den) <= eps
        for side in range(2):
            l = lambdas.pop(2*v+side, 0)
            obj += l*m[v]*(1-2*side)
            mass += l
            for j, x in enumerate(feat):
                net[side][j] += l*x
                net[1-side][j] -= l*x
        if a >= n or mode == "free":
            continue
        assert score[a] == max(score)
        for b in range(n):
            if b == a:
                continue
            l = lambdas.pop(cursor, 0)
            cursor += 1
            for j, x in enumerate(feat):
                net[a][j] += l*x
                net[b][j] -= l*x
    assert not lambdas and not any(map(any, net))
    assert 0 <= mass <= d and obj*den == d*eps
    value = Fraction(eps, den)
    if mode == "free":
        assert value == free_value(m)
    if mode == "sign" and all(a > 1 or (a == 0 and v >= 0) or (a == 1 and v <= 0)
                              for a, v in zip(winners, m, strict=True)):
        assert value == sign_value(winners, m)
    return value


def read(family):
    files = sorted(ROOT.glob(family+"_???.csv"))
    assert files
    for t, f in enumerate(files, 1):
        assert f.name == f"{family}_{t:03d}.csv"
        with f.open("r", encoding="ascii", newline="") as h:
            for r in csv.DictReader(h):
                assert None not in r and None not in r.values()
                yield r


def detail(family):
    out = defaultdict(dict)
    for r in read(family):
        k = int(r["table"]), int(r["seed"]), r["arm"], r["panel"]
        i = int(r["j"])
        assert i not in out[k]
        out[k][i] = r
    assert len(out) == 54 and sum(map(len, out.values())) == 8478
    return out


def certified(strict, row, exam, own, other):
    assert len(row["paths"]) == 30 and own != other
    labels = [ord(sym)-97 for sym in row["paths"][:24:3]]
    assert min(labels) >= 0 and max(labels) < 23
    codes = list(dict.fromkeys((other, own, *labels)))
    winners = [codes.index(y) for y in labels]
    assert "".join(map(str, winners)) == exam["code"]
    assert "".join(map(str, [list(dict.fromkeys(labels)).index(u) for u in labels])) in strict
    m = [int(row["d"+str(i)]) for i in range(8)]
    assert all((y != 0 or h > 0) and (y != 1 or h < 0) for h, y in zip(m, winners, strict=True))
    vals = tuple(check(winners, m, t, exam[t+"_p"], exam[t+"_d"]) for t in MODES)
    assert vals[0] <= vals[1] <= vals[2]
    return (*vals, max(m)-min(m))


def summarize(key, group, cells):
    k, seed, arm, panel = key
    n = len(cells)
    r = dict(table=k, seed=seed, arm=arm, panel=panel, subset=group, n=n)
    for j, mode in enumerate(MODES):
        values = [row[j] for row in cells]
        width = sum(t[-1] for t in cells)
        assert width >= 0
        r[mode+"_sum"] = str(sum(values))
        r[mode+"_range"] = width
        r[mode+"_relative"] = str(sum(values)/width) if width else ""
        r[mode+"_median"] = str(median(values)) if n else ""
        r[mode+"_peak"] = str(max(values)) if n else ""
        r[mode+"_certain"] = sum(2*v > 1 for v in values)
        r[mode+"_zero"] = values.count(0)
        if j:
            gaps = [row[j]-row[j-1] for row in cells]
            r[mode+"_up"] = sum(v > 0 for v in gaps)
            r[mode+"_robust"] = sum(v > 1 for v in gaps)
            r[mode+"_largest"] = str(max(gaps)) if n else ""
    return r


def recount(reverse):
    cube.verify_three()
    strict = {r["labels"] for r in cube.full_words() if int(r["distance"]) == 0}
    source = detail("splitink_items")
    results = detail("inkruler_proof")
    add = {(int(r["table"]), int(r["seed"]), r["arm"], r["panel"]): r
           for r in read("splitink_add") if r["control"] == "A"}
    assert set(source) == set(results) == set(add)
    report = []
    for key in sorted(source, reverse=reverse):
        table, _, _, panel = key
        held, trips, _ = deck(table)
        trips = trips[panel]
        num = len(trips)
        assert set(source[key]) == set(results[key]) == set(range(num))

        def target(j):
            return held[trips[j][1]][-1]

        def passed(j, mask):
            rec = source[key][j]
            z = [ord(c)-97 for c in rec["paths"]]
            t, u = target(j), target(j ^ 1)
            return (int(rec["first"]) == held[trips[j][0]][-1] and
                    z[:3] == [t, t, u] and z[3*mask:3*mask+3] == [u, t, u])

        groups = {"all":[], "joint":[], "lost":[]}
        for j in sorted(range(num), reverse=reverse):
            row = certified(strict, source[key][j], results[key][j], target(j), target(j ^ 1))
            groups["all"].append(row)
            if passed(j, 5) and passed(j ^ 1, 5):
                groups["joint"].append(row)
                if not (passed(j, 8) and passed(j ^ 1, 8)):
                    groups["lost"].append(row)
        assert len(groups["joint"]) == 2*int(add[key]["old"])
        assert len(groups["lost"]) == 2*int(add[key]["spoiled"])
        for group, cells in groups.items():
            report.append(summarize(key, group, cells))
    return sorted(report, key=lambda x:tuple(x[t] for t in ("table", "seed", "arm", "panel", "subset")))


def main():
    start = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--elapsed", type=int, default=0)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    assert __debug__ and sys.flags.isolated and 0 <= a.elapsed < 7200
    report = recount(a.reverse)
    dst = ROOT/"inkruler_distance_001.csv"
    out = io.StringIO()
    w = csv.DictWriter(out, list(report[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(report)
    b = out.getvalue().encode("ascii")
    if a.write and not dst.exists():
        with dst.open("xb") as f:
            f.write(b)
    assert dst.read_bytes().replace(b"\r\n", b"\n") == b
    print("INKRULER", len(report), "groups", round(time.monotonic()-start, 2))
    for arm in ("null", "agree", "vary"):
        g = [r for r in report if r["arm"] == arm and r["subset"] == "all"]
        print(arm, {k:sum(r[k] for r in g) for k in
                    ("n", "free_certain", "sign_up", "sign_robust", "full_up", "full_robust")})
    assert time.monotonic()-start+a.elapsed < 7200


if __name__ == "__main__":
    main()
