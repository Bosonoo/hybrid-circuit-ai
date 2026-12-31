"""SCOREHULL. Recheck all exact contractions and compare with SCORECONE.

No learned weights or PyTorch required. Columns of H have independent
positive scales. The contrast rows of B all have the same positive scale.
"""
from collections import defaultdict
from fractions import Fraction
from itertools import combinations, permutations
from math import gcd
from pathlib import Path
from statistics import median
import argparse
import csv
import io
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scorecone_count as s
from scorecone_count import c, m, r


I4 = tuple(range(4))
TRI = tuple((i, j) for i in I4 for j in range(i, 4))
FAMILY = "scorehull"


def output(tag, rows, size, write=False):
    """CSV export by stable numeric order. Use LF for source fingerprints."""
    ids = []
    for j, begin in enumerate(range(0, len(rows), size), 1):
        t = io.StringIO()
        writer = csv.DictWriter(t, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows[begin:begin+size]:
            assert list(row) == list(rows[0])
            writer.writerow(row)
        b = t.getvalue().encode("ascii")
        assert len(b) < 900000
        path = r.ROOT/f"{FAMILY}_{tag}_{j:03d}.csv"
        if write and not path.exists():
            with path.open("xb") as out:
                out.write(b)
        assert path.read_bytes().replace(b"\r\n", b"\n") == b, path.name
        ids.append(path)
    assert ids and sorted(r.ROOT.glob(f"{FAMILY}_{tag}_???.csv")) == ids


ORDER = {}
for length in (3, 4):
    ORDER[length] = [
        (-1 if sum(u > v for u, v in combinations(p, 2)) % 2 else 1, p)
        for p in permutations(range(length))]


def determinant(a):
    d = len(a)
    assert all(len(v) == d for v in a)
    x = 0
    for sign, p in ORDER[d]:
        for i, j in enumerate(p):
            sign *= a[i][j]
        x += sign
    return x


def psd(g):
    """Integer Schur complements. A zero diagonal must have a zero row."""
    assert all(len(v) == len(g) and all(x == g[j][i] for j, x in enumerate(v))
               for i, v in enumerate(g))
    while g:
        a, *u = g[0]
        if a < 0 or (not a and any(u)):
            return False
        if not a:
            g = [x[1:] for x in g[1:]]
            continue
        g = [[a*y-x[0]*t for y, t in zip(x[1:], u, strict=True)] for x in g[1:]]
        scale = gcd(*(v for row in g for v in row)) or 1
        g = [[v//scale for v in row] for row in g]
    return True


def minor_weights(contrasts):
    """Cofactors of the four by three score-difference array."""
    assert len(contrasts) == 4 and all(len(x) == 4 for x in contrasts)
    x = [p[:3] for p in contrasts]
    q = m.primitive([(-1)**j*determinant(x[:j] + x[j+1:]) for j in I4])
    assert not any(m.linear(q, row) for row in zip(*x, strict=True))
    if max(q) < 0:
        q = tuple(-v for v in q)
    return q


def gap(g):
    """Squared distance of the last column from the others, relative to its energy."""
    assert psd(g)
    d = determinant([row[:3] for row in g[:3]])
    if d == 0 or g[3][3] == 0:
        return None
    assert d > 0
    num = determinant(g)
    result = Fraction(num, g[3][3]*d)
    assert 0 <= result <= 1
    return result


def bound(g, b, x):
    """Joint Gram matrix of H and the four historical contrast rows."""
    combined = [list(p)+list(v) for p, v in zip(g, zip(*x, strict=True), strict=True)]
    combined.extend(list(v)+list(p) for p, v in zip(b, x, strict=True))
    assert psd(combined)
    q = minor_weights(x)
    assert all(v[3] > 0 for v in x)
    if min(q) <= 0:
        return None
    energy = m.linear(q, [m.linear(v, q) for v in b])
    height = sum(a*v[3] for a, v in zip(q, x, strict=True))
    assert height > 0 and energy > 0
    d = gap(g)
    lower = Fraction(height**2, energy*g[3][3])
    assert d is not None and 0 < lower <= d <= 1
    return lower


def gram(line, name):
    return [[int(line[f"{name}{min(i,j)}{max(i,j)}"]) for j in I4] for i in I4]


def selection():
    proof = {}
    for d in r.rows("proof", "scorecone"):
        j = int(d["slot"])
        if j in (0, 3):
            key = (*s.site(d), 2*int(d["pair"])+j//3)
            assert key not in proof
            proof[key] = s.unpack(d)
    out = {}
    for d in r.rows("possible", "scorecone"):
        if d["mode"] != "free" or not int(d["double"]):
            continue
        for j in (0, 1):
            key = (*s.site(d), 2*int(d["pair"])+j)
            ok, cert = proof[key]
            assert key not in out and ok == bool(int(d["q"+str(3*j)]))
            rivals = () if ok else tuple(i for i, _ in cert)
            out[key] = ok, rivals
    assert len(out) == 3822 and sum(not v[0] for v in out.values()) == 179
    return out


def mark(value):
    return str(value) if value is not None else "NA"


def inspect(prior, line, reverse=False):
    j = int(line["j"])
    table, i, a, p = site = s.site(line)
    old, ids = prior[(*site, j)]
    goal = c.questions(table, p)[j ^ 1][-1]
    assert goal == int(line["goal"])
    assert tuple(int(line["r"+str(k)]) for k in I4) == ids+(-1,)*(4-len(ids))
    g, b = gram(line, "g"), gram(line, "b")
    raw = [[int(line[f"x{l}_{h}"]) for h in I4] for l in range(22)]
    feasible, cert = s.signed([tuple(v[:3]) for v in raw], reverse)
    m.verify_separator([tuple(v[:3]) for v in raw], feasible, cert)
    correct = all(v[3] > 0 for v in raw)
    if a == "null":
        assert all(v[0] == v[2] and v[1] == v[3] for v in raw)
    dist = gap(g)
    lower = None
    if len(ids) == 4 and correct:
        lower = bound(g, b, [raw[k] for k in ids])
        if lower is not None:
            assert not feasible
    elif len(ids) != 4:
        assert not any(map(any, b))
    else:
        assert psd(b)
    return dict(table=table, seed=i, arm=a, panel=p, j=j, old=int(old), free=int(feasible),
                exact5=int(correct), support=len(ids), certified=int(lower is not None),
                L=mark(lower), D=mark(dist), ratio=mark(lower/dist if lower is not None else None))


class Clock(s.Clock):
    def __call__(self):
        scan = time.monotonic() >= self.saved
        elapsed = super().__call__()
        if scan:
            assert sum(f.stat().st_size for f in r.ROOT.glob("scorehull_*.csv")) < 300*2**20
        if elapsed >= 7200:
            raise RuntimeError("SCOREHULL cost limit")
        return elapsed


def summarize(site, lines):
    table, i, a, p = site
    assert len(lines) % 2 == 0
    report = dict(table=table, seed=i, arm=a, panel=p, n=len(lines),
                  old_miss=sum(1-d["old"] for d in lines),
                  new_miss=sum(1-d["free"] for d in lines),
                  repaired=sum(d["free"] > d["old"] for d in lines),
                  lost=sum(d["free"] < d["old"] for d in lines),
                  joint_miss=sum(1-d["exact5"] for d in lines),
                  four=sum(d["support"] == 4 for d in lines),
                  certificate=sum(d["certified"] for d in lines))
    for kind in ("L", "D", "ratio", "other", "all"):
        values = [d["D" if kind in ("other", "all") else kind] for d in lines
                  if kind == "all" or bool(d["old"]) == (kind == "other")]
        numbers = [Fraction(x) for x in values if x != "NA"]
        report[kind+"_n"] = len(numbers)
        for name, func in (("low", min), ("mid", median), ("high", max)):
            report[kind+"_"+name] = mark(func(numbers)) if numbers else "NA"
    return report


def run(write, reverse, watch):
    prior = selection()
    lines = {(*s.site(d), int(d["j"])): d for d in r.rows("matrix", FAMILY)}
    assert lines.keys() == prior.keys() and len(lines) == len(r.rows("matrix", FAMILY))
    out, by = {}, defaultdict(list)
    for num, key in enumerate(c.order(sorted(prior), reverse)):
        if num % 50 == 0:
            watch()
        item = inspect(prior, lines[key], reverse)
        out[key] = item
        by[key[:-1]].append(item)
    summary = [summarize((k, i, a, p), by[k, i, a, p])
               for k, i in c.jobs() for a in c.MODELS for p in c.PANELS]
    output("queries", [out[key] for key in sorted(out)], 800, write)
    output("summary", summary, 54, write)
    for a in c.MODELS:
        for p in c.PANELS:
            group = [x for (_, _, arm, panel, _), x in out.items()
                     if (arm, panel) == (a, p)]
            row = summarize((0, 0, a, p), group)
            print(a, p, {f: row[f] for f in tuple(row)[4:12]})
            for f in ("L", "D", "ratio", "other", "all"):
                if row[f+"_n"]:
                    print(f, row[f+"_n"], *["%.9g" % float(Fraction(row[f+"_"+t]))
                         for t in ("low", "mid", "high")])
    print("SCOREHULL", len(out), "exact tests", round(watch(), 2))


if __name__ == "__main__":
    start = time.monotonic()
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--elapsed", type=int, default=0)
    side = cli.add_mutually_exclusive_group()
    side.add_argument("--write", action="store_true")
    side.add_argument("--reverse", action="store_true")
    args = cli.parse_args()
    assert __debug__ and sys.flags.isolated
    s.priority()
    run(args.write, args.reverse, Clock(start, args.elapsed))
