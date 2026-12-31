"""SCOREFIELD. Certify distance to the full winning cone of a fixed readout."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from statistics import median
import argparse
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scoreangle as a
import scorehull as h
import scorefield_math as m

NAME = "scorefield"
TEST = (10000, 1000, 100, 10, 2)


class Clock(h.s.Clock):
    def __call__(self):
        scan = time.monotonic() >= self.saved
        t = super().__call__()
        if scan:
            assert sum(p.stat().st_size for p in h.r.ROOT.glob("scorefield_*")) < 250*2**20
        return t


def output(key, rows, write):
    old = h.FAMILY
    try:
        h.FAMILY = NAME
        h.output(key, rows, 200, write)
    finally:
        h.FAMILY = old


def gram(dists, goal):
    def d(i, j):
        if i == j:
            return 0
        return int(dists[f"x{min(i,j)}_{max(i,j)}"])
    rivals = [i for i in range(23) if i != goal]
    assert len(rivals) == 22 and all(d(goal, j) > 0 for j in rivals)
    return [[m.div(d(goal, i)+d(goal, j)-d(i, j), 2) for j in rivals] for i in rivals]


def inputs():
    cases = h.r.rows("matrix", "scorehull")
    old = h.r.rows("queries", "scorehull")
    angles = h.r.rows("faces", "scoreangle")
    full = h.r.rows("edges", NAME)
    selected = {a.location(d): d for d in old if int(d["certified"])}
    four = {a.location(d): d for d in angles}
    edges = {(int(d["table"]), int(d["seed"])): d for d in full}
    assert set(edges) == set(h.c.jobs()) and len(full) == 9
    matrices = {a.location(d): d for d in cases if a.location(d) in selected}
    assert len(cases) == len(old) == 3822 and len(matrices) == len(angles) == 179
    assert four.keys() == matrices.keys() == selected.keys()
    return selected, matrices, four, edges


def geometry(d, x, links):
    goal = int(x["goal"])
    k, _, _, p, j = a.location(x)
    assert goal == h.c.questions(k, p)[j ^ 1][-1]
    b = gram(links, goal)
    rows = [[int(x[f"x{i}_{v}"]) for v in h.I4] for i in range(22)]
    ids = [int(x[f"r{i}"]) for i in h.I4]
    assert len(set(ids)) == len(ids) and min(ids) >= 0
    support = a.sub(b, ids, ids)
    assert support == h.gram(x, "b")
    g = h.gram(x, "g")
    assert h.gap(g) == F(d["D"]) and h.bound(g, support, [rows[i] for i in ids]) == F(d["L"])
    assert all(r[3] > 0 for r in rows)
    # Check all four columns and all competitors together.
    block = [p+list(r) for p, r in zip(g, zip(*rows, strict=True), strict=True)]
    block += [u+v for u, v in zip(rows, b, strict=True)]
    assert h.psd(block)
    return m.Sector(a.sub(g, a.I, a.I), [r[:3] for r in rows], b)


def interval(result, d, old):
    original = F(d["D"])
    a0 = F(int(old["lo"]), a.UNIT)
    a1 = F(int(old["hi"]), a.UNIT)
    low = max(a0, F(int(result["lower"]), m.GRID))
    high = min(original, F(int(result["upper"]), m.GRID))
    assert 0 < a0 <= a1 <= 1 and a0 <= low <= high <= original <= 1
    return dict(tau=(low, high), share=(low/original, high/original),
                multiple=(max(F(1), low/a1), high/a0))


def aggregates(dataset, site):
    data = [d for d in dataset if all(i is None or i == j for i, j in
                                      zip(site, a.location(d)[:-1], strict=True))]
    rec = dict(zip(("table", "seed", "arm", "panel"),
                   ("all" if k is None else k for k in site), strict=True))
    rec.update(n=len(data), deficient=sum(int(d["deficient"]) for d in data),
               wide=sum(int(d["wide"]) for d in data))
    for p in TEST:
        hi = sum(F(d["tau_hi"]) <= F(1, p) for d in data)
        lo = sum(F(d["tau_lo"]) > F(1, p) for d in data)
        rec.update({f"greater{p}": lo, f"atmost{p}": hi, f"unknown{p}": len(data)-hi-lo})
    for name, end in product(("tau", "share", "multiple"), ("lo", "hi")):
        values = [F(d[name+"_"+end]) for d in data]
        for job, fn in zip(("min", "med", "max"), (min, median, max), strict=True):
            rec[name+"_"+job+"_"+end] = str(fn(values)) if values else "NA"
    return rec


def study(watch, write=False, reverse=False, verify=None):
    trials, raw, four, classes = inputs()
    if verify:
        source = h.r.rows("individual", NAME)
        given = {a.location(d): d for d in source}
        assert len(source) == len(given) and given.keys() == trials.keys()
    results, visited = {}, 0
    for n, tag in enumerate(h.c.order(sorted(trials), reverse)):
        watch()
        d = trials[tag]
        row = {k: d[k] for k in ("table", "seed", "arm", "panel", "j")}
        try:
            geo = geometry(d, raw[tag], classes[tag[:2]])
        except m.Rank:
            row.update(deficient=1, lower=0, upper=m.GRID, a=0, b=0, c=0, splits=0, vertices=0, met=0)
        else:
            row["deficient"] = 0
            if verify:
                record = given[tag]
                visited += verify(geo, record, watch)
                row.update({k: int(record[k]) for k in ("lower", "upper", "a", "b", "c",
                                                         "splits", "vertices", "met")})
            else:
                row.update(m.angular_interval(geo, reverse=reverse, meter=watch))
        ranges = interval(row, d, four[tag])
        lo, hi = ranges["tau"]
        row["wide"] = int(hi-lo > F(1, 1000000))
        for k, (left, right) in ranges.items():
            row[k+"_lo"], row[k+"_hi"] = str(left), str(right)
        results[tag] = row
        if n % 30 == 29:
            print("Reconstructed", n+1, round(watch(), 1), flush=True)
    records = [results[key] for key in sorted(results)]
    summary = [aggregates(records, (*pair, arm, p))
               for pair in h.c.jobs()+[(None, None)]
               for arm, p in product(h.c.MODELS, h.c.PANELS)]
    output("individual", records, write)
    output("summary", summary, write)
    for row in summary:
        if row["table"] == "all" and row["n"]:
            print(row["arm"], row["panel"], row["n"], "deficient", row["deficient"],
                  "wide", row["wide"], "greater", *[row[f"greater{n}"] for n in TEST],
                  "unresolved", sum(row[f"unknown{n}"] for n in TEST))
            for item in ("tau", "share", "multiple"):
                print(item, *["%.10g" % F(row[item+"_"+k+"_lo"]) for k in ("min", "med", "max")])
    print("SCOREFIELD", len(records), "records", sum(r["splits"] for r in records),
          "splits", visited, "verification splits", round(watch(), 3), flush=True)


def cli(check=None):
    start = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    if not check:
        group = parser.add_mutually_exclusive_group()
        group.add_argument("--write", action="store_true")
        group.add_argument("--reverse", action="store_true")
    parser.add_argument("--elapsed", type=int, default=0)
    args = parser.parse_args()
    assert __debug__ and sys.flags.isolated
    h.s.priority()
    clock = Clock(start, args.elapsed)
    if check:
        study(clock, reverse=True, verify=check)
    else:
        study(clock, write=args.write, reverse=args.reverse)


if __name__ == "__main__":
    cli()
