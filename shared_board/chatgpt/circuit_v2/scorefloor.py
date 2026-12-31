"""Minimum squared departure at the observed leading and profile margins.

Exact intervals use the public integer contractions only. Run isolated.
"""
import argparse
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from statistics import median
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scorefield as prior
import scorefloor_math as m

h, a = prior.h, prior.a
NAME = "scorefloor"
MODES = ("weakest", "profile")
KEYS = ("table", "seed", "arm", "panel", "j")
RESULT = ("lower", "upper", "a", "b", "c", "splits", "vertices", "met")


class Clock(h.s.Clock):
    def __call__(self):
        scan = time.monotonic() >= self.saved
        used = super().__call__()
        if scan:
            assert sum(p.stat().st_size for p in h.r.ROOT.glob(NAME+"_*.csv")) < 120*2**20
        return used


def cut(source, measured, old):
    # Intersect implications of the old strict result, a dual witness
    # for the profile and nesting of the two new constraints.
    d = F(measured["D"])
    e = F(measured["L"])
    zero = F(old["tau_lo"]), F(old["tau_hi"])
    assert 0 < zero[0] <= zero[1] <= d <= 1 and 0 < e <= d
    w, p = source
    lw = max(zero[0], F(w["lower"], m.GRID))
    up = min(d, F(p["upper"], m.GRID))
    uw = min(up, F(w["upper"], m.GRID))
    lp = max(lw, e, F(p["lower"], m.GRID))
    for rec, lo, hi in ((w, lw, uw), (p, lp, up)):
        assert zero[0] <= lo <= hi <= d
        rec.update(wide=int(hi-lo > F(1, 10**6)), D=str(d))
        for key, left, right in [("tau", lo, hi), ("share", lo/d, hi/d),
                                 ("increase", max(F(), lo-zero[1]), hi-zero[0])]:
            assert left <= right
            rec[key+"_lo"] = str(left)
            rec[key+"_hi"] = str(right)
    return source


def summary(records, site, mode):
    data = [row for row in records if row["mode"] == mode and all(
         u is None or u == v for u, v in zip(site, a.location(row)[:-1], strict=True))]
    result = dict(zip(KEYS[:4], ["all" if k is None else k for k in site], strict=True))
    result.update(mode=mode, n=len(data), missing=sum(int(row["missing"]) for row in data),
                  wide=sum(row["wide"] for row in data))
    for name, boundary in [("tau", 100), ("tau", 10), ("tau", 2), ("share", 2)]:
        above = sum(F(r[name+"_lo"]) > F(1, boundary) for r in data)
        below = sum(F(r[name+"_hi"]) <= F(1, boundary) for r in data)
        for which, val in [("gt", above), ("le", below), ("open", len(data)-above-below)]:
            result[f"{name}_{which}{boundary}"] = val
    for name, end in product(("tau", "share", "increase"), ("lo", "hi")):
        values = [F(row[name+"_"+end]) for row in data]
        for tag, fn in [("min", min), ("med", median), ("max", max)]:
            result[f"{name}_{tag}_{end}"] = str(fn(values)) if values else "NA"
    return result


def study(watch, write=False, reverse=False, check=None):
    observed, raw, angles, weights = prior.inputs()
    old = {a.location(r): r for r in h.r.rows("individual", prior.NAME)}
    assert old.keys() == observed.keys() and len(observed) == 179
    if check:
        scan = h.r.rows("individual", NAME)
        saved = {(a.location(r), r["mode"]): r for r in scan}
        assert len(saved) == len(scan) == 358
    out, steps = {}, 0
    for j, tag in enumerate(h.c.order(sorted(old), reverse)):
        watch()
        d, x = observed[tag], raw[tag]
        assert prior.interval(old[tag], d, angles[tag])["tau"] == (
            F(old[tag]["tau_lo"]), F(old[tag]["tau_hi"]))
        length = h.gram(x, "g")[3][3]
        margin = [int(x[f"x{i}_3"]) for i in range(22)]
        both = {}
        for mode in h.c.order(MODES, reverse):
            rec = {k: d[k] for k in KEYS}
            rec.update(mode=mode, missing=0)
            try:
                geo = prior.geometry(d, x, weights[tag[:2]])
                need = margin if mode == "profile" else [min(margin)]*len(margin)
                problem = m.Floor(geo, length, need)
                if check and int(saved[tag, mode]["missing"]) == 0:
                    steps += check(problem, saved[tag, mode], watch)
                    rec.update({k: int(saved[tag, mode][k]) for k in RESULT})
                else:
                    rec.update(m.compute(problem, reverse=reverse, watch=watch))
            except (m.Unresolved, prior.m.Rank) as error:
                if check:
                    assert int(saved[tag, mode]["missing"]) == 1
                print("Unresolved", tag, mode, str(error), flush=True)
                rec.update(missing=1, lower=0, upper=m.GRID, a=0, b=0, c=0,
                           splits=0, vertices=0, met=0)
            both[mode] = rec
        out[tag] = cut([both[k] for k in MODES], d, old[tag])
        if j%10 == 9:
            print("Reconstructed", j+1, round(watch(), 2), flush=True)
    rows = [item for tag in sorted(out) for item in out[tag]]
    groups = [summary(rows, (*pair, arm, panel), mode) for pair in h.c.jobs()+[(None, None)]
              for arm, panel, mode in product(h.c.MODELS, h.c.PANELS, MODES)]
    before = h.FAMILY
    try:
        h.FAMILY = NAME
        h.output("individual", rows, 120, write)
        h.output("summary", groups, 120, write)
    finally:
        h.FAMILY = before
    for rec in groups:
        if rec["table"] == "all" and rec["n"]:
            print(rec["panel"], rec["arm"], rec["mode"], rec["n"],
                  "missing", rec["missing"], "wide", rec["wide"],
                  "half D", rec["share_gt2"], "median ends",
                  *[format(float(F(rec["tau_med_"+k])), ".10g") for k in ("lo","hi")])
    print("SCOREFLOOR", len(rows), sum(r["splits"] for r in rows), "splits",
          sum(r["vertices"] for r in rows), "vertices", steps, "check splits",
          round(watch(), 3), flush=True)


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
    watch = Clock(start, args.elapsed)
    if check:
        study(watch, reverse=True, check=check)
    else:
        study(watch, write=args.write, reverse=args.reverse)


if __name__ == "__main__":
    cli()
