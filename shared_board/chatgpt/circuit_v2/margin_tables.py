"""Recreate displays for the fixed-norm margin study using public tables only.

Use in addition to, not in place of, the certificate and source checks.
"""
from statistics import median
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inkrelay_count as public


TAGS = {193051: "A", 507667: "B", 820993: "C"}
LOC = ("table", "seed", "arm", "panel", "j")


@lru_cache(None)
def rows(name):
    return public.rows(*name.split("_")[::-1])


def key(z):
    t, s, a, p, i = (z[k] for k in LOC)
    return int(t), int(s), a, p, int(i)


def interval(z):
    lo, hi = F(z["tau_lo"]), F(z["tau_hi"])
    assert 0 < lo <= hi <= 1
    return lo, hi


def show(x, places=3):
    return f"{100*float(x):.{places}f}"


def enclose(bounds):
    lo, hi = bounds
    def fixed(n):
        i, j = divmod(n, 100000000)
        return f"{i}.{j:08d}"
    return fixed(lo*10**10//1), fixed(-((-hi)*10**10//1))


def build():
    base = {key(z): z for z in rows("scorefield_individual")}
    models = {kind: {key(z): z for z in rows("scorefloor_individual")
                     if z["mode"] == kind} for kind in ("weakest", "profile")}
    assert len(base) == 179 and all(part.keys() == base.keys() for part in models.values())
    detail, cost = {}, []
    for k, row in base.items():
        a, b = [models[v][k] for v in ("weakest", "profile")]
        assert a["D"] == b["D"]
        sep = F(a["D"])
        z, w, p = map(interval, (row, a, b))
        assert z[1] < w[0] <= w[1] < p[0] <= p[1] < sep <= 1
        detail[k] = (z, w, p, (sep, sep))
        for r in (a, b):
            assert int(r["wide"]) == int(r["missing"]) == 0
            assert F(r["share_lo"]) == F(r["tau_lo"])/sep
            assert F(r["share_hi"]) == F(r["tau_hi"])/sep
    curves, counts, intervals, ratio, by_fit, dots = [], [], [], [], [], []
    for a, v in product(("vary", "agree"), ("onward", "next")):
        keys = sorted(k for k in base if k[2:4] == (a, v))
        head = [a.capitalize(), "Main" if v=="onward" else "Other", len(keys)]
        def med(index, edge=0):
            return median(detail[k][index][edge] for k in keys)
        curves.append(head+[show(med(i)) for i in range(4)])
        for index, mode in ((1, "weakest"), (2, "profile")):
            summary, = [r for r in rows("scorefloor_summary")
                        if r["table"] == "all" and r["arm"] == a and r["panel"] == v
                        and r["mode"] == mode]
            assert int(summary["n"]) == len(keys)
            label = "Min" if index == 1 else "Profile"
            lo, hi = med(index), med(index, 1)
            assert lo == F(summary["tau_med_lo"]) and hi == F(summary["tau_med_hi"])
            assert hi-lo < F(1, 1000000)
            def num(t):
                g = sum(detail[k][index][0] > t(k) for k in keys)
                l = sum(detail[k][index][1] <= t(k) for k in keys)
                assert g+l == len(keys)
                return g
            th = [num(lambda k: F(1, rate)) for rate in (100, 10, 2)]
            th.append(num(lambda k: detail[k][3][0]/2))
            assert th == [int(summary[s]) for s in ("tau_gt100", "tau_gt10", "tau_gt2", "share_gt2")]
            counts.append(head+[label]+th)
            intervals.append(head[:2]+[label]+[f"{(-(-x*10**11//1) if pad else x*10**11//1):011d}"
                                             for x, pad in ((lo,0),(hi,1))])
            ratios = [detail[k][index][0]/detail[k][3][0] for k in keys]
            assert median(ratios) == F(summary["share_med_lo"])
            ratio.append(head[:2]+[label]+[show(fn(ratios)) for fn in (min, median, max)]
                         +[show(F(summary["increase_med_lo"]))])
            cost.append(head[:2]+[label]+[sum(int(models[mode][k][what]) for k in keys)
                                          for what in ("splits", "vertices")]
                        +[max(int(models[mode][k]["splits"]) for k in keys)])
        for table, label in TAGS.items():
            for seed in (1,2,3):
                group = [k for k in keys if k[:2] == (table,seed)]
                attr = [label+str(seed), head[0], len(group)]
                if v == "onward":
                    by_fit.append(attr+[show(median(detail[k][i][0] for k in group))
                                        if group else "—" for i in range(4)])
        for k in keys:
            name = TAGS[k[0]]+str(k[1])
            dots.append([name,k[4],*head[:2]]+[float((x+y)/2) for x,y in detail[k]])
    item = (193051, 1, "vary", "onward", 11)
    example = [["Win", *enclose(detail[item][0]), "—", "—"]]
    for i, mode in enumerate(("weakest", "profile"), 1):
        d = models[mode][item]
        example.append(["Min" if i == 1 else "Profile",
                        *enclose(detail[item][i]), int(d["splits"]), int(d["vertices"])])
    example.append(["Observed", *enclose(detail[item][3]), "—", "—"])
    assert sum(s[3] for s in cost) == 39345 and sum(s[4] for s in cost) == 80288
    return dict(scurve=curves, slevel=counts, sbounds=intervals, sratio=ratio, sfit=by_fit,
                sdots=dots, sexample=example, scost=cost)


def norm(value):
    if isinstance(value, list):
        return list(map(norm, value))
    text = str(value)
    return text.replace("−", "-").replace(",", "") if text[0] in "−0123456789" else text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", type=Path)
    options = parser.parse_args()
    dataset = build()
    if not options.check:
        print(json.dumps(dataset, sort_keys=True))
        return
    meta = json.loads(options.check.read_bytes())
    found = set()
    for key, obj in meta.items():
        for name, table in obj.get("support", {}).items():
            assert norm(dataset[name]) == norm(table), name
            found.add(name)
        declared = obj.get("checked")
        if not declared:
            continue
        field = "data" if "heads" in obj else "values"
        assert norm(dataset[declared]) == norm(obj[field]), key
        found.add(declared)
    assert found == set(dataset), sorted(set(dataset)-found)
    print(len(found), "display data blocks matched")


if __name__ == "__main__":
    assert __debug__ and sys.flags.isolated
    main()
